"""Episodes gold : des mentions de bacteriemie annotees aux episodes cliniques.

Un ``Triplet`` par mention de bacteriemie ``Present``. Ses bacteries et ses sites sont ceux que
les annotateurs lui ont relies (``construire_triplets``, PARHAF) ou, pour un corpus annote sans
relations, ceux de sa phrase (``triplets_par_cooccurrence``, BactHub). ``FusionneurEpisodes``
regroupe ensuite les mentions d'un meme episode par un appel LLM par document (cache JSON), avec
repli 1 mention = 1 episode si la reponse est absente ou invalide.

Un episode porte toutes ses bacteries (``bacteries``, une par espece) ; la liste est reconstruite
depuis les bacteries reliees par les annotateurs aux mentions regroupees, jamais depuis la
reponse du LLM : meme resultat depuis un cache ancien ou une fusion refaite.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from loguru import logger
from pydantic import BaseModel, ValidationError, model_validator

from cu6 import config, llm_client
from cu6.extraction.fusion import TYPE_BACTERIE, TYPES_SITE
from cu6.normalisation.bacterie import normaliser_bacterie, reduire_especes
from cu6.normalisation.site import CATEGORIES_SITE, NON_CATEGORISE
from cu6.texte import reduire_texte, sans_accents

if TYPE_CHECKING:
    import pandas as pd

LABEL_BACTERIEMIE = "Bacteriemie"
NEG_PRESENT = "Present"
REL_AGENT = ("attribute_RelationAgentPathogene", "AgentPathogene")
REL_SITE = ("attribute_RelationSitePrimaire", "SitePrimaire")
SITE_INDIRECT = "Indirect"


@dataclass
class Mention:
    id: int
    text: str
    begin: int
    end: int
    label: str

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "text": self.text, "begin": self.begin, "end": self.end}


@dataclass
class SiteNorm(Mention):
    categorie: str = NON_CATEGORISE
    declencheur: str = ""
    source: str = "aucune"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "label": self.label,
            "begin": self.begin,
            "end": self.end,
            "categorie": self.categorie,
            "declencheur": self.declencheur,
            "source": self.source,
        }


@dataclass
class Triplet:
    report: str
    bacteriemie_id: int
    bacteriemie_text: str
    begin: int
    end: int
    negation: str
    bacteries: list[Mention] = field(default_factory=list)
    sites: list[SiteNorm] = field(default_factory=list)
    episode_id: int = 0

    @property
    def site_categories_uniques(self) -> list[str]:
        return sorted({s.categorie for s in self.sites})

    def to_dict(self) -> dict[str, Any]:
        return {
            "report": self.report,
            "bacteriemie_id": self.bacteriemie_id,
            "bacteriemie_text": self.bacteriemie_text,
            "begin": self.begin,
            "end": self.end,
            "negation": self.negation,
            "bacteries": [b.to_dict() for b in self.bacteries],
            "sites": [s.to_dict() for s in self.sites],
            "episode_id": self.episode_id,
        }


@dataclass
class MentionNiee:
    """Bacteriemie Absent / Indetermine : contexte pour la fusion, jamais un triplet."""

    id: int
    text: str
    begin: int
    end: int
    negation: str


class EpisodeLLM(BaseModel):
    # Champs tous requis (mode strict des sorties structurees) ; null autorise.
    mentions: list[int]
    bacteries: list[str]
    site_primaire: str | None
    justification: str

    @model_validator(mode="before")
    @classmethod
    def _ancien_format(cls, data: Any) -> Any:
        """Reponses en cache d'avant le polymicrobien : 'bacterie' (une chaine ou null)."""
        if isinstance(data, dict) and "bacteries" not in data and "bacterie" in data:
            data = dict(data)
            ancienne = data.pop("bacterie")
            data["bacteries"] = [ancienne] if ancienne else []
        return data


class FusionLLM(BaseModel):
    episodes: list[EpisodeLLM]


@dataclass
class Episode:
    report: str
    episode_id: int
    mention_ids: list[int]
    bacteriemie_text: str  # texte de la premiere mention (ancre de l'episode)
    mention_texts: list[str]  # textes de toutes les mentions regroupees
    bacterie_text: str | None
    bacterie_id: int | None
    site_text: str | None
    site_id: int | None
    site_categorie: str | None
    justification: str
    source: str  # llm | fallback
    bacteries: list[dict[str, Any]] = field(default_factory=list)  # une par espece, la principale en tete
    polymicrobien: bool = field(init=False)

    def __post_init__(self) -> None:
        self.polymicrobien = sum(b["espece"] != NON_CATEGORISE for b in self.bacteries) > 1

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def bacteries_episode(report: str, groupe: list[Triplet], principale: Mention | None) -> list[dict[str, Any]]:
    """Bacteries d'un episode, une par espece canonique (lexique seul), la principale en tete."""
    candidates = ([principale] if principale else []) + [
        b for t in sorted(groupe, key=lambda t: t.begin) for b in t.bacteries
    ]
    par_espece: dict[str, Mention] = {}
    for b in candidates:
        espece = normaliser_bacterie(b.text)
        if espece is None:
            logger.warning("Episode {} : bacterie {!r} inconnue du lexique, espece non comparee", report, b.text)
        par_espece.setdefault(espece or NON_CATEGORISE, b)
    return [{**par_espece[e].to_dict(), "espece": e} for e in reduire_especes(par_espece)]


def episodes_fallback(report: str, triplets: list[Triplet]) -> list[Episode]:
    """Repli : 1 mention = 1 episode (ses bacteries / premier site)."""
    eps: list[Episode] = []
    for i, t in enumerate(triplets, start=1):
        b = t.bacteries[0] if t.bacteries else None
        s = t.sites[0] if t.sites else None
        eps.append(
            Episode(
                report,
                i,
                [t.bacteriemie_id],
                t.bacteriemie_text,
                [t.bacteriemie_text],
                b.text if b else None,
                b.id if b else None,
                s.text if s else None,
                s.id if s else None,
                s.categorie if s else None,
                "repli : fusion LLM indisponible ou invalide",
                "fallback",
                bacteries_episode(report, [t], b),
            )
        )
        t.episode_id = i
    return eps


_SUFFIXE_CATEGORIE = re.compile(r"\s*\((" + "|".join(map(re.escape, CATEGORIES_SITE + (NON_CATEGORISE,))) + r")\)\s*$")


def _texte_llm(s: str) -> str:
    """Normalise un texte recopie par le LLM (tolere un suffixe ' (categorie)')."""
    return sans_accents(_SUFFIXE_CATEGORIE.sub("", s.strip().strip("'\"")))


def valider_fusion(report: str, triplets: list[Triplet], data: dict[str, Any]) -> list[Episode] | None:
    """Convertit une reponse LLM en episodes ; None si elle viole les contraintes.

    Contraintes : chaque bacteriemie_id exactement une fois, aucun id inconnu, bacteries /
    site recopies (sans accents/casse, suffixe de categorie tolere) depuis les mentions
    des triplets regroupes. La premiere bacterie citee est la principale.
    """
    try:
        rep = FusionLLM(**data)
    except ValidationError as e:
        logger.warning("Fusion {} : schema invalide ({})", report, e)
        return None
    par_id = {t.bacteriemie_id: t for t in triplets}
    vus: list[int] = []
    episodes: list[Episode] = []
    for k, ep in enumerate(rep.episodes, start=1):
        if not ep.mentions or any(m not in par_id for m in ep.mentions):
            logger.warning("Fusion {} : episode {} avec ids inconnus/vides {}", report, k, ep.mentions)
            return None
        vus.extend(ep.mentions)
        groupe = [par_id[m] for m in ep.mentions]
        s_id = None
        s_txt = s_cat = None
        citees: list[Mention] = []
        for texte in ep.bacteries:
            cand = [b for t in groupe for b in t.bacteries if sans_accents(b.text) == _texte_llm(texte)]
            if not cand:
                logger.warning("Fusion {} : bacterie {!r} absente des mentions de l'episode {}", report, texte, k)
                return None
            citees.append(cand[0])
        principale = citees[0] if citees else None
        bacteries = bacteries_episode(report, groupe, principale)
        especes_citees = set(reduire_especes(normaliser_bacterie(b.text) or NON_CATEGORISE for b in citees))
        if len(ep.bacteries) > 1 and especes_citees != {b["espece"] for b in bacteries}:
            logger.warning(
                "Fusion {} : episode {}, especes citees par le LLM {} != especes annotees {}",
                report,
                k,
                sorted(especes_citees),
                [b["espece"] for b in bacteries],
            )
        if ep.site_primaire:
            cand_s = [s for t in groupe for s in t.sites if sans_accents(s.text) == _texte_llm(ep.site_primaire)]
            if not cand_s:
                logger.warning("Fusion {} : site {!r} absent des mentions de l'episode {}", report, ep.site_primaire, k)
                return None
            s_id, s_txt, s_cat = cand_s[0].id, cand_s[0].text, cand_s[0].categorie
        groupe_trie = sorted(groupe, key=lambda t: t.begin)
        episodes.append(
            Episode(
                report,
                k,
                list(ep.mentions),
                groupe_trie[0].bacteriemie_text,
                [t.bacteriemie_text for t in groupe_trie],
                principale.text if principale else None,
                principale.id if principale else None,
                s_txt,
                s_id,
                s_cat,
                ep.justification,
                "llm",
                bacteries,
            )
        )
    if sorted(vus) != sorted(par_id):
        logger.warning(
            "Fusion {} : couverture des mentions incorrecte (vus={}, attendus={})", report, sorted(vus), sorted(par_id)
        )
        return None
    for ep in episodes:
        for m in ep.mention_ids:
            par_id[m].episode_id = ep.episode_id
    return episodes


def prompt_fusion(full_text: str, triplets: list[Triplet], niees: list[MentionNiee]) -> str:
    lignes = []
    for t in triplets:
        lignes.append(
            f"- id={t.bacteriemie_id} [{t.begin}-{t.end}] mention={t.bacteriemie_text!r} ; "
            f"bacteries={[b.text for b in t.bacteries]} ; "
            f"sites={[s.text for s in t.sites]} ; "
            f"categories_sites={[s.categorie for s in t.sites]}"
        )
    ctx = [f"- [{n.begin}-{n.end}] {n.text!r} ({n.negation})" for n in niees] or ["- (aucune)"]
    return (
        "Tu es infectiologue. Voici un compte rendu d'hospitalisation, puis la liste des mentions "
        "de bacteriemie confirmee annotees par des experts, chacune avec les bacteries et les sites "
        "primaires qui lui sont relies.\n\n"
        "TACHE : regroupe les mentions qui decrivent le MEME episode clinique de bacteriemie "
        "(meme(s) bacterie(s), eventuellement ecrites differemment : E. coli / Escherichia coli / SAMS / "
        "S. aureus ; meme periode ; meme site). Une bacteriemie polymicrobienne (plusieurs bacteries "
        "reliees a la meme mention, ou retrouvees ensemble aux memes hemocultures) est UN seul episode. "
        "Une mention sans bacterie ni site est rattachee a "
        "l'episode voisin si le contexte le justifie, sinon elle forme un episode isole.\n"
        "Pour chaque episode : 'mentions' = liste des id regroupes (chaque id apparait dans exactement "
        "un episode), 'bacteries' = TOUTES les bacteries distinctes de l'episode, recopiees mot pour mot "
        "parmi celles listees pour ces mentions, une seule forme par espece (E. coli et Escherichia coli "
        "= une entree ; liste vide si aucune), 'site_primaire' = UN site recopie mot pour mot parmi ceux "
        "listes (null si aucun), 'justification' = une phrase.\n"
        "N'invente aucun texte : recopie uniquement les valeurs fournies.\n\n"
        "=== COMPTE RENDU ===\n" + full_text + "\n\n"
        "=== MENTIONS DE BACTERIEMIE CONFIRMEE (a regrouper) ===\n" + "\n".join(lignes) + "\n\n"
        "=== MENTIONS NIEES OU INDETERMINEES (contexte uniquement, ne jamais en faire un episode) ===\n"
        + "\n".join(ctx)
    )


def _relations_typees(relations: pd.DataFrame, colonne_valeur: tuple[str, str]) -> dict[int, list[int]]:
    """target_term_id (bacteriemie) -> [source_term_id] pour un type de relation."""
    colonne, valeur = colonne_valeur
    liens: dict[int, list[int]] = {}
    for r in relations[relations[colonne] == valeur].itertuples(index=False):
        liens.setdefault(int(r.target_term_id), []).append(int(r.source_term_id))
    return liens


def construire_triplets(
    report: str, spans: pd.DataFrame, relations: pd.DataFrame
) -> tuple[list[Triplet], list[MentionNiee]]:
    """Un triplet par mention de bacteriemie ``Present`` ; les autres mentions sont renvoyees a part.

    Les offsets viennent de ``spans`` (via span_id), jamais de ``relations``.
    """
    sp = spans[spans["report"] == report]
    rl = relations[relations["report"] == report]
    index = {
        int(r.span_id): Mention(int(r.span_id), str(r.span_text), int(r.begin), int(r.end), str(r.attribute_LABEL))
        for r in sp.itertuples(index=False)
    }
    agents = _relations_typees(rl, REL_AGENT)
    sites = _relations_typees(rl, REL_SITE)

    triplets: list[Triplet] = []
    niees: list[MentionNiee] = []
    for r in sp[sp["attribute_LABEL"] == LABEL_BACTERIEMIE].sort_values("begin").itertuples(index=False):
        sid = int(r.span_id)
        if r.attribute_NEGATION != NEG_PRESENT:
            niees.append(MentionNiee(sid, str(r.span_text), int(r.begin), int(r.end), str(r.attribute_NEGATION)))
            continue
        bacteries = sorted((index[i] for i in agents.get(sid, []) if i in index), key=lambda m: m.begin)
        sites_lies = sorted((index[i] for i in sites.get(sid, []) if i in index), key=lambda m: m.begin)
        triplets.append(
            Triplet(
                report=report,
                bacteriemie_id=sid,
                bacteriemie_text=str(r.span_text),
                begin=int(r.begin),
                end=int(r.end),
                negation=str(r.attribute_NEGATION),
                bacteries=bacteries,
                sites=[SiteNorm(m.id, m.text, m.begin, m.end, m.label) for m in sites_lies],
            )
        )
    return triplets, niees


def segmenteur_phrases() -> Callable[[str], list[tuple[int, int]]]:
    """Bornes des phrases d'un texte, par le decoupage commun aux regles et au NER."""
    import spacy

    from cu6.extraction.fusion import bornes_phrases
    from cu6.extraction.ner import segmenter_phrases

    nlp = spacy.blank("fr")
    return lambda texte: bornes_phrases(segmenter_phrases(nlp.make_doc(texte)))


def _espece(texte: str) -> str:
    return normaliser_bacterie(texte) or sans_accents(texte)


def triplets_par_cooccurrence(
    report: str, spans: pd.DataFrame, phrases: list[tuple[int, int]]
) -> tuple[list[Triplet], list[MentionNiee]]:
    """Un triplet par mention de bacteriemie, relie aux bacteries et aux sites de sa phrase.

    Un site ``Indirect`` d'une phrase sans bacteriemie rejoint les triplets dont une bacterie est de
    la meme espece qu'une bacterie de sa phrase. ``Site_secondaire`` n'est jamais un site primaire.
    Meme retour que ``construire_triplets`` ; le brat n'annote aucune mention niee.
    """

    def phrase_de(position: int) -> int:
        return next((k for k, (debut, fin) in enumerate(phrases) if debut <= position < fin), -1)

    par_phrase: dict[int, list[Mention]] = {}
    indirects: set[int] = set()
    for r in spans[spans["report"] == report].sort_values("begin").itertuples(index=False):
        mention = Mention(int(r.span_id), str(r.span_text), int(r.begin), int(r.end), str(r.attribute_LABEL))
        par_phrase.setdefault(phrase_de(mention.begin), []).append(mention)
        if r.attribute_SITE == SITE_INDIRECT:
            indirects.add(mention.id)

    def site(m: Mention) -> SiteNorm:
        return SiteNorm(m.id, m.text, m.begin, m.end, m.label)

    triplets: list[Triplet] = []
    sans_bacteriemie: list[list[Mention]] = []
    for groupe in par_phrase.values():
        bacteriemies = [m for m in groupe if m.label == LABEL_BACTERIEMIE]
        if not bacteriemies:
            sans_bacteriemie.append(groupe)
        for m in bacteriemies:
            triplets.append(
                Triplet(
                    report,
                    m.id,
                    m.text,
                    m.begin,
                    m.end,
                    NEG_PRESENT,
                    bacteries=[b for b in groupe if b.label == TYPE_BACTERIE],
                    sites=[site(s) for s in groupe if s.label in TYPES_SITE],
                )
            )

    for groupe in sans_bacteriemie:
        especes = {_espece(b.text) for b in groupe if b.label == TYPE_BACTERIE}
        sites_indirects = [s for s in groupe if s.label in TYPES_SITE and s.id in indirects]
        if not especes or not sites_indirects:
            continue
        for t in triplets:
            if especes & {_espece(b.text) for b in t.bacteries}:
                deja = {s.id for s in t.sites}
                t.sites += [site(s) for s in sites_indirects if s.id not in deja]
    for t in triplets:
        t.sites.sort(key=lambda s: s.begin)
    return sorted(triplets, key=lambda t: t.begin), []


class FusionneurEpisodes:
    """Un appel LLM par document, cache JSON par document, repli 1 mention = 1 episode."""

    def __init__(self, split: str, overwrite_cache: bool) -> None:
        self.cache_dir = config.CACHE_FUSION / split
        self.reference_dir = config.CACHE_REF_FUSION / split
        self.overwrite_cache = overwrite_cache
        self.appels_llm = 0
        self.hits_cache = 0
        self.docs_fallback: list[str] = []

    def _lire_cache(self, report: str) -> dict[str, Any] | None:
        """Cache local du modele courant, sinon fusion de reference versionnee, quel que soit son modele."""
        if self.overwrite_cache:
            return None
        for dossier, tout_modele in ((self.cache_dir, False), (self.reference_dir, True)):
            chemin = dossier / f"{report}.json"
            if not chemin.exists():
                continue
            try:
                cache = json.loads(chemin.read_text(encoding="utf-8"))
                if tout_modele or cache.get("model") == llm_client.MODEL_NAME:
                    logger.debug("Fusion {} : cache {} ({})", report, chemin.parent, cache.get("model"))
                    return cache["reponse"]
                logger.info(
                    "Fusion {} : cache produit par {!r}, modele courant {!r} -> nouvel appel",
                    report,
                    cache.get("model"),
                    llm_client.MODEL_NAME,
                )
            except (json.JSONDecodeError, KeyError) as exc:
                logger.warning("Fusion {} : cache illisible ({}), nouvel appel", report, exc)
        return None

    def _appeler(
        self, report: str, texte: str, triplets: list[Triplet], niees: list[MentionNiee]
    ) -> dict[str, Any] | None:
        self.appels_llm += 1
        try:
            try:
                brut = llm_client.appeler(prompt_fusion(texte, triplets, niees), FusionLLM)
            except llm_client.ContexteDepasse:
                logger.warning("Fusion {} : CR trop long pour le modele, reduit aux paragraphes annotes", report)
                annotes = [(m.begin, m.end) for t in triplets for m in (t, *t.bacteries, *t.sites)]
                annotes += [(n.begin, n.end) for n in niees]
                brut = llm_client.appeler(prompt_fusion(reduire_texte(texte, annotes), triplets, niees), FusionLLM)
            data = json.loads(brut)
        except Exception as exc:  # repli prevu : 1 mention = 1 episode
            logger.warning("Fusion {} : appel LLM en echec ({})", report, exc)
            return None
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        (self.cache_dir / f"{report}.json").write_text(
            json.dumps({"model": llm_client.MODEL_NAME, "reponse": data}, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        return data

    def fusionner(self, report: str, texte: str, triplets: list[Triplet], niees: list[MentionNiee]) -> list[Episode]:
        if not triplets:
            return []
        data = self._lire_cache(report)
        if data is not None:
            self.hits_cache += 1
        else:
            data = self._appeler(report, texte, triplets, niees)
        episodes = valider_fusion(report, triplets, data) if data is not None else None
        if episodes is None:
            self.docs_fallback.append(report)
            return episodes_fallback(report, triplets)
        return episodes
