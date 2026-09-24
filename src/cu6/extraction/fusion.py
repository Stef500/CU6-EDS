"""Des mentions aux episodes : triplets bacteriemie / bacterie / site, communs aux regles et au NER.

Logique pure, sans ezannot ni reseau : l'entree est la liste des entites et des relations d'un
document (relations deja fermees transitivement par ``regles_custom.transitive_closure``).

Etapes :
  1. ``extraire_mentions`` : pour chaque ``Bacteriemie``, les ``Bacterie`` liees et les
     ``Site_primaire`` / ``Infection`` liees ; une mention par bacteriemie, avec toutes ses
     bacteries (polymicrobien), premier site retenu ; ``Site_secondaire`` ignore.
  2. ``fusionner`` : regroupement des mentions d'un document en episodes, cle = categorie
     du site (lexique et tables TSV, sans LLM), a defaut espece canonique de la bacterie
     (lexique, sans LLM) ; un groupe par site est scinde par espece, sauf les bacteries reliees
     a une meme mention, qui restent ensemble ; les mentions sans site ni bacterie forment un seul episode orphelin,
     abandonne si le document a un autre episode.
  3. ``lignes_predictions`` : contrat commun lu par l'evaluation
     (report, index, bacteriemie, bacterie_text, bacteries_text, site_text, evidence, begin, end, model),
     ligne marqueur ``{"report", "vide": true}`` si aucun triplet.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from cu6 import config
from cu6.corpus import ecrire_jsonl
from cu6.normalisation import bacterie as nb
from cu6.normalisation.site import categoriser_lexique, table_tsv
from cu6.texte import sans_accents

if TYPE_CHECKING:
    from spacy.tokens import Doc

TYPE_BACTERIEMIE = "Bacteriemie"
TYPE_BACTERIE = "Bacterie"
TYPES_SITE = ("Site_primaire", "Infection", "Site")  # Site : schema PARHAF (modele NER reentraine)


@dataclass
class Entite:
    id: str
    type: str
    begin: int
    end: int
    text: str


@dataclass
class MentionTriplet:
    """Une mention de bacteriemie avec ses bacteries liees (plusieurs si polymicrobien) et au plus un site."""

    bacteriemie: Entite
    bacteries: list[Entite] = field(default_factory=list)
    site: Entite | None = None


@dataclass
class Episode:
    mentions: list[MentionTriplet] = field(default_factory=list)
    bacteries: list[Entite] = field(default_factory=list)  # une par espece
    site: Entite | None = None

    @property
    def ancre(self) -> Entite:
        return self.mentions[0].bacteriemie

    @property
    def bacterie(self) -> Entite | None:
        return self.bacteries[0] if self.bacteries else None

    def ajouter_bacteries(self, bacteries: list[Entite]) -> None:
        """Garde une bacterie par espece ; une bacterie d'espece inconnue seulement a defaut d'autre."""
        for b in bacteries:
            cle = cle_bacterie(b.text)
            if not self.bacteries or (cle is not None and cle not in {cle_bacterie(e.text) for e in self.bacteries}):
                self.bacteries.append(b)


def _voisins(relations: list[tuple[str, str]]) -> dict[str, list[str]]:
    """Graphe non oriente : ezannot peut emettre la relation dans un sens ou l'autre."""
    adj: dict[str, list[str]] = {}
    for a, b in relations:
        if b not in adj.setdefault(a, []):
            adj[a].append(b)
        if a not in adj.setdefault(b, []):
            adj[b].append(a)
    return adj


def _sans_imbriques(entites: list[Entite]) -> list[Entite]:
    """Retire les spans strictement contenus dans un autre (ezannot emet 'Streptococcus' ET
    'Streptococcus pneumoniae' sur le meme texte) ; tri par position."""
    gardes = [
        e
        for e in entites
        if not any(
            o is not e and o.begin <= e.begin and e.end <= o.end and (o.end - o.begin) > (e.end - e.begin)
            for o in entites
        )
    ]
    return sorted(gardes, key=lambda e: e.begin)


def extraire_mentions(entites: list[Entite], relations: list[tuple[str, str]]) -> list[MentionTriplet]:
    par_id = {e.id: e for e in entites}
    adj = _voisins(relations)
    mentions: list[MentionTriplet] = []
    for bact in sorted((e for e in entites if e.type == TYPE_BACTERIEMIE), key=lambda e: e.begin):
        lies = [par_id[i] for i in adj.get(bact.id, []) if i in par_id]
        bacteries = _sans_imbriques([e for e in lies if e.type == TYPE_BACTERIE])
        sites = _sans_imbriques([e for e in lies if e.type in TYPES_SITE])
        mentions.append(MentionTriplet(bact, bacteries, sites[0] if sites else None))
    return mentions


def cle_site(texte: str | None) -> str | None:
    """Categorie normalisee du site : lexique anatomique, puis TSV du dataset ; sinon None."""
    if not texte or not str(texte).strip():
        return None
    res = categoriser_lexique(texte)
    if res:
        return res[0]
    return table_tsv().get(sans_accents(texte))


def cle_bacterie(texte: str | None) -> str | None:
    """Espece canonique par lexique seul ; None si inconnue ou si groupe sans espece (BGN, HACEK) :
    jamais de fusion sur l'inconnu, et un groupe n'est pas une espece a part."""
    canon = nb.normaliser_bacterie(texte)
    return None if canon == nb.NON_CATEGORISE else canon


def est_groupe_sans_espece(texte: str | None) -> bool:
    """'BGN', 'HACEK' : placeholder d'une bacterie identifiee plus tard ; vaut 'pas de bacterie' pour la fusion."""
    return texte is not None and nb.normaliser_bacterie(texte) == nb.NON_CATEGORISE


def fusionner(mentions: list[MentionTriplet]) -> list[Episode]:
    """Site (categorie) puis espece en repli ; orphelins regroupes.

    Les bacteries d'une meme mention (polymicrobien) restent dans le meme episode ; deux mentions
    d'especes differentes sur un meme site font deux episodes.
    """
    mentions = sorted(mentions, key=lambda m: m.bacteriemie.begin)
    # (cle_site, cle_espece) -> episode ; cle_espece None = espece inconnue / absente
    par_site: dict[tuple[str, str | None], Episode] = {}
    par_espece: dict[str, Episode] = {}
    orphelin: Episode | None = None
    episodes: list[Episode] = []

    def nouveau(m: MentionTriplet) -> Episode:
        ep = Episode([m], [], m.site)
        ep.ajouter_bacteries(m.bacteries)
        episodes.append(ep)
        return ep

    def rejoindre(ep: Episode, m: MentionTriplet) -> None:
        ep.mentions.append(m)
        ep.ajouter_bacteries(m.bacteries)
        if ep.site is None:
            ep.site = m.site

    def absorber(cible: Episode, source: Episode) -> None:
        """Fusionne deux episodes ouverts separement (espece sans site + site sans espece)."""
        cible.mentions.extend(source.mentions)
        cible.mentions.sort(key=lambda m: m.bacteriemie.begin)
        cible.ajouter_bacteries(source.bacteries)
        if cible.site is None:
            cible.site = source.site
        episodes.remove(source)
        for k, e in list(par_site.items()):
            if e is source:
                par_site[k] = cible
        for k, e in list(par_espece.items()):
            if e is source:
                par_espece[k] = cible

    def chercher(c_site: str | None, c_esp: str | None) -> Episode | None:
        if c_site is None:
            return par_espece.get(c_esp) if c_esp is not None else None
        ep = par_site.get((c_site, c_esp))
        if ep is None and c_esp is not None:
            # deux episodes peuvent attendre cette mention : celui de ce site ouvert sans bacterie
            # ('septicémie à BGN ... point de départ anal') et celui de cette espece ouvert sans site
            # ('Hémocultures ... Enterobacter aerogenes'). La mention les reunit.
            ep_site = par_site.get((c_site, None))
            if ep_site is not None and ep_site.bacteries:
                ep_site = None
            ep_esp = par_espece.get(c_esp)
            if ep_esp is not None and ep_esp.site is not None:
                ep_esp = None
            if ep_esp is not None and ep_site is not None and ep_esp is not ep_site:
                absorber(ep_esp, ep_site)
            ep = ep_esp or ep_site
        if ep is None and c_esp is None:
            # site connu, bacterie absente/inconnue : rejoint le premier episode de ce site
            ep = next((e for (s, _), e in par_site.items() if s == c_site), None)
        return ep

    for m in mentions:
        m = MentionTriplet(m.bacteriemie, [b for b in m.bacteries if not est_groupe_sans_espece(b.text)], m.site)
        c_site = cle_site(m.site.text) if m.site else None
        especes = list(dict.fromkeys(c for b in m.bacteries if (c := cle_bacterie(b.text)) is not None))
        if c_site is None and not especes:
            if m.bacteries or m.site is not None:
                # bacterie ou site present mais non normalisable : episode isole, jamais fusionne
                nouveau(m)
            elif orphelin is None:
                orphelin = nouveau(m)
            else:
                rejoindre(orphelin, m)
            continue
        ep = None
        for c_esp in especes or [None]:
            trouve = chercher(c_site, c_esp)
            if ep is not None and not any(e is ep for e in episodes):
                ep = trouve  # absorbe pendant la recherche
            elif ep is not None and trouve is not None and trouve is not ep:
                absorber(ep, trouve)
            ep = ep or trouve
        if ep is None:
            ep = nouveau(m)
        else:
            rejoindre(ep, m)
        for c_esp in especes or [None]:
            if c_site is not None:
                par_site.setdefault((c_site, c_esp), ep)
            if c_esp is not None:
                par_espece.setdefault(c_esp, ep)
    # Un CR qui documente au moins un episode (bacterie ou site) ne garde pas l'episode orphelin :
    # 'Hémocultures, ECBU prélevés' seul sur sa ligne n'est pas une seconde bacteriemie.
    if orphelin is not None and len(episodes) > 1:
        episodes.remove(orphelin)
    return episodes


def bornes_phrases(doc: Doc) -> list[tuple[int, int]]:
    """Bornes (debut, fin) des phrases d'un document spaCy ; le document entier si le decoupage echoue."""
    try:
        bornes = [(s.start_char, s.end_char) for s in doc.sents]
        if bornes:
            return bornes
    except ValueError as exc:
        logger.warning("Decoupage en phrases impossible ({}) : evidence = document entier", exc)
    return [(0, len(doc.text))]


def phrase_contenant(texte: str, phrases: list[tuple[int, int]], position: int) -> str:
    for debut, fin in phrases:
        if debut <= position < fin:
            return texte[debut:fin].strip()
    return ""


def lignes_predictions(
    report: str,
    texte: str,
    phrases: list[tuple[int, int]],
    entites: list[Entite],
    relations: list[tuple[str, str]],
    systeme: str,
) -> list[dict[str, Any]]:
    episodes = fusionner(extraire_mentions(entites, relations))
    if not episodes:
        return [{"report": report, "vide": True, "model": systeme}]
    lignes: list[dict[str, Any]] = []
    for k, ep in enumerate(episodes):
        ancre = ep.ancre
        lignes.append(
            {
                "report": report,
                "index": k,
                "bacteriemie": ancre.text,
                "bacterie_text": ep.bacterie.text if ep.bacterie else None,
                "bacteries_text": [b.text for b in ep.bacteries],
                "site_text": ep.site.text if ep.site else None,
                "evidence": phrase_contenant(texte, phrases, ancre.begin),
                "begin": ancre.begin,
                "end": ancre.end,
                "model": systeme,
                "mention_ids": [m.bacteriemie.id for m in ep.mentions],
            }
        )
    return lignes


def journaliser_document(report: str, entites: list[Entite], lignes: list[dict[str, Any]]) -> None:
    n_bact = sum(1 for e in entites if e.type == TYPE_BACTERIEMIE)
    logger.info(
        "{} : {} mention(s) de bacteriemie -> {} episode(s)",
        report,
        n_bact,
        0 if lignes[0].get("vide") else len(lignes),
    )
    for ligne in lignes:
        if not ligne.get("vide"):
            bacteries = " + ".join(ligne["bacteries_text"]) or None
            logger.info("    [{}]  {} -> {}", ligne["bacteriemie"], bacteries, ligne["site_text"])


def ecrire_predictions(split: str, systeme: str, lignes: list[dict[str, Any]], erreurs: list[dict[str, Any]]) -> Path:
    """Ecrit ``{split}_predictions_{systeme}.jsonl`` et son fichier d'erreurs ; renvoie le premier."""
    pred = config.SORTIES / f"{split}_predictions_{systeme}.jsonl"
    ecrire_jsonl(pred, lignes)
    ecrire_jsonl(config.SORTIES / f"{split}_predictions_{systeme}_erreurs.jsonl", erreurs)
    n_traites = len({ligne["report"] for ligne in lignes})
    n_triplets = sum(1 for ligne in lignes if not ligne.get("vide"))
    logger.info("{}/{} CR traites | {} triplets -> {}", n_traites, n_traites + len(erreurs), n_triplets, pred)
    return pred
