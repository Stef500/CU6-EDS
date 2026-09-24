"""Extraction par le modele NER EDS-NLP, puis memes regles et meme fusion que le moteur de regles.

Chaine : entites du modele -> relations par co-occurrence dans la phrase -> regles custom adaptees
au NER + cloture transitive -> ``fusion`` (mentions, episodes, lignes de predictions).

La structure de matches imite celle d'ezannot : entites ``T*`` (``is_entity=True``), noeuds de
relation ``R_*`` (``is_entity=False``), champ ``related`` bidirectionnel.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger
from spacy.tokens import Doc
from tqdm import tqdm

from cu6 import config
from cu6.extraction import fusion
from cu6.extraction import regles_custom as c
from cu6.extraction.regles_custom import IdsParType, Matches
from cu6.vendor.ezannot.toolbox import slugify

if TYPE_CHECKING:
    from edsnlp import Pipeline

SYSTEME = "ner"

# (type 1, type 2) -> type de la relation creee quand les deux sont dans la meme phrase
PAIRES_RELATIONS = [
    (c.SITE, c.BACTERIEMIE, c.SITE_ET_BACTERIEMIE),
    (c.SITE, c.BACTERIE, c.SITE_ET_BACTERIE),
    (c.DATE_HEMOCULTURE, c.BACTERIEMIE, c.DATE_ET_BACTERIEMIE),
    (c.DATE_HEMOCULTURE, c.BACTERIE, c.DATE_ET_BACTERIE),
    (c.INFECTION, c.BACTERIEMIE, c.INFECTION_ET_BACTERIEMIE),
    (c.INFECTION, c.BACTERIE, c.INFECTION_ET_BACTERIE),
    (c.BACTERIE, c.BACTERIEMIE, c.BACTERIE_ET_BACTERIEMIE),
]


def type_relie(label: str) -> str:
    """Type sous lequel un label du modele est relie : ``Site_primaire`` (schema BactHub) vaut ``Site``."""
    slug = slugify(label)
    return c.SITE if slug == c.SITE_PRIMAIRE else slug


def build_matches_from_doc(doc: Doc) -> tuple[Matches, IdsParType, dict[str, str]]:
    """(matches_by_id, matches_by_ent_types, libelles d'origine par id) depuis les entites du doc."""
    matches_by_id: Matches = {}
    matches_by_ent_types: IdsParType = {}

    def add_match(
        match_id: str, type_slug: str, related_ids: list[str], text: str, start: int, end: int, is_entity: bool
    ) -> None:
        matches_by_id.setdefault(match_id, []).append(
            {
                "type": {type_slug},
                "related": related_ids,
                "text": text,
                "start": start,
                "end": end,
                "is_entity": is_entity,
            }
        )
        matches_by_ent_types.setdefault(type_slug, set()).add(match_id)

    doc_ent_map = {}
    ent_original_labels: dict[str, str] = {}
    for i, ent in enumerate(doc.ents, 1):
        ent_id = f"T{i}"
        ent_original_labels[ent_id] = ent.label_
        add_match(ent_id, type_relie(ent.label_), [], ent.text, ent.start_char, ent.end_char, is_entity=True)
        doc_ent_map[ent] = ent_id

    try:
        sentences = list(doc.sents)
    except (ValueError, AttributeError):
        logger.warning("Pas de frontieres de phrases : le document entier vaut une phrase")
        sentences = [doc[:]]

    for sent in sentences:
        try:
            sent_ents = list(sent.ents)
        except AttributeError:
            sent_ents = [e for e in doc.ents if e.start >= sent.start and e.end <= sent.end]

        for i in range(len(sent_ents)):
            for j in range(i + 1, len(sent_ents)):
                e1, e2 = sent_ents[i], sent_ents[j]
                s1, s2 = type_relie(e1.label_), type_relie(e2.label_)
                type_relation = next((rel for a, b, rel in PAIRES_RELATIONS if {s1, s2} == {a, b}), None)
                if type_relation is None:
                    continue
                rel_id = f"R_{len(matches_by_id)}"
                id1, id2 = doc_ent_map[e1], doc_ent_map[e2]
                add_match(
                    rel_id,
                    type_relation,
                    [id1, id2],
                    f"{e1.text} - {e2.text}",
                    min(e1.start_char, e2.start_char),
                    max(e1.end_char, e2.end_char),
                    is_entity=False,
                )
                # les regles custom naviguent des entites vers leurs relations
                matches_by_id[id1][0]["related"].append(rel_id)
                matches_by_id[id2][0]["related"].append(rel_id)

    return matches_by_id, matches_by_ent_types, ent_original_labels


def _garder_si_lie(
    matches_by_id: Matches, matches_by_ent_types: IdsParType, type_entite: str, rel_bacteriemie: str, rel_bacterie: str
) -> tuple[Matches, IdsParType]:
    """Garde une entite de ``type_entite`` si elle est en relation avec une bacteriemie, ou avec une
    bacterie elle-meme en relation avec une bacteriemie ; supprime les autres."""
    kept: set[str] = set()
    candidates = matches_by_ent_types.get(type_entite, set())

    for ent_id in candidates:
        if ent_id not in matches_by_id:
            continue
        for rel_id in matches_by_id[ent_id][0].get("related", []):
            if rel_id not in matches_by_id:
                continue
            rel_match = matches_by_id[rel_id][0]
            rel_types = rel_match.get("type", set())

            if rel_bacteriemie in rel_types:
                kept.add(ent_id)
                break

            if rel_bacterie in rel_types:
                for other_id in rel_match.get("related", []):
                    if other_id == ent_id or other_id not in matches_by_id:
                        continue
                    other_match = matches_by_id[other_id][0]
                    if c.BACTERIE not in other_match.get("type", set()):
                        continue
                    for bact_rel_id in other_match.get("related", []):
                        if bact_rel_id not in matches_by_id:
                            continue
                        if c.BACTERIE_ET_BACTERIEMIE in matches_by_id[bact_rel_id][0].get("type", set()):
                            kept.add(ent_id)
                            break
                    if ent_id in kept:
                        break

    for ent_id in candidates - kept:
        if ent_id in matches_by_id:
            del matches_by_id[ent_id]
    matches_by_ent_types[type_entite] = kept
    return matches_by_id, matches_by_ent_types


def get_site_ner(matches_by_id: Matches, matches_by_ent_types: IdsParType) -> tuple[Matches, IdsParType]:
    return _garder_si_lie(matches_by_id, matches_by_ent_types, c.SITE, c.SITE_ET_BACTERIEMIE, c.SITE_ET_BACTERIE)


def get_infection_ner(matches_by_id: Matches, matches_by_ent_types: IdsParType) -> tuple[Matches, IdsParType]:
    return _garder_si_lie(
        matches_by_id, matches_by_ent_types, c.INFECTION, c.INFECTION_ET_BACTERIEMIE, c.INFECTION_ET_BACTERIE
    )


def get_date_hemoculture_ner(matches_by_id: Matches, matches_by_ent_types: IdsParType) -> tuple[Matches, IdsParType]:
    return _garder_si_lie(
        matches_by_id, matches_by_ent_types, c.DATE_HEMOCULTURE, c.DATE_ET_BACTERIEMIE, c.DATE_ET_BACTERIE
    )


REGLES_CUSTOM = [get_site_ner, get_infection_ner, get_date_hemoculture_ner, c.transitive_closure]


def segmenter_phrases(doc: Doc) -> Doc:
    """Coupe apres une ponctuation forte suivie d'une majuscule ou d'un nombre, et a chaque saut de ligne.

    Jamais sur ':' : "Hémocultures : 3 flacons positifs à E. coli" doit rester une phrase, le lien
    bacteriemie -> bacterie en depend. Les en-tetes seuls sur leur ligne sont coupes par le saut de ligne.
    """
    if len(doc) == 0:
        return doc
    doc[0].is_sent_start = True
    for i in range(1, len(doc)):
        token = doc[i]
        prev_token = doc[i - 1]
        is_boundary = False
        if prev_token.text in [".", "!", "?", "...", ";"]:
            if token.text and (token.text[0].isupper() or token.is_digit):
                is_boundary = True
        # le saut de ligne est un token a part ('\n', '\n\n', ' \n'...) ou, rarement, l'espace final du precedent
        elif (prev_token.is_space and "\n" in prev_token.text) or "\n" in prev_token.whitespace_:
            is_boundary = True

        if is_boundary:
            token.is_sent_start = True
        elif token.is_sent_start is None:
            token.is_sent_start = False
    return doc


DEPOT_HF = re.compile(r"[\w.-]+/[\w.-]+(@[\w.-]+)?")


def resoudre_modele(spec: str) -> Path:
    """Dossier local s'il existe, sinon depot Hugging Face ``proprietaire/nom[@revision]``.

    Le modele par defaut, s'il n'est pas sur la machine, est pris dans ``config.MODELE_NER_HF``.
    Le telechargement va dans le cache Hugging Face et n'a lieu qu'une fois.
    """
    local = Path(spec) if Path(spec).is_absolute() else config.RACINE / spec
    if local.exists():
        return local
    if spec == config.MODELE_NER_DEFAUT:
        logger.info("Modele local absent ({}) : depot Hugging Face {}", local, config.MODELE_NER_HF)
        spec = config.MODELE_NER_HF
    elif not DEPOT_HF.fullmatch(spec):
        raise FileNotFoundError(f"Modele introuvable : {local}")

    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import RepositoryNotFoundError, RevisionNotFoundError

    repo, _, revision = spec.partition("@")
    logger.info("Telechargement du modele {} (revision {})", repo, revision or "main")
    try:
        return Path(snapshot_download(repo_id=repo, revision=revision or None))
    except (RepositoryNotFoundError, RevisionNotFoundError) as exc:
        raise FileNotFoundError(
            f"Depot Hugging Face {spec} introuvable ou prive : renseigner HF_TOKEN dans .env, "
            "ou passer un dossier local par --model-path"
        ) from exc


def charger_pipeline(chemin: Path) -> Pipeline:
    """Charge le modele EDS-NLP et place le segmenteur de phrases en tete (base des relations par phrase)."""
    import edsnlp

    logger.info("Chargement du modele NER {}", chemin)
    nlp = edsnlp.load(chemin)
    nlp.add_pipe(segmenter_phrases, name="custom_sentencizer", first=True)
    logger.info("Composants du pipeline : {}", nlp.pipe_names)
    return nlp


def appliquer_regles(doc: Doc) -> tuple[Matches, dict[str, str]]:
    """(matches_by_id, libelles d'origine) apres relations par phrase, regles custom NER et cloture transitive."""
    matches_by_id, matches_by_ent_types, ent_original_labels = build_matches_from_doc(doc)
    for regle in REGLES_CUSTOM:
        matches_by_id, matches_by_ent_types = regle(matches_by_id, matches_by_ent_types)
    return matches_by_id, ent_original_labels


def depuis_matches(matches_by_id: Matches, labels: dict[str, str]) -> tuple[list[fusion.Entite], list[tuple[str, str]]]:
    """Entites (types = libelles d'origine du modele) et paires ``(id, id_lie)``.

    Les ids lies qui ne sont pas des entites (noeuds ``R_*``, entites supprimees) sont laisses tels
    quels : ``fusion.extraire_mentions`` les ignore.
    """
    entites: list[fusion.Entite] = []
    relations: list[tuple[str, str]] = []
    for mid, ms in matches_by_id.items():
        m = ms[0]
        if not m.get("is_entity", False):
            continue
        type_ = labels.get(mid) or next(iter(m["type"]))
        entites.append(fusion.Entite(id=mid, type=type_, begin=int(m["start"]), end=int(m["end"]), text=str(m["text"])))
        relations.extend((mid, r) for r in m.get("related", []))
    entites.sort(key=lambda e: e.begin)
    return entites, relations


def extraire(rapports: list[dict[str, str]], modele: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(lignes de predictions, lignes d'erreurs) pour des CR ``{"id", "texte"}``."""
    if not rapports:
        return [], []
    nlp = charger_pipeline(resoudre_modele(modele))
    lignes_pred: list[dict[str, Any]] = []
    lignes_err: list[dict[str, Any]] = []
    for rap in tqdm(rapports, desc="Extraction NER", unit="CR", file=sys.stderr, dynamic_ncols=True):
        try:
            doc = nlp(rap["texte"])
            matches, labels = appliquer_regles(doc)
            entites, relations = depuis_matches(matches, labels)
            lignes = fusion.lignes_predictions(
                rap["id"], rap["texte"], fusion.bornes_phrases(doc), entites, relations, SYSTEME
            )
        except Exception as exc:
            logger.error("{} : echec ({})", rap["id"], exc)
            lignes_err.append({"report": rap["id"], "error": str(exc)})
            continue
        lignes_pred.extend(lignes)
        fusion.journaliser_document(rap["id"], entites, lignes)
    return lignes_pred, lignes_err
