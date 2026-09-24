"""Ajout des annotations TRIPLET et EPISODE dans un CAS JSON Inception."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from cu6.corpus import TYPE_CONCEPT
from cu6.gold.episodes import LABEL_BACTERIEMIE, Episode, Mention, Triplet

if TYPE_CHECKING:
    import pandas as pd

TYPE_TRIPLET = "webanno.custom.TRIPLET"
TYPE_EPISODE = "webanno.custom.EPISODE"
SEP = " | "


class ErreurMapping(RuntimeError):
    """Le CAS ne correspond pas au document PARHAF (texte ou spans)."""


def injecter(
    cas_path: Path, texte: str, triplets: list[Triplet], episodes: list[Episode], out_path: Path, fusion: bool
) -> None:
    """Controle le mapping CAS / PARHAF, ajoute les TRIPLET (et EPISODE si ``fusion``), ecrit le CAS."""
    import cassis

    report = cas_path.stem
    with cas_path.open(encoding="utf-8") as f:
        cas = cassis.load_cas_from_json(f)
    if cas.sofa_string != texte:
        raise ErreurMapping(f"{report} : texte du CAS != full_text PARHAF")
    concepts = {fs.xmiID: fs for fs in cas.select(TYPE_CONCEPT)}
    ajouter_triplets_episodes(cas, concepts, report, triplets, episodes, fusion)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cas.to_json(out_path, pretty_print=True)
    logger.info("  CAS ecrit : {} ({} TRIPLET, {} EPISODE)", out_path, len(triplets), len(episodes) if fusion else 0)


def creer(
    report: str,
    texte: str,
    spans: pd.DataFrame,
    triplets: list[Triplet],
    episodes: list[Episode],
    out_path: Path,
    fusion: bool,
) -> None:
    """CAS neuf pour un corpus sans export Inception : un CONCEPT par mention, puis TRIPLET / EPISODE."""
    import cassis
    from cassis.typesystem import TYPE_NAME_ANNOTATION, TYPE_NAME_STRING

    ts = cassis.TypeSystem()
    concept = ts.create_type(TYPE_CONCEPT, supertypeName=TYPE_NAME_ANNOTATION)
    ts.create_feature(concept, "LABEL", rangeType=TYPE_NAME_STRING)
    ts.create_feature(concept, "NEGATION", rangeType=TYPE_NAME_STRING)
    cas = cassis.Cas(typesystem=ts)
    cas.sofa_string = texte
    concepts: dict[int, Any] = {}
    for r in spans[spans["report"] == report].itertuples(index=False):
        fs = concept(begin=int(r.begin), end=int(r.end), LABEL=r.attribute_LABEL, NEGATION=r.attribute_NEGATION)
        cas.add(fs)
        concepts[int(r.span_id)] = fs
    ajouter_triplets_episodes(cas, concepts, report, triplets, episodes, fusion)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cas.to_json(out_path, pretty_print=True)
    logger.info("  CAS cree : {} ({} TRIPLET, {} EPISODE)", out_path, len(triplets), len(episodes) if fusion else 0)


def ajouter_triplets_episodes(
    cas: Any, concepts: dict[int, Any], report: str, triplets: list[Triplet], episodes: list[Episode], fusion: bool
) -> None:
    """Ajoute les types et annotations TRIPLET / EPISODE ; ``concepts[id]`` = CONCEPT de la mention ``id``."""
    from cassis.typesystem import (
        TYPE_NAME_ANNOTATION,
        TYPE_NAME_BOOLEAN,
        TYPE_NAME_FS_ARRAY,
        TYPE_NAME_INTEGER,
        TYPE_NAME_STRING,
    )

    def concept(m: Mention):
        fs = concepts.get(m.id)
        if fs is None or fs.begin != m.begin or fs.end != m.end or m.label != fs.LABEL:
            raise ErreurMapping(
                f"{report} : span {m.id} ({m.label} {m.begin}-{m.end}) introuvable ou different dans le CAS"
            )
        return fs

    ts = cas.typesystem
    C = ts.get_type(TYPE_CONCEPT)
    T = ts.create_type(TYPE_TRIPLET, supertypeName=TYPE_NAME_ANNOTATION)
    ts.create_feature(T, "bacteriemie", rangeType=C)
    ts.create_feature(T, "bacteries", rangeType=TYPE_NAME_FS_ARRAY, elementType=C)
    ts.create_feature(T, "sites", rangeType=TYPE_NAME_FS_ARRAY, elementType=C)
    for nom in (
        "bacteriemie_text",
        "bacteries_text",
        "sites_text",
        "sites_categorie",
        "sites_categorie_uniques",
        "negation",
    ):
        ts.create_feature(T, nom, rangeType=TYPE_NAME_STRING)
    ts.create_feature(T, "episode_id", rangeType=TYPE_NAME_INTEGER)
    FSArray = ts.get_type(TYPE_NAME_FS_ARRAY)

    def tableau(elements: list[Any]):
        # cassis serialise un FSArray vide sans cle 'elements' et ne sait plus le relire :
        # on met null quand la liste est vide.
        return FSArray(elements=elements) if elements else None

    fs_triplets: dict[int, Any] = {}
    for t in triplets:
        bact_fs = [concept(b) for b in t.bacteries]
        site_fs = [concept(Mention(s.id, s.text, s.begin, s.end, s.label)) for s in t.sites]
        fs = T(
            begin=t.begin,
            end=t.end,
            bacteriemie=concept(Mention(t.bacteriemie_id, t.bacteriemie_text, t.begin, t.end, LABEL_BACTERIEMIE)),
            bacteries=tableau(bact_fs),
            sites=tableau(site_fs),
            bacteriemie_text=t.bacteriemie_text,
            bacteries_text=SEP.join(b.text for b in t.bacteries),
            sites_text=SEP.join(s.text for s in t.sites),
            sites_categorie=SEP.join(s.categorie for s in t.sites),
            sites_categorie_uniques=SEP.join(t.site_categories_uniques),
            negation=t.negation,
            episode_id=t.episode_id,
        )
        cas.add(fs)
        fs_triplets[t.bacteriemie_id] = fs

    if fusion:
        E = ts.create_type(TYPE_EPISODE, supertypeName=TYPE_NAME_ANNOTATION)
        ts.create_feature(E, "episode_id", rangeType=TYPE_NAME_INTEGER)
        ts.create_feature(E, "mentions", rangeType=TYPE_NAME_FS_ARRAY, elementType=T)
        ts.create_feature(E, "bacterie", rangeType=C)
        ts.create_feature(E, "bacteries", rangeType=TYPE_NAME_FS_ARRAY, elementType=C)
        ts.create_feature(E, "site", rangeType=C)
        for nom in (
            "bacteriemie_text",
            "mentions_text",
            "bacterie_text",
            "bacteries_text",
            "bacteries_espece",
            "site_text",
            "site_categorie",
            "justification",
            "source",
        ):
            ts.create_feature(E, nom, rangeType=TYPE_NAME_STRING)
        ts.create_feature(E, "polymicrobien", rangeType=TYPE_NAME_BOOLEAN)
        for ep in episodes:
            mentions = [fs_triplets[m] for m in ep.mention_ids]
            premiere = min(mentions, key=lambda m: m.begin)
            cas.add(
                E(
                    begin=premiere.begin,
                    end=premiere.end,
                    episode_id=ep.episode_id,
                    mentions=tableau(mentions),
                    bacteriemie_text=ep.bacteriemie_text,
                    mentions_text=SEP.join(ep.mention_texts),
                    bacterie=concepts.get(ep.bacterie_id) if ep.bacterie_id is not None else None,
                    site=concepts.get(ep.site_id) if ep.site_id is not None else None,
                    bacteries=tableau([concepts[b["id"]] for b in ep.bacteries if b["id"] in concepts]),
                    bacterie_text=ep.bacterie_text,
                    bacteries_text=SEP.join(b["text"] for b in ep.bacteries),
                    bacteries_espece=SEP.join(b["espece"] for b in ep.bacteries),
                    polymicrobien=ep.polymicrobien,
                    site_text=ep.site_text,
                    site_categorie=ep.site_categorie,
                    justification=ep.justification,
                    source=ep.source,
                )
            )
