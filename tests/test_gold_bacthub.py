"""Gold et chaine complete sur un mini corpus brat (BactHub) : ni reseau, ni modele."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from cu6 import config, corpus, llm_client
from cu6.corpus import TYPE_CONCEPT, ecrire_jsonl, lire_jsonl
from cu6.evaluation.metriques import evaluer_split
from cu6.evaluation.rapport_html import generer_page
from cu6.gold import episodes as eg
from cu6.gold.cas import PREFIXE_EPISODE
from cu6.gold.generer import generer_gold

LIGNES = [
    "Bacteriemie a Escherichia coli d'origine urinaire.",
    "ECBU positif a E. coli : pyelonephrite.",
    "Hemocultures positives.",
    "Prelevement de catheter positif a S. aureus.",
    "Spondylodiscite secondaire.",
]
TEXTE = "\n".join(LIGNES)
# (id, label, mention, ligne, attribut brat)
ENTITES = [
    (1, "Bacteriemie", "Bacteriemie", 0, ""),
    (2, "Bacterie", "Escherichia coli", 0, ""),
    (3, "Site_primaire", "urinaire", 0, "Direct"),
    (4, "Bacterie", "E. coli", 1, ""),
    (5, "Infection", "pyelonephrite", 1, "Indirect"),
    (6, "Bacteriemie", "Hemocultures positives", 2, ""),
    (7, "Site_primaire", "catheter", 3, "Indirect"),
    (8, "Bacterie", "S. aureus", 3, ""),
    (9, "Site_secondaire", "Spondylodiscite", 4, ""),
]


def ann(entites: list[tuple[int, str, str, int, str]]) -> str:
    lignes = []
    for i, label, mention, ligne, attribut in entites:
        debut = TEXTE.index(LIGNES[ligne]) + LIGNES[ligne].index(mention)
        lignes.append(f"T{i}\t{label} {debut} {debut + len(mention)}\t{mention}")
        if attribut:
            lignes.append(f"A{i}\t{attribut} T{i}")
    return "\n".join(lignes) + "\n"


def par_lignes(texte: str) -> list[tuple[int, int]]:
    bornes, position = [], 0
    for ligne in texte.split("\n"):
        bornes.append((position, position + len(ligne)))
        position += len(ligne) + 1
    return bornes


def spans_brat(entites: list[tuple[int, str, str, int, str]] = ENTITES) -> pd.DataFrame:
    config.choisir_corpus("bacthub")
    dossier = config.BACTHUB_DIR / "test"
    dossier.mkdir(parents=True, exist_ok=True)
    (dossier / "cr.txt").write_text(TEXTE, encoding="utf-8")
    (dossier / "cr.ann").write_text(ann(entites), encoding="utf-8")
    return corpus.charger_tables("test")[1]


def triplets(entites: list[tuple[int, str, str, int, str]] = ENTITES) -> list[eg.Triplet]:
    return eg.triplets_par_cooccurrence("cr", spans_brat(entites), par_lignes(TEXTE))[0]


def test_un_triplet_par_bacteriemie() -> None:
    assert [(t.report, t.bacteriemie_id, t.bacteriemie_text, t.negation) for t in triplets()] == [
        ("cr", 1, "Bacteriemie", "Present"),
        ("cr", 6, "Hemocultures positives", "Present"),
    ]


def test_cooccurrence_dans_la_phrase() -> None:
    t1, t6 = triplets()
    assert [b.id for b in t1.bacteries] == [2]
    assert 3 in [s.id for s in t1.sites]
    assert t6.bacteries == [] and t6.sites == []


def test_site_indirect_relie_par_l_espece() -> None:
    t1, _ = triplets()
    assert [(s.id, s.label) for s in t1.sites] == [(3, "Site_primaire"), (5, "Infection")]


def test_site_indirect_sans_bacteriemie_de_meme_espece_ignore() -> None:
    assert 7 not in [s.id for t in triplets() for s in t.sites]


def test_site_secondaire_exclu() -> None:
    avec_secondaire = [*ENTITES, (10, "Site_secondaire", "origine", 0, "")]
    assert {s.label for t in triplets(avec_secondaire) for s in t.sites} == {"Site_primaire", "Infection"}


def test_site_non_indirect_hors_phrase_non_relie() -> None:
    sans_attribut = [e if e[0] != 5 else (5, "Infection", "pyelonephrite", 1, "") for e in ENTITES]
    t1, _ = triplets(sans_attribut)
    assert [s.id for s in t1.sites] == [3]


def test_segmenteur_coupe_sur_les_lignes() -> None:
    bornes = eg.segmenteur_phrases()(TEXTE)
    assert len(bornes) == len(LIGNES)
    assert TEXTE[bornes[2][0] : bornes[2][1]].strip() == LIGNES[2]


FUSION = {
    "episodes": [
        {"mentions": [1, 6], "bacterie": "Escherichia coli", "site_primaire": "urinaire", "justification": "meme germe"}
    ]
}


def test_chaine_gold_evaluation_page(monkeypatch: pytest.MonkeyPatch) -> None:
    """Le corpus brat suit la chaine de PARHAF : gold en episodes, evaluation par episodes, page HTML."""
    cassis = pytest.importorskip("cassis")
    spans_brat()
    monkeypatch.setattr(llm_client, "appeler", lambda *a, **k: json.dumps(FUSION))

    resume = generer_gold("test", llm_sites=False)

    assert "Episodes            : 1" in resume and "docs en repli     : 0" in resume
    (episode,) = lire_jsonl(config.GOLD / "test_episodes.jsonl")
    assert episode["mention_ids"] == [1, 6] and episode["site_categorie"] == "urinaire"
    assert (config.CACHE_FUSION / "test" / "cr.json").exists()
    assert (config.DATASET_DIR / "test" / "episodes.parquet").exists()

    with (config.CAS_GOLD / "TEST" / "cr.json").open(encoding="utf-8") as f:
        cas = cassis.load_cas_from_json(f)
    assert cas.sofa_string == TEXTE
    assert {c.LABEL for c in cas.select(TYPE_CONCEPT)} >= {"Bacteriemie", "Site_secondaire"}
    assert [len(list(cas.select(f"{PREFIXE_EPISODE}1{s}"))) for s in ("", "_GOLD")] == [2, 1]
    (gold,) = cas.select(f"{PREFIXE_EPISODE}1_GOLD")
    assert gold.site_categorie == "urinaire" and gold.polymicrobien is False
    assert {c.xmiID for c in cas.select(TYPE_CONCEPT) if c.ELEMENT_EPISODE == 1} >= {1, 6}

    prediction = {
        "report": "cr",
        "index": 0,
        "bacteriemie": "Bacteriemie",
        "bacterie_text": "E. coli",
        "site_text": "origine urinaire",
        "evidence": LIGNES[0],
    }
    ecrire_jsonl(config.SORTIES / "test_predictions_regles.jsonl", [prediction])
    resultats = evaluer_split("test")
    assert resultats["systemes"]["Regles"]["variantes"]["tous"]["metriques"]["triplet_strict"]["f1"] == 1.0

    page = generer_page("test")
    assert page == config.SORTIES / "test_eval.html" and config.SORTIES.name == "bacthub"
    assert "Hemocultures positives" in Path(page).read_text(encoding="utf-8")
