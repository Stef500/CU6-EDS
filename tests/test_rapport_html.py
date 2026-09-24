"""Tests de cu6.evaluation.rapport_html (sans parquet, sans navigateur)."""

from __future__ import annotations

import json

import pytest

from cu6 import config
from cu6.evaluation import rapport_html as vz

TEXTE = "Sepsis à E. coli sur pyélonéphrite. Hémocultures positives à SAMS <script>."


def _doc(report, gold, pred, paires, gna, pna):
    return {
        "report": report,
        "gold": gold,
        "pred": pred,
        "paires": paires,
        "gold_non_apparies": gna,
        "pred_non_apparies": pna,
    }


def _metriques():
    return {
        c: {"tp": 1, "fp": 1, "fn": 0, "precision": 0.5, "rappel": 1.0, "f1": 0.6667}
        for c in ("triplet_strict", "bacterie", "site")
    }


def evaluation_factice():
    g1 = {
        "report": "R1",
        "id": "ep1",
        "bacteriemie": "Sepsis",
        "bacterie_text": "E. coli",
        "bacterie": "escherichia coli",
        "site_text": "pyélonéphrite",
        "site": "urinaire",
        "mention_ids": [1],
        "bacterie_id": 2,
        "site_id": 3,
    }
    p_ok = {
        "report": "R1",
        "id": "pred0",
        "bacteriemie": "Sepsis",
        "bacterie_text": "E. coli",
        "bacterie": "escherichia coli",
        "site_text": "pyélonéphrite",
        "site": "urinaire",
        "evidence": "Sepsis à E. coli sur pyélonéphrite",
        "begin": None,
        "end": None,
    }
    p_fp = {
        "report": "R1",
        "id": "pred1",
        "bacteriemie": "Hémocultures",
        "bacterie_text": "SAMS <script>",
        "bacterie": "staphylococcus aureus",
        "site_text": None,
        "site": None,
        "evidence": "introuvable dans le texte",
        "begin": None,
        "end": None,
    }
    p_regles = {
        "report": "R1",
        "id": "pred0",
        "bacteriemie": "Sepsis",
        "bacterie_text": "E. coli",
        "bacterie": "escherichia coli",
        "site_text": "cathéter",
        "site": "dispositif",
        "evidence": None,
        "begin": 0,
        "end": 6,
    }
    return {
        "split": "train",
        "gold": "x",
        "n_gold": 1,
        "docs_predits": True,
        "systemes": {
            "LLM": {
                "variantes": {
                    "tous": {
                        "n_gold": 1,
                        "n_pred": 2,
                        "metriques": _metriques(),
                        "documents": [
                            _doc(
                                "R1",
                                [g1],
                                [p_ok, p_fp],
                                [{"gold": "ep1", "pred": "pred0", "bacterie_ok": True, "site_ok": True, "score": 3}],
                                [],
                                ["pred1"],
                            )
                        ],
                    },
                    "complets": {"n_gold": 1, "n_pred": 2, "metriques": _metriques(), "documents": []},
                },
                "docs_sans_prediction": [],
                "docs_predits_hors_gold": [],
            },
            "Regles": {
                "variantes": {
                    "tous": {
                        "n_gold": 1,
                        "n_pred": 1,
                        "metriques": _metriques(),
                        "documents": [
                            _doc(
                                "R1",
                                [g1],
                                [p_regles],
                                [{"gold": "ep1", "pred": "pred0", "bacterie_ok": True, "site_ok": False, "score": 2}],
                                [],
                                [],
                            ),
                            _doc("R2", [dict(g1, report="R2")], [], [], ["ep1"], []),
                        ],
                    },
                    "complets": {"n_gold": 1, "n_pred": 1, "metriques": _metriques(), "documents": []},
                },
                "docs_sans_prediction": ["R2"],
                "docs_predits_hors_gold": [],
            },
        },
    }


def textes_factices():
    return {
        "R1": {
            "full_text": TEXTE,
            "spans": [
                {"id": 1, "begin": 0, "end": 6, "text": "Sepsis", "label": "Bacteriemie", "negation": "Present"},
                {"id": 2, "begin": 9, "end": 16, "text": "E. coli", "label": "Bacterie", "negation": "Present"},
                {"id": 3, "begin": 21, "end": 34, "text": "pyélonéphrite", "label": "Site", "negation": "Present"},
            ],
        }
    }


def test_statut_document():
    ok = _doc(
        "R",
        [{"id": "ep1"}],
        [{"id": "p0"}],
        [{"gold": "ep1", "pred": "p0", "bacterie_ok": True, "site_ok": True}],
        [],
        [],
    )
    assert vz.statut_document(ok, absent=False) == "exact"
    assert vz.statut_document(ok, absent=True) == "absent"
    partiel = _doc(
        "R",
        [{"id": "ep1"}],
        [{"id": "p0"}],
        [{"gold": "ep1", "pred": "p0", "bacterie_ok": True, "site_ok": False}],
        [],
        [],
    )
    assert vz.statut_document(partiel, absent=False) == "partiel"
    manque = _doc("R", [{"id": "ep1"}], [], [], ["ep1"], [])
    assert vz.statut_document(manque, absent=False) == "manque"
    assert vz.statut_document(_doc("R", [], [], [], [], []), absent=False) == "exact"


def test_spans_predits_offsets_et_evidence():
    preds = [
        {"id": "a", "evidence": "E. coli", "begin": None, "end": None, "bacterie_text": "E. coli", "site_text": None},
        {"id": "b", "evidence": "absent", "begin": None, "end": None},
        {"id": "c", "evidence": None, "begin": 21, "end": 34},
    ]
    sp = vz.spans_predits("LLM", "#e53935", preds, TEXTE)
    assert [s["id"] for s in sp] == ["LLM_a", "LLM_c"]
    assert (sp[0]["begin"], sp[0]["end"]) == (9, 16) and sp[1]["text"] == "pyélonéphrite"


def test_construire_donnees():
    d = vz.construire_donnees(evaluation_factice(), textes_factices())
    assert d["systemes"] == ["LLM", "Regles"]
    assert [x["report"] for x in d["docs"]] == ["R1", "R2"]
    r1 = d["docs"][0]
    assert r1["systemes"]["LLM"]["statut"] == "partiel"  # 1 FP sur 1 gold
    assert r1["systemes"]["Regles"]["statut"] == "partiel"
    assert d["docs"][1]["systemes"]["Regles"]["statut"] == "absent"
    assert d["docs"][1]["html"] == "<i>texte indisponible</i>"
    # gold surligne + evidence LLM + offsets Regles, texte echappe
    assert 'class="sp s1 s' in r1["html"] and "pred-LLM" in r1["html"] and "pred-Regles" in r1["html"]
    assert "&lt;script&gt;" in r1["html"] and "<script>" not in r1["html"]


def test_page_complete():
    page = vz.construire_page(evaluation_factice(), textes_factices())
    assert "<title>Évaluation triplets CU6 — train</title>" in page
    # Le JSON embarque ne doit contenir aucun "</" (fermeture prematuree du <script>) ;
    # l'affichage passe par esc() cote JS.
    blob = page.split("const DATA = ", 1)[1].split(";\nconst esc", 1)[0]
    assert "</" not in blob and "<\\/i>" in blob
    assert page.count("</script>") == 1


def test_generer_page(monkeypatch):
    config.SORTIES.mkdir(parents=True)
    (config.SORTIES / "train_eval.json").write_text(
        json.dumps(evaluation_factice(), ensure_ascii=False), encoding="utf-8"
    )
    monkeypatch.setattr(vz.corpus, "charger_textes", lambda split: textes_factices())
    sortie = vz.generer_page("train")
    assert sortie == config.SORTIES / "train_eval.html"
    assert "<title>" in sortie.read_text(encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="Fichier absent"):
        vz.generer_page("dev")
