"""Tests de cu6.evaluation.metriques (aucun appel reseau)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cu6 import config
from cu6.evaluation import metriques as ev
from cu6.normalisation import bacterie as nb
from cu6.normalisation import site as ns

NC = ev.NON_CATEGORISE


def item(report, ident, bact, site, bact_text="x", site_text="y"):
    return ev.Item(
        report=report,
        ident=ident,
        bacteriemie="bacteriemie",
        bacterie_text=bact_text if bact is not None else None,
        bacterie=bact,
        site_text=site_text if site is not None else None,
        site=site,
    )


# egalite


@pytest.mark.parametrize(
    "a, b, attendu",
    [
        ("escherichia coli", "escherichia coli", True),
        ("escherichia coli", "klebsiella pneumoniae", False),
        (None, None, True),
        (None, "urinaire", False),
        ("urinaire", None, False),
        (NC, NC, False),
        (NC, "escherichia coli", False),
    ],
)
def test_egal(a, b, attendu):
    assert ev.egal(a, b) is attendu


# appariement


def test_appariement_parfait():
    g = [item("d", "ep1", "escherichia coli", "urinaire")]
    p = [item("d", "pred0", "escherichia coli", "urinaire")]
    paires = ev.apparier(g, p)
    assert len(paires) == 1 and paires[0].score == 3


def test_appariement_bacterie_ok_site_faux():
    g = [item("d", "ep1", "escherichia coli", "urinaire")]
    p = [item("d", "pred0", "escherichia coli", "digestif")]
    paires = ev.apparier(g, p)
    assert len(paires) == 1 and paires[0].bacterie_ok and not paires[0].site_ok


def test_appariement_null_egal_null():
    g = [item("d", "ep1", "staphylococcus epidermidis", None)]
    p = [item("d", "pred0", "staphylococcus epidermidis", None)]
    assert ev.apparier(g, p)[0].score == 3


def test_appariement_non_categorise_jamais_egal():
    g = [item("d", "ep1", NC, "urinaire")]
    p = [item("d", "pred0", NC, "urinaire")]
    paires = ev.apparier(g, p)
    assert len(paires) == 1 and not paires[0].bacterie_ok and paires[0].site_ok


def test_appariement_aucun_score_nul():
    g = [item("d", "ep1", "escherichia coli", "urinaire")]
    p = [item("d", "pred0", "klebsiella pneumoniae", "digestif")]
    assert ev.apparier(g, p) == []


def test_appariement_optimal_deux_gold_une_pred():
    g = [item("d", "ep1", "escherichia coli", "digestif"), item("d", "ep2", "escherichia coli", "urinaire")]
    p = [item("d", "pred0", "escherichia coli", "urinaire")]
    paires = ev.apparier(g, p)
    assert len(paires) == 1 and paires[0].gold.ident == "ep2" and paires[0].score == 3


def test_appariement_optimal_croise():
    """L'affectation globale doit preferer deux paires (2+3) a une seule paire parfaite mal placee."""
    g = [item("d", "ep1", "escherichia coli", "urinaire"), item("d", "ep2", "klebsiella pneumoniae", "digestif")]
    p = [
        item("d", "pred0", "klebsiella pneumoniae", "digestif"),
        item("d", "pred1", "escherichia coli", "respiratoire"),
    ]
    paires = {(pa.gold.ident, pa.pred.ident): pa.score for pa in ev.apparier(g, p)}
    assert paires == {("ep1", "pred1"): 2, ("ep2", "pred0"): 3}


# metriques / evaluer


def test_evaluer_variantes_et_docs_sans_prediction():
    golds = [
        item("d1", "ep1", "escherichia coli", "urinaire"),
        item("d1", "ep2", "staphylococcus epidermidis", None),  # incomplet
        item("d2", "ep1", "streptococcus pneumoniae", "respiratoire"),  # doc sans prediction
    ]
    preds = [
        item("d1", "pred0", "escherichia coli", "urinaire"),
        item("d1", "pred1", "staphylococcus epidermidis", "dispositif"),
        item("d3", "pred0", "escherichia coli", "urinaire"),  # doc hors gold
    ]
    res = ev.evaluer(golds, preds)
    assert res["docs_sans_prediction"] == ["d2"]
    assert res["docs_predits_hors_gold"] == ["d3"]

    tous = res["variantes"]["tous"]
    assert (tous["n_gold"], tous["n_pred"]) == (3, 2)
    m = tous["metriques"]
    assert m["triplet_strict"] == {"tp": 1, "fp": 1, "fn": 2, "precision": 0.5, "rappel": 0.3333, "f1": 0.4}
    assert (m["bacterie"]["tp"], m["site"]["tp"]) == (2, 1)
    for crit in ev.CRITERES:
        assert m[crit]["tp"] + m[crit]["fn"] == 3 and m[crit]["tp"] + m[crit]["fp"] == 2

    complets = res["variantes"]["complets"]
    assert (complets["n_gold"], complets["n_pred"]) == (2, 2)
    assert complets["metriques"]["triplet_strict"]["tp"] == 1
    assert complets["metriques"]["bacterie"]["tp"] == 1  # ep2 retire -> pred1 devient FP

    doc1 = tous["documents"][0]
    assert doc1["report"] == "d1" and doc1["gold_non_apparies"] == [] and doc1["pred_non_apparies"] == []
    doc2 = tous["documents"][1]
    assert doc2["gold_non_apparies"] == ["ep1"] and doc2["paires"] == []


def test_metriques_vides():
    m = ev.metriques([], 0, 0)
    assert all(v["f1"] == 0.0 for v in m.values())


# bout en bout (sans LLM)


def test_evaluer_split_bout_en_bout():
    sorties = config.SORTIES
    sorties.mkdir(parents=True)
    config.GOLD.mkdir(parents=True)
    gold = config.GOLD / "train_episodes.jsonl"
    gold.write_text(
        "\n".join(
            json.dumps(x, ensure_ascii=False)
            for x in [
                {
                    "report": "R1",
                    "episode_id": 1,
                    "bacteriemie_text": "hémocultures positives",
                    "bacterie_text": "E.coli",
                    "site_text": "pyélonéphrite",
                    "site_categorie": "urinaire",
                },
                {
                    "report": "R1",
                    "episode_id": 2,
                    "bacteriemie_text": "bactériémie",
                    "bacterie_text": "SAMS",
                    "site_text": None,
                    "site_categorie": None,
                },
            ]
        ),
        encoding="utf-8",
    )
    pred = sorties / "train_predictions_llm.jsonl"
    pred.write_text(
        "\n".join(
            json.dumps(x, ensure_ascii=False)
            for x in [
                {
                    "report": "R1",
                    "index": 0,
                    "bacteriemie": "hémocultures positives",
                    "bacterie_text": "Escherichia coli",
                    "site_text": "pyélonéphrite aiguë",
                    "evidence": "pyélonéphrite aiguë à E. coli",
                    "model": "m",
                },
                {
                    "report": "R1",
                    "index": 1,
                    "bacteriemie": "bactériémie",
                    "bacterie_text": "Staphylococcus aureus",
                    "site_text": "cathéter",
                    "evidence": "bactériémie sur cathéter",
                    "model": "m",
                },
                {"report": "R2", "error": "boom"},
                {"report": "R3", "vide": True, "model": "m"},
            ]
        ),
        encoding="utf-8",
    )
    # gold supplementaire : R3 (traite, vide) et R4 (jamais soumis)
    with gold.open("a", encoding="utf-8") as f:
        for rep in ("R3", "R4"):
            f.write(
                "\n"
                + json.dumps(
                    {
                        "report": rep,
                        "episode_id": 1,
                        "bacteriemie_text": "b",
                        "bacterie_text": "SAMS",
                        "site_text": "escarre",
                        "site_categorie": "peau-parties-molles",
                    },
                    ensure_ascii=False,
                )
            )

    # second systeme (regles) avec offsets, pour verifier la sortie multi-systemes
    (sorties / "train_predictions_regles.jsonl").write_text(
        json.dumps(
            {
                "report": "R1",
                "index": 0,
                "bacteriemie": "bactériémie",
                "bacterie_text": "E. coli",
                "site_text": "cathéter",
                "evidence": None,
                "begin": 10,
                "end": 21,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    # le fichier d'erreurs ne doit pas etre pris pour un systeme
    (sorties / "train_predictions_llm_erreurs.jsonl").write_text("", encoding="utf-8")

    sortie = ev.evaluer_split("train")
    assert sortie == json.loads((sorties / "train_eval.json").read_text(encoding="utf-8"))
    assert sorted(sortie["systemes"]) == ["LLM", "Regles"]
    res = sortie["systemes"]["LLM"]
    m = res["variantes"]["tous"]["metriques"]
    assert res["variantes"]["tous"]["n_gold"] == 4
    assert m["bacterie"]["tp"] == 2 and m["site"]["tp"] == 1 and m["triplet_strict"]["tp"] == 1
    md = (sorties / "train_eval_LLM.md").read_text(encoding="utf-8")
    assert "| tous | triplet_strict | 4 | 2 | 1 | 1 | 3 |" in md
    assert "escherichia coli" in md and "dispositif" in md
    regles = sortie["systemes"]["Regles"]
    assert regles["variantes"]["tous"]["metriques"]["bacterie"]["tp"] == 1
    assert regles["variantes"]["tous"]["metriques"]["site"]["tp"] == 0
    pred_regles = regles["variantes"]["tous"]["documents"][0]["pred"][0]
    assert pred_regles["begin"] == 10 and pred_regles["site"] == "dispositif"
    gold_r1 = res["variantes"]["tous"]["documents"][0]["gold"][0]
    assert "mention_ids" in gold_r1
    assert (sorties / "train_eval_Regles.md").exists()

    # docs_predits : R4 (jamais soumis) sort du gold, R3 (vide) y reste en FN.
    sortie = ev.evaluer_split("train", docs_predits=True, preds=(pred,))
    assert list(sortie["systemes"]) == ["LLM"]
    tous = sortie["systemes"]["LLM"]["variantes"]["tous"]
    assert tous["n_gold"] == 3 and tous["metriques"]["triplet_strict"]["fn"] == 2


def test_normaliser_bacteries_ensemble_d_especes() -> None:
    sorties = ev.normaliser_bacteries(
        [
            ["Enterobacter aerogenes et Bacteroides fragilis"],  # chaine unique du LLM
            ["Bacteroides fragilis", "E. aerogenes", "BGN"],  # liste, autre ordre, groupe sans espece
            ["E. coli", "Escherichia coli"],  # variantes d'ecriture
            ["BGN"],
            [],
        ],
        nb.NormaliseurBacterie(use_llm=False),
    )
    assert [espece for _, espece, _ in sorties] == [
        "bacteroides fragilis + enterobacter aerogenes",
        "bacteroides fragilis + enterobacter aerogenes",
        "escherichia coli",
        NC,
        None,
    ]
    assert sorties[0][0] == "Enterobacter aerogenes + Bacteroides fragilis"
    assert [d["espece"] for d in sorties[1][2]] == ["bacteroides fragilis", "enterobacter aerogenes", NC]
    assert ev.egal(sorties[0][1], sorties[1][1]) and not ev.egal(sorties[0][1], "enterobacter aerogenes")


def test_charger_gold_et_pred_polymicrobiens(tmp_path: Path) -> None:
    episode = {
        "report": "D",
        "episode_id": 1,
        "bacteriemie_text": "Septicémie",
        "bacterie_text": "Enterobacter aerogenes",
        "bacterie_id": 7,
        "bacteries": [
            {"id": 7, "text": "Enterobacter aerogenes", "espece": "enterobacter aerogenes"},
            {"id": 8, "text": "Bacteroides fragilis", "espece": "bacteroides fragilis"},
        ],
        "site_text": None,
    }
    predictions = [
        {
            "report": "D",
            "index": 0,
            "bacteriemie": "Septicémie",
            "bacterie_text": "Bacteroides fragilis",
            "bacteries_text": ["Bacteroides fragilis", "Enterobacter aerogenes"],
            "site_text": None,
        },
        {"report": "D", "index": 1, "bacteriemie": "HC", "bacterie_text": "Enterobacter aerogenes", "site_text": None},
    ]
    gold, pred = tmp_path / "g.jsonl", tmp_path / "p.jsonl"
    gold.write_text(json.dumps(episode) + "\n", encoding="utf-8")
    pred.write_text("".join(json.dumps(ligne) + "\n" for ligne in predictions), encoding="utf-8")
    norm = nb.NormaliseurBacterie(use_llm=False)
    golds = ev.charger_gold(gold, norm)
    preds = ev.charger_pred(pred, norm, ns.CategoriseurSite(use_llm=False, cache=tmp_path / "s.tsv"))
    assert golds[0].to_dict()["polymicrobien"] and golds[0].extra["bacterie_ids"] == [7, 8]
    assert not preds[1].to_dict()["polymicrobien"]
    assert [(p.pred.ident, p.bacterie_ok) for p in ev.apparier(golds, preds)] == [("pred0", True)]


def test_evaluer_split_fichiers_absents():
    with pytest.raises(FileNotFoundError, match="Fichier absent"):
        ev.evaluer_split("train")
    config.GOLD.mkdir(parents=True)
    (config.GOLD / "train_episodes.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="Aucun fichier de predictions"):
        ev.evaluer_split("train")
