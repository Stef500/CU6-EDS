"""Commande ``cu6 pipeline`` : enchainement des etapes, extracteurs et evaluation simules."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from cu6 import cli as cli_module
from cu6 import config
from cu6.cli import cli
from cu6.evaluation import metriques, rapport_html


@pytest.fixture
def appels(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[tuple[Any, ...]]:
    """Journal des etapes lancees par le pipeline."""
    journal: list[tuple[Any, ...]] = []
    monkeypatch.setattr(cli_module, "charger_rapports", lambda *a, **k: [{"id": "CR1", "texte": "texte"}])
    monkeypatch.setattr(cli_module, "extraire", lambda systeme, *a: journal.append(("extraction", systeme)))
    monkeypatch.setattr(
        metriques,
        "evaluer_split",
        lambda split, use_llm, docs_predits: journal.append(("evaluation", split, docs_predits)),
    )
    monkeypatch.setattr(
        rapport_html, "generer_page", lambda split: journal.append(("page", split)) or tmp_path / "eval.html"
    )
    return journal


def lancer(*args: str, corpus: str = "parhaf") -> Any:
    return CliRunner().invoke(cli, ["--corpus", corpus, "pipeline", *args])


def test_defaut_trois_systemes_puis_evaluation_puis_page(appels: list[tuple[Any, ...]]) -> None:
    assert lancer("--split", "dev").exit_code == 0
    assert appels == [
        ("extraction", "regles"),
        ("extraction", "ner"),
        ("extraction", "llm"),
        ("evaluation", "dev", False),
        ("page", "dev"),
    ]


def test_sous_ensemble_de_systemes_dans_l_ordre_fixe(appels: list[tuple[Any, ...]]) -> None:
    assert lancer("--systemes", "ner,regles").exit_code == 0
    assert [a[1] for a in appels if a[0] == "extraction"] == ["regles", "ner"]


def test_systeme_inconnu_refuse(appels: list[tuple[Any, ...]]) -> None:
    resultat = lancer("--systemes", "regles,bert")
    assert resultat.exit_code != 0
    assert "bert" in resultat.output
    assert appels == []


def test_sans_extraction_et_sans_viz(appels: list[tuple[Any, ...]]) -> None:
    assert lancer("--sans-extraction", "--sans-viz").exit_code == 0
    assert appels == [("evaluation", "train", False)]


def test_echantillon_restreint_le_gold_aux_cr_predits(appels: list[tuple[Any, ...]]) -> None:
    assert lancer("--max-docs", "5", "--sans-viz", "--systemes", "regles").exit_code == 0
    assert ("evaluation", "train", True) in appels


def test_corpus_par_defaut_bacthub_et_son_split(appels: list[tuple[Any, ...]]) -> None:
    assert CliRunner().invoke(cli, ["pipeline", "--sans-extraction", "--sans-viz"]).exit_code == 0
    assert config.CORPUS_ACTIF.nom == "bacthub"
    assert appels == [("evaluation", "test", False)]


def test_corpus_fixe_les_chemins(appels: list[tuple[Any, ...]]) -> None:
    assert lancer("--sans-extraction", "--sans-viz", corpus="bacthub").exit_code == 0
    assert config.SORTIES.name == "bacthub" and config.GOLD.name == "bacthub"
    assert config.CACHE_FUSION.parts[-3:] == ("local", "bacthub", "fusion_episodes")
    assert config.MODELE_NER_HF == "Stef500/ner-bacthub-cu6@v1"


def test_gold_si_absent_ne_refait_pas_un_gold_present(monkeypatch: pytest.MonkeyPatch) -> None:
    from cu6.gold import generer

    appels: list[str] = []
    monkeypatch.setattr(generer, "generer_gold", lambda split, *a: appels.append(split) or "resume")
    runner = CliRunner()

    assert runner.invoke(cli, ["gold", "--si-absent"]).exit_code == 0
    (config.GOLD / "test_episodes.jsonl").parent.mkdir(parents=True)
    (config.GOLD / "test_episodes.jsonl").write_text("", encoding="utf-8")
    assert runner.invoke(cli, ["gold", "--si-absent"]).exit_code == 0
    assert appels == ["test"]


def test_split_absent_du_corpus_refuse(appels: list[tuple[Any, ...]]) -> None:
    resultat = lancer("--split", "dev", corpus="bacthub")
    assert resultat.exit_code != 0
    assert "train, test" in resultat.output
    assert appels == []
