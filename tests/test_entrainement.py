"""Tests de cu6.entrainement : export brat et commande d'entrainement, sans lancer edsnlp.train."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from click.testing import CliRunner

from cu6 import config, entrainement
from cu6.cli import cli
from cu6.corpus import COLONNES_RELATIONS, COLONNES_SPANS

TEXTE = "Bactériémie à E. coli sur pyélonéphrite.\nPas de sepsis.\nMotif : fièvre."


def span(i: int, mention: str, label: str, negation: str = "Present") -> tuple[Any, ...]:
    debut = TEXTE.index(mention)
    return ("CR", i, "CONCEPT", debut, debut + len(mention), mention, label, negation)


@pytest.fixture(autouse=True)
def tables(monkeypatch: pytest.MonkeyPatch) -> None:
    docs = pd.DataFrame({"report": ["CR"], "full_text": [TEXTE]})
    spans = pd.DataFrame(
        columns=list(COLONNES_SPANS),
        data=[
            span(1, "Bactériémie", "Bacteriemie"),
            span(2, "E. coli", "Bacterie"),
            span(3, "pyélonéphrite", "Infection"),
            span(4, "sepsis", "Bacteriemie", "Absent"),
            span(5, "Motif", "SECTION_motif"),
            ("CR", 6, "CONCEPT", 0, 4, "texte qui ne correspond pas", "Bacterie", "Present"),
        ],
    )
    relations = pd.DataFrame(columns=list(COLONNES_RELATIONS))
    monkeypatch.setattr(entrainement, "charger_tables", lambda split: (docs, spans, relations))


def labels_exportes(dossier: Path) -> list[str]:
    return [ligne.split("\t")[1].split()[0] for ligne in (dossier / "CR.ann").read_text("utf-8").splitlines()]


def test_export_brat_labels_de_la_tache(tmp_path: Path) -> None:
    assert entrainement.exporter_brat("train", tmp_path, {}) == 4
    assert (tmp_path / "CR.txt").read_text("utf-8") == TEXTE
    assert labels_exportes(tmp_path) == ["Bacteriemie", "Bacterie", "Infection", "Bacteriemie_niee"]
    premiere = (tmp_path / "CR.ann").read_text("utf-8").splitlines()[0]
    assert premiere == "T1\tBacteriemie 0 11\tBactériémie"


def test_export_brat_fusion_de_labels(tmp_path: Path) -> None:
    entrainement.exporter_brat("train", tmp_path, {"Infection": "Site"})
    assert labels_exportes(tmp_path) == ["Bacteriemie", "Bacterie", "Site", "Bacteriemie_niee"]


def test_commande_entrainer(monkeypatch: pytest.MonkeyPatch) -> None:
    commandes: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", lambda commande, check: commandes.append(commande))

    resultat = CliRunner().invoke(cli, ["--corpus", "parhaf", "entrainer", "--fusionner", "Infection=Site"])

    assert resultat.exit_code == 0
    donnees = config.DATA / "entrainement" / "parhaf"
    assert labels_exportes(donnees / "train") == labels_exportes(donnees / "dev")
    assert "Site" in labels_exportes(donnees / "train")
    (commande,) = commandes
    assert commande[1:3] == ["-m", "edsnlp.train"]
    assert f"--vars.dev={donnees / 'dev'}" in commande
    assert f"--vars.sortie={config.RACINE / 'artifacts' / 'parhaf'}" in commande
    assert "--train.max_steps=1000" in commande and "--seed=42" in commande


def test_fusion_mal_formee_refusee() -> None:
    resultat = CliRunner().invoke(cli, ["entrainer", "--fusionner", "Infection"])
    assert resultat.exit_code != 0 and "LABEL=CIBLE" in resultat.output
