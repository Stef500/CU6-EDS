"""Tests de cu6.extraction.regles sans charger le moteur ezannot : DataFrames construits a la main."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd

from cu6.extraction import regles
from cu6.vendor.ezannot import schema

MOTEUR = SimpleNamespace(
    ids={
        "Bacteriemie": {"type": schema.ENTITY},
        "Bacterie": {"type": schema.ENTITY},
        "Klebsiella": {"type": schema.ATTRIBUTE, "value": ("Bactérie", "Klebsiella")},
    }
)

COLONNES_ENT = [
    "visit_id",
    "ehr_phenotyping_id",
    "ehr_phenotyping_normalized_value_as_string",
    "ehr_phenotyping_offset_start",
    "ehr_phenotyping_offset_end",
    "ehr_phenotyping_value_as_string",
]
COLONNES_REL = ["visit_id", "ehr_phenotyping_source_id", "ehr_phenotyping_target_id"]


def test_type_entite() -> None:
    assert regles.type_entite(MOTEUR, "Bacteriemie") == "Bacteriemie"
    assert regles.type_entite(MOTEUR, "Klebsiella") == "Bacterie"
    assert regles.type_entite(MOTEUR, "inconnu") is None


def test_entites_relations() -> None:
    df_ent = pd.DataFrame(
        [
            ["DOC", 1, "Bacteriemie", 0, 11, "bactériémie"],
            ["DOC", 2, "Klebsiella", 14, 24, "Klebsiella"],
            ["DOC", 2, "Bacterie", 14, 24, "Klebsiella"],
            ["DOC", 3, "inconnu", 30, 35, "autre"],
            ["AUTRE", 4, "Bacteriemie", 0, 6, "sepsis"],
        ],
        columns=COLONNES_ENT,
    )
    df_rel = pd.DataFrame([["DOC", 1, 2], ["AUTRE", 4, 5]], columns=COLONNES_REL)

    entites, relations = regles.entites_relations(MOTEUR, df_ent, df_rel, "DOC")

    assert [(e.id, e.type, e.begin, e.end, e.text) for e in entites] == [
        ("1", "Bacteriemie", 0, 11, "bactériémie"),
        ("2", "Bacterie", 14, 24, "Klebsiella"),
    ]
    assert relations == [("1", "2")]
