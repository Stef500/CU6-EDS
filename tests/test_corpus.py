"""Selection des CR du corpus : filtres et restriction au gold, sur un split parquet minimal."""

from __future__ import annotations

from pathlib import Path

import datasets
import pandas as pd
import pytest

from cu6 import config, corpus

REPORTS = ["CR-00561", "CR-00563", "CR-00567"]


@pytest.fixture(autouse=True)
def split_dev(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(config, "PARHAF_DIR", tmp_path / "parhaf")
    dossier = tmp_path / "parhaf" / "dev"
    dossier.mkdir(parents=True)
    pd.DataFrame({"report": REPORTS, "full_text": [f"texte {r}" for r in REPORTS]}).to_parquet(
        dossier / "document_metadata.parquet"
    )
    pd.DataFrame(columns=list(corpus.COLONNES_SPANS)).to_parquet(dossier / "spans.parquet")
    pd.DataFrame(columns=list(corpus.COLONNES_RELATIONS)).to_parquet(dossier / "relations.parquet")


def ids(rapports: list[dict[str, str]]) -> list[str]:
    return [r["id"] for r in rapports]


def test_tous_les_cr_avec_leur_texte() -> None:
    rapports = corpus.charger_rapports("dev", seulement_gold=False)
    assert ids(rapports) == REPORTS
    assert rapports[0]["texte"] == "texte CR-00561"


def test_max_docs_et_doc_ids() -> None:
    assert ids(corpus.charger_rapports("dev", seulement_gold=False, max_docs=2)) == REPORTS[:2]
    assert ids(corpus.charger_rapports("dev", seulement_gold=False, doc_ids=["00567", "00561"])) == [
        "CR-00561",
        "CR-00567",
    ]


def test_restriction_au_gold() -> None:
    corpus.ecrire_jsonl(config.GOLD / "dev_episodes.jsonl", [{"report": "CR-00563", "episode_id": 1}])
    assert ids(corpus.charger_rapports("dev")) == ["CR-00563"]


def test_gold_absent_aucune_restriction() -> None:
    assert ids(corpus.charger_rapports("dev")) == REPORTS


class FauxDataset:
    def __init__(self, table: pd.DataFrame) -> None:
        self.table = table

    def to_pandas(self) -> pd.DataFrame:
        return self.table


def tables(report: str) -> dict[str, pd.DataFrame]:
    return {
        "document_metadata": pd.DataFrame({"report": [report], "full_text": ["texte"]}),
        "spans": pd.DataFrame(columns=list(corpus.COLONNES_SPANS)),
        "relations": pd.DataFrame(columns=list(corpus.COLONNES_RELATIONS)),
    }


def test_split_absent_en_local_pris_sur_le_hub(monkeypatch: pytest.MonkeyPatch) -> None:
    hub = tables("CR-HUB")
    monkeypatch.setattr(datasets, "load_dataset", lambda depot, table, split: FauxDataset(hub[table]))

    docs, _, _ = corpus.charger_tables("test")

    assert list(docs["report"]) == ["CR-HUB"]
    assert (config.PARHAF_DIR / "test" / "spans.parquet").exists()


def test_split_non_publie_reconstruit_depuis_les_cas(monkeypatch: pytest.MonkeyPatch) -> None:
    def split_inconnu(depot: str, table: str, split: str) -> FauxDataset:
        raise ValueError(f'Unknown split "{split}"')

    monkeypatch.setattr(datasets, "load_dataset", split_inconnu)
    monkeypatch.setattr(corpus, "tables_depuis_cas", lambda dossier: tables("CR-CAS"))

    docs, _, _ = corpus.charger_tables("test")

    assert list(docs["report"]) == ["CR-CAS"]


ANN = (
    "T1\tBacteriemie 0 11\tbacteriemie\n"
    "T2\tSite_primaire 15 20;28 36\tfoyer urinaire\n"
    "A1\tIndirect T2\n"
    "A2\tSite_type T2 urinaire\n"
    "T3\tSECTION_motif 40 45\tMotif\n"
    "R1\tlien Arg1:T1 Arg2:T2\n"
    "#1\tAnnotatorNotes T1\tnote libre\n"
)


@pytest.fixture
def split_brat() -> Path:
    config.choisir_corpus("bacthub")
    dossier = config.BACTHUB_DIR / "test"
    dossier.mkdir(parents=True)
    (dossier / "CR-A.txt").write_text("bacteriemie a foyer tres urinaire puis Motif", encoding="utf-8")
    (dossier / "CR-A.ann").write_text(ANN, encoding="utf-8")
    (dossier / "CR-B.txt").write_text("sans annotation", encoding="utf-8")
    return dossier


def test_lire_ann_enveloppe_attributs_et_lignes_ignorees(split_brat: Path) -> None:
    entites = corpus.lire_ann(split_brat / "CR-A.ann")
    assert [e["id"] for e in entites] == ["T1", "T2", "T3"]
    assert (entites[1]["begin"], entites[1]["end"]) == (15, 36)
    assert entites[1]["attributs"] == {"Indirect": "Indirect", "Site_type": "urinaire"}


def test_tables_brat_au_schema_parhaf(split_brat: Path) -> None:
    docs, spans, relations = corpus.charger_tables("test")
    assert list(docs["report"]) == ["CR-A", "CR-B"]
    assert list(spans.columns) == [*corpus.COLONNES_SPANS, "attribute_SITE"]
    assert list(spans["span_id"]) == [1, 2]
    assert list(spans["attribute_LABEL"]) == ["Bacteriemie", "Site_primaire"]
    assert list(spans["attribute_NEGATION"]) == ["Present", "Present"]
    assert (spans["attribute_SITE"] == "Indirect").tolist() == [False, True]
    assert relations.empty and list(relations.columns) == list(corpus.COLONNES_RELATIONS)


def test_rapports_et_textes_brat(split_brat: Path) -> None:
    assert ids(corpus.charger_rapports("test", seulement_gold=False)) == ["CR-A", "CR-B"]
    textes = corpus.charger_textes("test")
    assert textes["CR-B"] == {"full_text": "sans annotation", "spans": []}
    assert [(s["id"], s["label"]) for s in textes["CR-A"]["spans"]] == [(1, "Bacteriemie"), (2, "Site_primaire")]


def test_dossier_brat_absent(split_brat: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Dossier brat absent"):
        corpus.charger_tables("train")
