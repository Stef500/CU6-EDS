"""Garde-fous communs : aucun appel LLM reel, aucun fichier ecrit hors de ``tmp_path``, corpus PARHAF."""

from __future__ import annotations

from pathlib import Path

import pytest

from cu6 import config, llm_client

_APPELER = llm_client.appeler


@pytest.fixture
def appeler_reel():
    """La vraie fonction ``llm_client.appeler``, pour les tests qui simulent ``litellm.completion``."""
    return _APPELER


@pytest.fixture(autouse=True)
def isolement(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def appel_interdit(*args: object, **kwargs: object) -> str:
        raise AssertionError("appel LLM interdit dans les tests")

    def reseau_interdit(*args: object, **kwargs: object) -> dict[str, object]:
        raise AssertionError("appel reseau interdit dans les tests")

    monkeypatch.setattr(llm_client, "appeler", appel_interdit)
    monkeypatch.setattr(llm_client, "_json", reseau_interdit)
    monkeypatch.setattr(llm_client, "_guidage_refuse", False)
    llm_client.fenetre_contexte.cache_clear()
    monkeypatch.setattr(config, "DATA", tmp_path / "data")
    monkeypatch.setattr(config, "OUTPUT", tmp_path / "output")
    monkeypatch.setattr(config, "CACHES", tmp_path / "caches")
    monkeypatch.setattr(config, "CACHE_REF_BACTERIES", tmp_path / "reference" / "bacteries_llm.tsv")
    monkeypatch.setattr(config, "CACHE_REF_SITES_GOLD", tmp_path / "reference" / "sites_gold_llm")
    monkeypatch.setattr(config, "CACHE_REF_SITES_PRED", tmp_path / "reference" / "sites_predictions_llm.tsv")
    monkeypatch.setattr(config, "CACHE_REF_FUSION", tmp_path / "reference" / "fusion_episodes")
    monkeypatch.setattr(config, "BACTHUB_DIR", tmp_path / "data" / "dataset")
    monkeypatch.setattr(config, "JOURNAL", tmp_path / "output" / "logs" / "cu6.log")
    config.choisir_corpus("parhaf")
