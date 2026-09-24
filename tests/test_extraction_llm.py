"""Tests de cu6.extraction.llm (aucun appel reseau)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import litellm
import pytest

from cu6 import config, llm_client
from cu6.extraction import llm


def task_interdite(texte: str) -> llm.ResultatCR:
    raise AssertionError("appel LLM interdit dans les tests")


def test_extraire_document_depuis_le_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    dossier = config.CACHE_EXTRACTION_LLM / "dev"
    dossier.mkdir(parents=True)
    triplet = {
        "bacteriemie": "Sepsis",
        "bacterie": "Pneumocoque",  # format des caches d'avant le polymicrobien
        "site_primaire": None,
        "evidence": "Sepsis a Pneumocoque",
    }
    (dossier / "D.json").write_text(
        json.dumps({"model": llm_client.MODEL_NAME, "reponse": {"triplets": [triplet]}}), encoding="utf-8"
    )
    poly = {
        "bacteriemie": "Septicémie",
        "bacteries": ["Enterobacter aerogenes", "Bacteroides fragilis"],
        "site_primaire": None,
        "evidence": "e",
    }
    (dossier / "P.json").write_text(
        json.dumps({"model": llm_client.MODEL_NAME, "reponse": {"triplets": [poly]}}), encoding="utf-8"
    )
    (dossier / "V.json").write_text(
        json.dumps({"model": llm_client.MODEL_NAME, "reponse": {"triplets": []}}), encoding="utf-8"
    )

    resultat, depuis_cache = llm.extraire_document(task_interdite, "D", "texte", "dev", overwrite_cache=False)
    assert depuis_cache
    assert llm.lignes_prediction("D", resultat) == [
        {
            "report": "D",
            "index": 0,
            "bacteriemie": "Sepsis",
            "bacterie_text": "Pneumocoque",
            "bacteries_text": ["Pneumocoque"],
            "site_text": None,
            "evidence": "Sepsis a Pneumocoque",
            "model": llm_client.MODEL_NAME,
        }
    ]

    resultat, _ = llm.extraire_document(task_interdite, "P", "texte", "dev", overwrite_cache=False)
    ligne = llm.lignes_prediction("P", resultat)[0]
    assert ligne["bacteries_text"] == ["Enterobacter aerogenes", "Bacteroides fragilis"]
    assert ligne["bacterie_text"] == "Enterobacter aerogenes"

    vide, _ = llm.extraire_document(task_interdite, "V", "texte", "dev", overwrite_cache=False)
    assert llm.lignes_prediction("V", vide) == [{"report": "V", "vide": True, "model": llm_client.MODEL_NAME}]

    monkeypatch.setattr(llm, "construire_task", lambda: task_interdite)
    lignes, erreurs = llm.extraire([{"id": r, "texte": "texte"} for r in ("D", "P", "V")], "dev", False)
    assert erreurs == [] and [ligne["report"] for ligne in lignes] == ["D", "P", "V"]


def test_promptify_appelle_le_serveur_local(monkeypatch: pytest.MonkeyPatch) -> None:
    appels: list[dict[str, Any]] = []

    def fausse_completion(**kwargs: Any) -> SimpleNamespace:
        appels.append(kwargs)
        message = SimpleNamespace(content='{"triplets": []}')
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None, model="m")

    monkeypatch.setattr(litellm, "completion", fausse_completion)
    monkeypatch.setattr(llm_client, "budget_sortie", lambda prompt, marge: 777)

    resultat, depuis_cache = llm.extraire_document(llm.construire_task(), "D", "texte", "test", overwrite_cache=False)

    assert not depuis_cache and resultat.triplets == []
    assert appels[0]["model"] == llm_client.modele_litellm()
    assert appels[0]["api_base"] == llm_client.VLLM_URL and appels[0]["api_key"] == "EMPTY"
    assert appels[0]["max_tokens"] == 777
    assert (config.CACHE_EXTRACTION_LLM / "test" / "D.json").exists()
