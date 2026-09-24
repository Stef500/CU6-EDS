"""Tests de cu6.llm_client (aucun appel reseau : litellm.completion et les routes vLLM sont remplaces)."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import litellm
import pytest
from litellm.exceptions import BadRequestError, ContextWindowExceededError
from pydantic import BaseModel

from cu6 import llm_client as lc

VALIDE = '{"espece": "x", "score": 2}'
Installer = Callable[..., list[dict[str, Any]]]


class Reponse(BaseModel):
    espece: str
    score: int


def reponse(contenu: str, fin: str = "stop") -> SimpleNamespace:
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=contenu), finish_reason=fin)])


@pytest.fixture
def completion(monkeypatch: pytest.MonkeyPatch) -> Installer:
    """Remplace ``litellm.completion`` par une suite de reponses ou d'exceptions ; rend le journal des appels."""

    def installer(*suite: SimpleNamespace | Exception) -> list[dict[str, Any]]:
        appels: list[dict[str, Any]] = []
        restantes = list(suite)

        def fausse_completion(**kwargs: Any) -> SimpleNamespace:
            appels.append(kwargs)
            suivante = restantes.pop(0)
            if isinstance(suivante, Exception):
                raise suivante
            return suivante

        monkeypatch.setattr(litellm, "completion", fausse_completion)
        return appels

    return installer


def serveur(monkeypatch: pytest.MonkeyPatch, fenetre: int, tokens: int) -> None:
    routes = {"models": {"data": [{"max_model_len": fenetre}]}, "tokenize": {"count": tokens}}
    monkeypatch.setattr(lc, "_json", lambda url, corps=None: routes[url.rsplit("/", 1)[-1]])


def test_kwargs_sortie_guidee_sur_le_serveur_local(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lc, "MODEL_NAME", "Qwen/Qwen3-8B")
    kw = lc.kwargs_completion("p", Reponse, 1000)
    assert kw["model"] == "openai/Qwen/Qwen3-8B"
    assert kw["api_base"] == lc.VLLM_URL and kw["api_key"] == "EMPTY"
    assert kw["messages"] == [{"role": "user", "content": "p"}]
    assert kw["response_format"]["json_schema"]["name"] == "Reponse"
    assert kw["temperature"] == 0 and kw["max_tokens"] == 1000
    assert kw["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


def test_kwargs_sans_guidage_ecrit_le_schema_dans_le_prompt() -> None:
    kw = lc.kwargs_completion("p", Reponse, 1000, guide=False)
    assert "response_format" not in kw
    assert "schema JSON" in kw["messages"][0]["content"] and "espece" in kw["messages"][0]["content"]


def test_max_tokens_plafonne(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lc, "PLAFOND_SORTIE", 1500)
    assert lc.kwargs_completion("p", Reponse, 4000)["max_tokens"] == 1500


def test_budget_borne_par_la_fenetre(monkeypatch: pytest.MonkeyPatch) -> None:
    serveur(monkeypatch, fenetre=8192, tokens=7000)
    assert lc.budget_sortie("p", plafond=4000) == 8192 - 7000 - lc.MARGE_TOKENS
    assert lc.budget_sortie("p", plafond=500) == 500


def test_budget_insuffisant(monkeypatch: pytest.MonkeyPatch) -> None:
    serveur(monkeypatch, fenetre=8192, tokens=8100)
    with pytest.raises(lc.ContexteDepasse, match="8100 tokens"):
        lc.budget_sortie("p")


def test_budget_sans_serveur_rend_le_plafond() -> None:
    assert lc.budget_sortie("p", plafond=1234) == 1234


@pytest.mark.parametrize(
    "brut",
    [
        VALIDE,
        f"```json\n{VALIDE}\n```",
        f"<think>je reflechis {{}}</think>{VALIDE}",
        f"fin de reflexion</think>{VALIDE}",
    ],
)
def test_extraire_json(brut: str) -> None:
    assert lc.extraire_json(brut) == VALIDE


def test_appeler_reponse_valide(completion: Installer, appeler_reel: Callable[..., str]) -> None:
    appels = completion(reponse(f"  {VALIDE} "))
    assert appeler_reel("p", Reponse) == VALIDE
    assert len(appels) == 1


def test_appeler_relance_une_fois_avec_les_erreurs(completion: Installer, appeler_reel: Callable[..., str]) -> None:
    appels = completion(reponse('{"espece": "x"}'), reponse(VALIDE))
    assert appeler_reel("p", Reponse) == VALIDE
    assert "reponse precedente etait invalide" in appels[1]["messages"][0]["content"]


def test_appeler_echoue_apres_la_relance(completion: Installer, appeler_reel: Callable[..., str]) -> None:
    appels = completion(reponse("{}"), reponse("{}"))
    with pytest.raises(ValueError, match="apres relance"):
        appeler_reel("p", Reponse)
    assert len(appels) == 2


def test_reponse_tronquee_sans_relance(completion: Installer, appeler_reel: Callable[..., str]) -> None:
    appels = completion(reponse('{"espece": "x", "sco', fin="length"))
    with pytest.raises(ValueError, match="tronquee"):
        appeler_reel("p", Reponse)
    assert len(appels) == 1


def test_guidage_refuse_memorise(completion: Installer, appeler_reel: Callable[..., str]) -> None:
    refus = BadRequestError("guided decoding non supporte", model="m", llm_provider="openai")
    appels = completion(refus, reponse(VALIDE), reponse(VALIDE))
    assert appeler_reel("p", Reponse) == VALIDE
    assert appeler_reel("p", Reponse) == VALIDE
    assert ["response_format" in a for a in appels] == [True, False, False]


def test_contexte_depasse(completion: Installer, appeler_reel: Callable[..., str]) -> None:
    appels = completion(ContextWindowExceededError("trop long", model="m", llm_provider="openai"))
    with pytest.raises(lc.ContexteDepasse):
        appeler_reel("p", Reponse)
    assert len(appels) == 1


@pytest.mark.parametrize("url", ["https://api.openai.com/v1", "http://10.0.0.5:8000/v1"])
def test_serveur_distant_refuse(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    monkeypatch.setattr(lc, "VLLM_URL", url)
    with pytest.raises(RuntimeError, match="refuse"):
        lc.kwargs_completion("p", Reponse, 100)


def test_hote_autorise_par_l_environnement(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lc, "VLLM_URL", "http://noeud-gpu-3:8000/v1")
    monkeypatch.setenv("VLLM_HOTES_AUTORISES", "noeud-gpu-3")
    assert lc.parametres_serveur()["api_base"] == "http://noeud-gpu-3:8000/v1"
