"""Point d'appel unique au LLM : un serveur vLLM local, compatible OpenAI, joint par litellm.

Aucun appel ne sort de la machine : une URL qui ne designe pas la boucle locale est refusee.

Configuration par l'environnement (.env) :

    VLLM_URL              http://127.0.0.1:8000/v1
    MODEL_NAME            modele servi par vLLM (defaut Qwen/Qwen3-8B)
    VLLM_MAX_TOKENS       plafond de sortie d'un appel (defaut 4000)
    LLM_REFLEXION         1 = laisser un modele a raisonnement reflechir avant de repondre (defaut 0)
    VLLM_HOTES_AUTORISES  hotes acceptes en plus de la boucle locale (vLLM sur un autre noeud), virgules

Un modele de 7-8B suit moins bien une consigne qu'un grand modele. Chaque appel demande donc une
sortie guidee par le schema JSON, mesure son budget de sortie sur la fenetre du serveur, valide la
reponse par ``schema`` et, si elle est invalide, relance une fois avec les erreurs.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from functools import lru_cache
from typing import Any
from urllib.parse import urlparse

from loguru import logger
from pydantic import BaseModel, ValidationError

from cu6 import config  # noqa: F401  (charge le .env avant la lecture de l'environnement)

VLLM_URL: str = os.environ.get("VLLM_URL", "http://127.0.0.1:8000/v1").rstrip("/")
# Fige a l'import : sert de cle d'invalidation aux caches par document.
MODEL_NAME: str = os.environ.get("MODEL_NAME", "Qwen/Qwen3-8B")
PLAFOND_SORTIE: int = int(os.environ.get("VLLM_MAX_TOKENS", "4000"))
REFLEXION: bool = os.environ.get("LLM_REFLEXION", "0") == "1"

HOTES_LOCAUX = ("127.0.0.1", "localhost", "::1")
CLE_FACTICE = "EMPTY"  # vLLM n'authentifie pas, litellm exige une cle
MARGE_TOKENS = 32
SORTIE_MINIMALE = 200

_guidage_refuse = False


class ContexteDepasse(RuntimeError):
    """Le prompt ne laisse pas assez de place a la reponse dans la fenetre du modele."""


def verifier_serveur_local() -> None:
    """Refuse une URL qui ferait sortir des comptes rendus de la machine."""
    hote = urlparse(VLLM_URL).hostname or ""
    autorises = HOTES_LOCAUX + tuple(h.strip() for h in os.environ.get("VLLM_HOTES_AUTORISES", "").split(",") if h)
    if hote not in autorises:
        raise RuntimeError(f"VLLM_URL={VLLM_URL} : hote {hote!r} refuse, seul un serveur local est permis")


def parametres_serveur() -> dict[str, Any]:
    """Adresse, cle et reglage de reflexion du serveur, pour litellm et pour promptify."""
    verifier_serveur_local()
    return {
        "api_base": VLLM_URL,
        "api_key": CLE_FACTICE,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": REFLEXION}},
    }


def modele_litellm() -> str:
    """litellm route ``openai/<modele>`` vers un serveur compatible OpenAI."""
    return f"openai/{MODEL_NAME}"


def _json(url: str, corps: dict[str, Any] | None = None) -> dict[str, Any]:
    requete = urllib.request.Request(
        url,
        data=json.dumps(corps).encode("utf-8") if corps is not None else None,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(requete, timeout=60) as reponse:
        return json.loads(reponse.read().decode("utf-8"))


@lru_cache(maxsize=1)
def fenetre_contexte() -> int:
    """Fenetre annoncee par vLLM (``/v1/models``) ; 0 si le serveur ne la donne pas."""
    try:
        return int(_json(f"{VLLM_URL}/models")["data"][0].get("max_model_len") or 0)
    except Exception as exc:
        logger.warning("Fenetre de contexte inconnue ({}) : plafond de sortie fixe", exc)
        return 0


def budget_sortie(prompt: str, plafond: int = PLAFOND_SORTIE, marge: int = MARGE_TOKENS) -> int:
    """``max_tokens`` de l'appel : le plafond, borne par la place que le prompt laisse dans la fenetre.

    vLLM refuse ``prompt + max_tokens > max_model_len``. Sans fenetre ni decompte (route
    ``/tokenize``), le plafond est rendu tel quel.
    """
    fenetre = fenetre_contexte()
    if not fenetre:
        return plafond
    try:
        corps = {"model": MODEL_NAME, "messages": [{"role": "user", "content": prompt}]}
        tokens = int(_json(f"{VLLM_URL.removesuffix('/v1')}/tokenize", corps)["count"])
    except Exception as exc:
        logger.debug("Decompte des tokens indisponible ({}) : plafond de sortie fixe", exc)
        return plafond
    reste = fenetre - tokens - marge
    if reste < SORTIE_MINIMALE:
        raise ContexteDepasse(f"prompt de {tokens} tokens pour une fenetre de {fenetre}")
    return min(plafond, reste)


def extraire_json(brut: str) -> str:
    """Objet JSON de la reponse, sans le raisonnement ``<think>`` ni le texte autour."""
    brut = re.sub(r"<think>.*?</think>", "", brut, flags=re.S).split("</think>")[-1]
    debut, fin = brut.find("{"), brut.rfind("}")
    return brut[debut : fin + 1] if 0 <= debut < fin else brut.strip()


def _prompt_avec_schema(prompt: str, schema: type[BaseModel]) -> str:
    return (
        f"{prompt}\n\nReponds uniquement par un objet JSON valide, sans texte autour, conforme a ce schema JSON :\n"
        f"{json.dumps(schema.model_json_schema(), ensure_ascii=False)}"
    )


def kwargs_completion(prompt: str, schema: type[BaseModel], max_tokens: int, guide: bool = True) -> dict[str, Any]:
    contenu = prompt if guide else _prompt_avec_schema(prompt, schema)
    kwargs: dict[str, Any] = {
        "model": modele_litellm(),
        **parametres_serveur(),
        "messages": [{"role": "user", "content": contenu}],
        "max_tokens": budget_sortie(contenu, min(max_tokens, PLAFOND_SORTIE)),
        "temperature": 0,
        "num_retries": 2,
        "timeout": 900,
    }
    if guide:
        kwargs["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()},
        }
    return kwargs


def _completer(prompt: str, schema: type[BaseModel], max_tokens: int) -> tuple[str, bool]:
    """(objet JSON de la reponse, reponse tronquee). Sortie guidee, sinon schema ecrit dans le prompt."""
    global _guidage_refuse
    from litellm import completion
    from litellm.exceptions import BadRequestError, ContextWindowExceededError

    try:
        try:
            reponse = completion(**kwargs_completion(prompt, schema, max_tokens, guide=not _guidage_refuse))
        except BadRequestError as exc:
            if _guidage_refuse or isinstance(exc, ContextWindowExceededError):
                raise
            logger.warning("Sortie guidee refusee par le serveur ({}) : schema JSON dans le prompt", exc)
            _guidage_refuse = True
            reponse = completion(**kwargs_completion(prompt, schema, max_tokens, guide=False))
    except ContextWindowExceededError as exc:
        raise ContexteDepasse(str(exc)) from exc
    choix = reponse.choices[0]
    return extraire_json(choix.message.content or ""), choix.finish_reason == "length"


def appeler(prompt: str, schema: type[BaseModel], max_tokens: int = PLAFOND_SORTIE) -> str:
    """Reponse JSON (texte) du modele, validee par ``schema`` ; une relance si elle est invalide."""
    brut, tronquee = _completer(prompt, schema, max_tokens)
    try:
        schema.model_validate_json(brut)
        return brut
    except ValidationError as exc:
        if tronquee:
            raise ValueError("Reponse tronquee : augmenter VLLM_MAX_TOKENS ou la fenetre du serveur") from exc
        logger.warning("Reponse JSON invalide ({} erreur(s)) : une relance", exc.error_count())
        relance = (
            f"{prompt}\n\nTa reponse precedente etait invalide :\n{brut[:2000]}\n"
            f"Erreurs de validation :\n{exc}\nCorrige et renvoie uniquement l'objet JSON complet."
        )
    brut, _ = _completer(relance, schema, max_tokens)
    try:
        schema.model_validate_json(brut)
    except ValidationError as exc:
        raise ValueError(f"Reponse JSON invalide apres relance : {exc}") from exc
    return brut
