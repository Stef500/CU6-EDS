"""Extraction directe des triplets bacteriemie / bacterie / site primaire par LLM.

promptify v3 (``Task`` + schema Pydantic, backend litellm, serveur de ``cu6.llm_client``) : le modele
sort un triplet par episode de bacteriemie, en texte exact du CR. Aucune equivalence (bacterie, site) n'est
calculee ici : voir ``cu6.evaluation.metriques``.

Cache : ``config.CACHE_EXTRACTION_LLM/{split}/{report}.json``, invalide si ``MODEL_NAME`` change.
"""

from __future__ import annotations

import json
import sys
from typing import TYPE_CHECKING, Any

from loguru import logger
from pydantic import BaseModel, Field, model_validator
from tqdm import tqdm

from cu6 import config, llm_client

if TYPE_CHECKING:
    from promptify import Task

SYSTEME = "llm"
# Tokens du gabarit promptify (consigne de format, schema JSON) ajoutes au CR et a l'instruction.
MARGE_GABARIT = 400


class Triplet(BaseModel):
    bacteriemie: str = Field(
        description="Mention exacte de la bacteriemie / hemoculture positive / "
        "sepsis / septicemie / choc septique qui porte l'episode."
    )
    bacteries: list[str] = Field(
        default_factory=list,
        description="Germes identifies a l'hemoculture (texte exact du CR), un element par germe : "
        "plusieurs si la bacteriemie est polymicrobienne, liste vide si non precise.",
    )
    site_primaire: str | None = Field(
        default=None,
        description="Porte d'entree / foyer primaire de la bacteriemie : site "
        "anatomique, infection-foyer ou dispositif (ex : pyelonephrite, "
        "catheter, point de depart urinaire). null si non precise.",
    )
    evidence: str = Field(description="Citation courte du CR justifiant le triplet (tracabilite).")

    @model_validator(mode="before")
    @classmethod
    def _ancien_format(cls, data: Any) -> Any:
        """Reponses en cache d'avant le polymicrobien : 'bacterie' (une chaine ou null)."""
        if isinstance(data, dict) and "bacteries" not in data and "bacterie" in data:
            data = dict(data)
            ancienne = data.pop("bacterie")
            data["bacteries"] = [ancienne] if ancienne else []
        return data


class ResultatCR(BaseModel):
    triplets: list[Triplet] = Field(
        description="Un triplet par episode de bacteriemie decrit dans le CR. Liste vide si aucune bacteriemie."
    )


INSTRUCTION: str = (
    "Tu es un systeme d'extraction clinique applique a des comptes-rendus "
    "d'infectiologie en francais (schema CU6). "
    "Pour CHAQUE episode de bacteriemie (hemoculture positive, sepsis, "
    "septicemie, choc septique, germe dans le sang), produis UN triplet : "
    "la bacteriemie, la ou les bacteries en cause, et le site primaire (porte d'entree / "
    "foyer initial). "
    "Copie le texte EXACT du CR, ne normalise pas, n'invente rien. "
    "Si la bacterie n'est pas precisee, laisse la liste vide ; si le site n'est pas precise, "
    "mets null (ne devine pas). "
    "Bacteriemie polymicrobienne (plusieurs germes aux memes hemocultures : 'septicemie a "
    "Enterobacter aerogenes et Bacteroides fragilis') => UN seul triplet, un element de "
    "'bacteries' par germe. "
    "Ignore les hemocultures steriles/negatives (pas un episode de bacteriemie). "
    "Plusieurs bacteriemies dans un meme CR => plusieurs triplets. "
    "Exemple : 'Sepsis a Pneumocoque d'origine pulmonaire sur pneumopathie' => "
    "{bacteriemie: 'Sepsis', bacteries: ['Pneumocoque'], "
    "site_primaire: 'origine pulmonaire', evidence: 'Sepsis a Pneumocoque "
    "d'origine pulmonaire'}."
)


def construire_task() -> Task:
    from promptify import Task

    task = Task(
        model=llm_client.modele_litellm(),
        output_schema=ResultatCR,
        instruction=INSTRUCTION,
        max_retries=1,
        timeout=900,
    )
    task.engine.config.extra_params.update(llm_client.parametres_serveur())
    return task


def extraire_document(
    task: Task, report: str, texte: str, split: str, overwrite_cache: bool
) -> tuple[ResultatCR, bool]:
    """(resultat, depuis_cache). Cache JSON par document, invalide si le modele change."""
    chemin = config.CACHE_EXTRACTION_LLM / split / f"{report}.json"
    if chemin.exists() and not overwrite_cache:
        try:
            cache = json.loads(chemin.read_text(encoding="utf-8"))
            if cache.get("model") == llm_client.MODEL_NAME:
                return ResultatCR(**cache["reponse"]), True
            logger.info(
                "Cache {} produit par {!r}, modele courant {!r} -> nouvel appel",
                report,
                cache.get("model"),
                llm_client.MODEL_NAME,
            )
        except Exception as exc:  # un cache corrompu se regenere
            logger.warning("Cache {} illisible ({}) -> nouvel appel", chemin.name, exc)
    task.engine.config.max_tokens = llm_client.budget_sortie(INSTRUCTION + texte, marge=MARGE_GABARIT)
    resultat: ResultatCR = task(texte)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text(
        json.dumps({"model": llm_client.MODEL_NAME, "reponse": resultat.model_dump()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return resultat, False


def lignes_prediction(report: str, resultat: ResultatCR) -> list[dict[str, Any]]:
    """Lignes JSONL d'un CR ; un CR sans triplet donne le marqueur ``vide``."""
    if not resultat.triplets:
        return [{"report": report, "vide": True, "model": llm_client.MODEL_NAME}]
    return [
        {
            "report": report,
            "index": k,
            "bacteriemie": t.bacteriemie,
            "bacterie_text": t.bacteries[0] if t.bacteries else None,
            "bacteries_text": t.bacteries,
            "site_text": t.site_primaire,
            "evidence": t.evidence,
            "model": llm_client.MODEL_NAME,
        }
        for k, t in enumerate(resultat.triplets)
    ]


def extraire(
    rapports: list[dict[str, str]], split: str, overwrite_cache: bool = False
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(lignes de prediction, lignes d'erreur) pour des CR ``[{"id", "texte"}]``."""
    logger.info("Modele : {} | {} CR a traiter", llm_client.MODEL_NAME, len(rapports))
    task = construire_task()
    lignes: list[dict[str, Any]] = []
    erreurs: list[dict[str, Any]] = []
    depuis_cache = 0
    for rapport in tqdm(rapports, desc="Extraction LLM", unit="CR", file=sys.stderr, dynamic_ncols=True):
        report = rapport["id"]
        try:
            resultat, cache = extraire_document(task, report, rapport["texte"], split, overwrite_cache)
        except Exception as exc:  # un CR en echec ne doit pas arreter le lot
            logger.error("Echec extraction {} : {}", report, exc)
            erreurs.append({"report": report, "error": str(exc)})
            continue
        depuis_cache += cache
        lignes.extend(lignes_prediction(report, resultat))
        for t in resultat.triplets:
            logger.debug("{} : [{}] {} -> {} ({})", report, t.bacteriemie, t.bacteries, t.site_primaire, t.evidence)
    logger.info("{} CR extraits, dont {} depuis le cache", len(rapports) - len(erreurs), depuis_cache)
    return lignes, erreurs
