"""Corpus, chemins du projet, lecture du ``.env`` et journalisation.

``data/`` contient les entrees (corpus, exports Inception) et le gold qui en derive ; les resultats
des runs (predictions, evaluations, page HTML) vont dans ``output/{corpus}/``.

Un processus travaille sur un seul corpus : ``choisir_corpus`` fixe les chemins qui en dependent.
Les modules lisent ``config.X`` au moment de l'appel : la CLI peut ainsi changer de corpus, et les
tests rediriger un chemin, sans recharger de module.

Caches LLM : ceux de ``caches/`` sont la reference versionnee (PARHAF, gpt-5), lue mais jamais
modifiee ; tout ce qui est ecrit va dans ``caches/local/{corpus}/``, ignore par git.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger
from tqdm import tqdm

load_dotenv()

RACINE = Path(__file__).resolve().parents[2]
DATA = RACINE / "data"

PARHAF_DIR = DATA / "parhaf"
CAS_DIR = DATA / "inception-CU6"

BACTHUB_DIR = DATA / os.environ.get("BACTHUB_DIR", "dataset")

OUTPUT = RACINE / "output"
JOURNAL = OUTPUT / "logs" / "cu6.log"

RESSOURCES = Path(__file__).resolve().parent / "ressources"
SCHEMA_XLSX = RESSOURCES / "schema.xlsx"
TERMINOLOGIES_XLSX = (RESSOURCES / "terminologie.xlsx", RESSOURCES / "terminologie_negation.xlsx")
REGLES_XLSX = RESSOURCES / "regles.xlsx"
SECTIONS_PICKLE = RESSOURCES / "sections.pickle"
TERMINOLOGIE_MD = RESSOURCES / "terminologie.md"
TSV_SITES = RESSOURCES / "categories_sites.tsv"
TSV_INFECTIONS = RESSOURCES / "categories_infections.tsv"
ENTRAINEMENT_YML = RESSOURCES / "entrainement.yml"

CACHES = RACINE / "caches"
CACHE_REF_BACTERIES = CACHES / "bacteries_llm.tsv"
CACHE_REF_SITES_GOLD = CACHES / "sites_gold_llm"
CACHE_REF_SITES_PRED = CACHES / "sites_predictions_llm.tsv"
CACHE_REF_FUSION = CACHES / "fusion_episodes"


@dataclass(frozen=True)
class Corpus:
    """Ce qui distingue un corpus : format des annotations, splits, modele NER."""

    nom: str
    format: str  # "tables" (PARHAF : parquet du Hub ou CAS Inception) | "brat"
    splits: tuple[str, ...]
    split_defaut: str
    split_validation: str  # suivi de l'entrainement NER ; BactHub n'a pas de dev
    modele_ner_hf: str


CORPUS: dict[str, Corpus] = {
    "bacthub": Corpus("bacthub", "brat", ("train", "test"), "test", "test", "Stef500/ner-bacthub-cu6@v1"),
    "parhaf": Corpus("parhaf", "tables", ("train", "dev", "test"), "train", "dev", "Stef500/ner-parhaf-cu6@v1"),
}
SPLITS = tuple(dict.fromkeys(s for c in CORPUS.values() for s in c.splits))

CORPUS_ACTIF: Corpus
GOLD: Path
CAS_GOLD: Path
DATASET_DIR: Path
SORTIES: Path
CACHE_BACTERIES: Path
CACHE_SITES_GOLD: Path
CACHE_SITES_PRED: Path
CACHE_FUSION: Path
CACHE_EXTRACTION_LLM: Path
MODELE_NER_DEFAUT: str
MODELE_NER_HF: str


def choisir_corpus(nom: str) -> None:
    """Fixe le corpus du processus et les chemins qui en dependent."""
    global CORPUS_ACTIF, GOLD, CAS_GOLD, DATASET_DIR, SORTIES
    global CACHE_BACTERIES, CACHE_SITES_GOLD, CACHE_SITES_PRED, CACHE_FUSION, CACHE_EXTRACTION_LLM
    global MODELE_NER_DEFAUT, MODELE_NER_HF
    if nom not in CORPUS:
        raise ValueError(f"Corpus inconnu : {nom!r} (attendu : {', '.join(CORPUS)})")
    CORPUS_ACTIF = CORPUS[nom]
    GOLD = DATA / "gold" / nom
    CAS_GOLD = GOLD / "cas"
    DATASET_DIR = GOLD / "dataset"
    SORTIES = OUTPUT / nom
    locaux = CACHES / "local" / nom
    CACHE_BACTERIES = locaux / "bacteries_llm.tsv"
    CACHE_SITES_GOLD = locaux / "sites_gold_llm"
    CACHE_SITES_PRED = locaux / "sites_predictions_llm.tsv"
    CACHE_FUSION = locaux / "fusion_episodes"
    CACHE_EXTRACTION_LLM = locaux / "extraction_llm"
    MODELE_NER_DEFAUT = f"artifacts/{nom}/model-last"
    MODELE_NER_HF = CORPUS_ACTIF.modele_ner_hf


choisir_corpus(os.environ.get("CORPUS", "bacthub"))

FORMAT_CONSOLE = "<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}"
FORMAT_FICHIER = "{time:YYYY-MM-DD HH:mm:ss} | {level:<8} | {message}"


def configurer_logs(niveau: str = "INFO") -> None:
    """Console au niveau demande, et fichier ``JOURNAL`` au niveau DEBUG avec rotation.

    La console passe par ``tqdm.write`` pour ne pas casser les barres de progression.
    """
    logger.remove()
    logger.add(
        lambda m: tqdm.write(m, end="", file=sys.stderr), level=niveau.upper(), format=FORMAT_CONSOLE, colorize=True
    )
    JOURNAL.parent.mkdir(parents=True, exist_ok=True)
    logger.add(JOURNAL, level="DEBUG", rotation="5 MB", retention=5, encoding="utf-8", format=FORMAT_FICHIER)
