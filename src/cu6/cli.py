"""Commande ``cu6`` : extraction de triplets CU6 (regles, NER, LLM), gold, evaluation, page HTML.

Usage :
    cu6 pipeline --max-docs 10
    cu6 --corpus parhaf pipeline --split dev --max-docs 10
    cu6 regles
    cu6 ner --model-path artifacts/bacthub/model-last
    cu6 llm --doc-ids 00678,00671
    cu6 gold
    cu6 evaluer --docs-predits
    cu6 visualiser
    cu6 entrainer --fusionner Infection=Site

``--corpus`` se place avant le nom de la commande ; sans ``--split``, le split par defaut du corpus.
Les options ont un equivalent par environnement ou ``.env`` : CORPUS, HF_SPLIT, MAX_DOCS, DOC_IDS,
SEULEMENT_GOLD, NER_MODEL_PATH, OVERWRITE_CACHE.

Les modules d'extraction sont importes dans les commandes : ``cu6 --help`` et ``cu6 evaluer``
ne chargent ni torch ni spaCy.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import click
from loguru import logger

from cu6 import config
from cu6.corpus import charger_rapports

SYSTEMES = ("regles", "ner", "llm")


def _liste(valeur: str) -> list[str]:
    return [s.strip() for s in valeur.split(",") if s.strip()]


def _split_du_corpus(ctx: click.Context, param: click.Parameter, valeur: str | None) -> str:
    corpus = config.CORPUS_ACTIF
    split = valeur or corpus.split_defaut
    if split not in corpus.splits:
        raise click.BadParameter(f"le corpus {corpus.nom} a les splits {', '.join(corpus.splits)}")
    return split


option_split = click.option(
    "--split",
    type=click.Choice(config.SPLITS),
    envvar="HF_SPLIT",
    callback=_split_du_corpus,
    help="defaut : test pour bacthub, train pour parhaf",
)


def options_echantillon(commande: Callable[..., Any]) -> Callable[..., Any]:
    """Options de selection des CR, communes aux extracteurs et au pipeline."""
    for option in reversed(
        [
            option_split,
            click.option("--max-docs", type=int, envvar="MAX_DOCS", default=0, help="0 = tous"),
            click.option("--doc-ids", envvar="DOC_IDS", default="", help="sous-chaines d'identifiants, virgules"),
            click.option(
                "--seulement-gold/--tous-les-cr",
                envvar="SEULEMENT_GOLD",
                default=True,
                show_default=True,
                help="restreindre aux CR presents dans {split}_episodes.jsonl",
            ),
        ]
    ):
        commande = option(commande)
    return commande


option_modele = click.option(
    "--model-path",
    envvar="NER_MODEL_PATH",
    default=None,
    help="dossier local ou depot Hugging Face 'owner/nom[@revision]' ; defaut : modele du corpus",
)
option_cache = click.option(
    "--overwrite-cache", envvar="OVERWRITE_CACHE", is_flag=True, help="ignorer le cache LLM par document"
)


def extraire(
    systeme: str, rapports: list[dict[str, str]], split: str, model_path: str | None, overwrite_cache: bool
) -> None:
    """Lance un extracteur sur les CR et ecrit ``{split}_predictions_{systeme}.jsonl``."""
    from cu6.extraction import fusion

    if not rapports:
        logger.warning("Aucun CR a traiter (split={})", split)
        return
    if systeme == "regles":
        from cu6.extraction import regles

        lignes, erreurs = regles.extraire(rapports)
    elif systeme == "ner":
        from cu6.extraction import ner

        try:
            lignes, erreurs = ner.extraire(rapports, model_path or config.MODELE_NER_DEFAUT)
        except FileNotFoundError as exc:
            raise click.ClickException(str(exc)) from exc
    else:
        from cu6.extraction import llm

        try:
            lignes, erreurs = llm.extraire(rapports, split, overwrite_cache)
        except RuntimeError as exc:
            raise click.ClickException(str(exc)) from exc
    fusion.ecrire_predictions(split, systeme, lignes, erreurs)


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.option(
    "--corpus",
    type=click.Choice(list(config.CORPUS)),
    envvar="CORPUS",
    default="bacthub",
    show_default=True,
    help="bacthub : brat de data/dataset ; parhaf : Hub Hugging Face",
)
@click.option(
    "--log-level",
    type=click.Choice(["DEBUG", "INFO", "WARNING", "ERROR"], case_sensitive=False),
    default="INFO",
    show_default=True,
    help="niveau des messages en console ; le fichier output/logs/cu6.log recoit toujours le niveau DEBUG",
)
def cli(corpus: str, log_level: str) -> None:
    """Triplets bacteriemie / bacterie / site primaire sur BactHub ou PARHAF."""
    config.choisir_corpus(corpus)
    config.configurer_logs(log_level)


@cli.command()
@options_echantillon
def regles(split: str, max_docs: int, doc_ids: str, seulement_gold: bool) -> None:
    """Extraction par le moteur de regles ezannot."""
    rapports = charger_rapports(split, seulement_gold, _liste(doc_ids), max_docs)
    extraire("regles", rapports, split, None, False)


@cli.command()
@options_echantillon
@option_modele
def ner(split: str, max_docs: int, doc_ids: str, seulement_gold: bool, model_path: str | None) -> None:
    """Extraction par le modele NER EDS-NLP."""
    rapports = charger_rapports(split, seulement_gold, _liste(doc_ids), max_docs)
    extraire("ner", rapports, split, model_path, False)


@cli.command()
@options_echantillon
@option_cache
def llm(split: str, max_docs: int, doc_ids: str, seulement_gold: bool, overwrite_cache: bool) -> None:
    """Extraction par LLM (promptify, serveur vLLM local)."""
    rapports = charger_rapports(split, seulement_gold, _liste(doc_ids), max_docs)
    extraire("llm", rapports, split, None, overwrite_cache)


@cli.command()
@option_split
@click.option("--max-docs", type=int, envvar="MAX_DOCS", default=0, help="0 = tous")
@click.option("--doc-ids", envvar="DOC_IDS", default="", help="sous-chaines d'identifiants, virgules")
@click.option("--si-absent", is_flag=True, help="ne rien faire si le gold du split existe deja")
@click.option("--llm-sites/--no-llm-sites", default=True, show_default=True, help="LLM pour les sites non categorises")
@click.option("--fusion/--no-fusion", default=True, show_default=True, help="fusion LLM des mentions en episodes")
@click.option("--overwrite/--no-overwrite", default=False, show_default=True, help="ecraser les CAS de sortie")
@click.option("--overwrite-cache", is_flag=True, help="ignorer le cache de fusion LLM")
@click.option("--dataset/--no-dataset", default=True, show_default=True, help="exporter le dataset parquet")
def gold(
    split: str,
    max_docs: int,
    doc_ids: str,
    si_absent: bool,
    llm_sites: bool,
    fusion: bool,
    overwrite: bool,
    overwrite_cache: bool,
    dataset: bool,
) -> None:
    """Generation du gold : triplets, episodes, CAS Inception, dataset parquet."""
    from cu6.gold.generer import generer_gold

    existant = config.GOLD / f"{split}_episodes.jsonl"
    if si_absent and existant.exists():
        logger.info("Gold deja present : {}", existant)
        return
    click.echo(
        "\n" + generer_gold(split, max_docs, _liste(doc_ids), llm_sites, fusion, overwrite, overwrite_cache, dataset)
    )


@cli.command()
@option_split
@click.option(
    "--llm/--no-llm",
    "use_llm",
    default=False,
    show_default=True,
    help="repli LLM pour les bacteries et sites inconnus des lexiques",
)
@click.option("--docs-predits", is_flag=True, help="restreindre le gold aux CR traites par chaque systeme")
@click.option(
    "--gold", "gold_path", type=click.Path(path_type=Path), default=None, help="defaut : {split}_episodes.jsonl"
)
@click.option(
    "--pred",
    "preds",
    type=click.Path(path_type=Path),
    multiple=True,
    help="defaut : tous les {split}_predictions_*.jsonl",
)
def evaluer(split: str, use_llm: bool, docs_predits: bool, gold_path: Path | None, preds: tuple[Path, ...]) -> None:
    """Evaluation des predictions contre les episodes gold."""
    from cu6.evaluation.metriques import evaluer_split

    try:
        evaluer_split(split, use_llm, docs_predits, gold_path, preds)
    except FileNotFoundError as exc:
        raise click.ClickException(str(exc)) from exc


@cli.command()
@option_split
def visualiser(split: str) -> None:
    """Page HTML de l'evaluation."""
    from cu6.evaluation.rapport_html import generer_page

    try:
        logger.info("-> {}", generer_page(split))
    except FileNotFoundError as exc:
        raise click.ClickException(str(exc)) from exc


@cli.command()
@click.option(
    "--fusionner",
    multiple=True,
    metavar="LABEL=CIBLE",
    help="renommer un label avant l'entrainement, ex. Infection=Site ; repetable",
)
@click.option("--max-steps", type=int, default=1000, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
def entrainer(fusionner: tuple[str, ...], max_steps: int, seed: int) -> None:
    """Entrainement du modele NER sur le corpus, ecrit dans artifacts/{corpus}/model-last."""
    from cu6 import entrainement

    mal_formes = [f for f in fusionner if f.count("=") != 1 or not all(f.split("="))]
    if mal_formes:
        raise click.BadParameter(f"attendu LABEL=CIBLE, recu {mal_formes}", param_hint="--fusionner")
    try:
        modele = entrainement.entrainer(dict(f.split("=") for f in fusionner), max_steps, seed)
    except FileNotFoundError as exc:
        raise click.ClickException(str(exc)) from exc
    logger.info("-> {}", modele)


@cli.command()
@options_echantillon
@click.option("--systemes", default=",".join(SYSTEMES), show_default=True, help="parmi regles, ner, llm")
@option_modele
@option_cache
@click.option(
    "--llm/--no-llm",
    "use_llm",
    default=False,
    show_default=True,
    help="repli LLM de l'evaluation pour les valeurs inconnues des lexiques",
)
@click.option("--sans-extraction", is_flag=True, help="evaluer les predictions deja presentes")
@click.option("--sans-viz", is_flag=True, help="ne pas generer la page HTML")
def pipeline(
    split: str,
    max_docs: int,
    doc_ids: str,
    seulement_gold: bool,
    systemes: str,
    model_path: str | None,
    overwrite_cache: bool,
    use_llm: bool,
    sans_extraction: bool,
    sans_viz: bool,
) -> None:
    """Extraction par chaque systeme, puis evaluation et page HTML."""
    from cu6.evaluation.metriques import evaluer_split
    from cu6.evaluation.rapport_html import generer_page

    demandes = _liste(systemes)
    inconnus = [s for s in demandes if s not in SYSTEMES]
    if inconnus:
        raise click.ClickException(f"Systeme(s) inconnu(s) : {inconnus} (attendu : {', '.join(SYSTEMES)})")

    ids = _liste(doc_ids)
    if not sans_extraction:
        rapports = charger_rapports(split, seulement_gold, ids, max_docs)
        logger.info("{} CR a traiter (split={})", len(rapports), split)
        for systeme in (s for s in SYSTEMES if s in demandes):
            extraire(systeme, rapports, split, model_path, overwrite_cache)

    try:
        evaluer_split(split, use_llm, docs_predits=bool(ids or max_docs))
        if not sans_viz:
            logger.info("-> {}", generer_page(split))
    except FileNotFoundError as exc:
        raise click.ClickException(str(exc)) from exc
