"""Extraction par le moteur de regles ezannot : terminologies, regles, puis fusion en episodes.

On passe par ``TerminologySearcher.text_batch_to_df``, qui expose les relations
(bacteriemie -> bacterie / site, fermees par ``regles_custom.transitive_closure``).
"""

from __future__ import annotations

import logging
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import spacy
from loguru import logger

from cu6 import config
from cu6.extraction import fusion
from cu6.extraction import regles_custom as c
from cu6.vendor.ezannot import custom_boolean, rules, schema, searcher
from cu6.vendor.ezannot.toolbox import length_preserving_clean_text, slugify

SYSTEME = "regles"
REGLES_CUSTOM = [c.get_site, c.get_infection, c.get_date_hemoculture, c.transitive_closure]


class Configuration:
    """Reglages lus par ezannot (``conf.X``)."""

    def __init__(self) -> None:
        self.debug_level = 3

        self.SPACY_MODEL = "fr_core_news_sm"

        self.ATTRIBUTE_SEPARATOR = "|"
        self.KEY_VALUE_SEPARATOR = ":"
        self.PATH_SEPARATOR = ">"
        self.ALLOW_SHORT_NAMES = False

        self.SIMILARITY_THRESHOLD = 0.80

        self.SECTION_SPLITTER = "section_v2"

        self.SECTION_PREFIX = "SECTION_"
        self.SECTION_TYPES = {
            "head",
            "motif",
            "antecedent",
            "antecedent_familiaux",
            "mode_de_vie",
            "traitement_entree",
            "histoire",
            "examen_clinique",
            "examen_complementaire",
            "evolution",
            "conclusion",
            "traitement_sortie",
            "traitement",
            "autre",
        }
        self.KEEP_SECTIONS_IN_DATAFRAMES = False

        self.WORD_JOKER_UP_TO_5 = ["___"]  # replace between 0 and 5 tokens
        self.WORD_JOKER_UP_TO_3 = ["...", "....", "…", "…."]  # replace between 0 and 3 tokens
        self.WORD_JOKER_UP_TO_N = ["*", ">"]  # replace between 0 and n tokens
        self.WORD_JOKER = ["."]  # replace 1 token
        self.WORD_OPTIONAL_JOKER = ["?"]  # replace 0 or 1 token
        self.NUM_JOKER = "<NUM>"  # replace a number
        self.MAX_N = 15  # * joker cannot extend over more than MAX_N tokens (-1 for no limit)
        self.STAR_STOPPER = {".", ",", ";", "(", ")", ":", "!", "?"}
        self.SAME_SENTENCE_OPERATOR = "<>"

        self.OP_NOT = "NOT"
        self.OP_AND = "AND"
        self.OP_OR = "OR"
        self.OP_IN = "IN"
        self.OP_CONTAINS = "CONTAINS"
        self.OP_OVERLAPS = "OVERLAPS"

        self.RULE_ACTIONS = [self.RULE_REMOVE, self.RULE_ADD, self.RULE_LINK] = ["REMOVE", "ADD", "LINK"]

        self.NUM_REGEX = r"\d+([,.]\d+)?"

        self.EXTRA_TOKEN_SEPARATORS = [":", "=", "/"]

        self.METADATA_ENTITY_NAME = "metadata"
        self.METADATA_ANNOTATION_DONE_ATTRIBUTE = "done"

        self.BRAT_DONE_REGEX = re.compile(f"A\\d+\t{self.METADATA_ANNOTATION_DONE_ATTRIBUTE} T(\\d+)")
        self.BRAT_METADATA_REGEX = re.compile(f"T(\\d+)\t{self.METADATA_ENTITY_NAME} \\d+ \\d+\t.*")


@dataclass
class Moteur:
    """Moteur de regles ezannot initialise (spaCy, schema, terminologies, regles)."""

    searcher: searcher.TerminologySearcher
    rule_dict: dict[str, Any]
    ids: dict[str, dict[str, Any]]
    is_a_hierarchy: dict[str, Any]
    second_level_rules: Any
    brat_disabled_entities: set[str]

    def annoter_df(
        self, text_paths: list[str], visit_ids: list[str]
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """(entites, types, relations, types_relations) : 4 DataFrames ezannot."""
        return self.searcher.text_batch_to_df(
            text_paths,
            visit_ids,
            self.rule_dict,
            self.ids,
            is_a_hierarchy=self.is_a_hierarchy,
            second_level_rules=self.second_level_rules,
            brat_disabled_entities=self.brat_disabled_entities,
            custom_rule_functions=REGLES_CUSTOM,
            n_process=1,
            debug_level=0,
        )


def _sauf_onglet_annexe(record: logging.LogRecord) -> bool:
    """Masque l'avertissement d'ezannot sur le second onglet du schema, conserve volontairement."""
    return not record.getMessage().startswith("Ignored sheet Feuille2")


def charger_moteur() -> Moteur:
    """Charge spaCy, le schema, les terminologies et les regles de ``cu6/ressources``."""
    logging.getLogger().addFilter(_sauf_onglet_annexe)
    conf = Configuration()
    logger.info("Chargement du modele spaCy {}", conf.SPACY_MODEL)
    nlp = spacy.load(conf.SPACY_MODEL, disable=["ner", "tagger", "parser"])

    ids, _, is_a_hierarchy, _, _, brat_disabled_entities, _ = schema.parse_schema_excel(
        str(config.SCHEMA_XLSX), conf, add_sections=True
    )
    if conf.SECTION_SPLITTER is not None:
        section_ids = {slugify(conf.SECTION_PREFIX + s) for s in conf.SECTION_TYPES}
    else:
        section_ids = set()

    rule_parser = custom_boolean.CustomBooleanAlgebra()
    chercheur = searcher.TerminologySearcher(
        conf,
        threshold=conf.SIMILARITY_THRESHOLD,
        spacy_model_object=nlp,
        section_splitter_path=str(config.SECTIONS_PICKLE),
        rule_parser=rule_parser,
    )
    logger.info("Chargement des terminologies et des regles")
    second_level_rules = chercheur.load_terminologies([str(p) for p in config.TERMINOLOGIES_XLSX], ids)
    rule_dict = rules.load_rules([str(config.REGLES_XLSX)], rule_parser, ids, section_ids, conf)
    return Moteur(chercheur, rule_dict, ids, is_a_hierarchy, second_level_rules, brat_disabled_entities)


def type_entite(moteur: Moteur, elem_id: str) -> str | None:
    """Slug de l'entite : l'id lui-meme, ou son parent pour un attribut (ex. Klebsiella -> Bacterie)."""
    info = moteur.ids.get(elem_id)
    if info is None:
        return None
    if info["type"] == schema.ATTRIBUTE:
        return slugify(info["value"][0])
    return elem_id


def entites_relations(
    moteur: Moteur, df_ent: pd.DataFrame, df_rel: pd.DataFrame, report: str
) -> tuple[list[fusion.Entite], list[tuple[str, str]]]:
    """Convertit les DataFrames ezannot d'un document en entites (dedoublonnees par cle/type) + relations."""
    vues: set[tuple[str, str]] = set()
    entites: list[fusion.Entite] = []
    for r in df_ent[df_ent["visit_id"] == report].itertuples(index=False):
        t = type_entite(moteur, r.ehr_phenotyping_normalized_value_as_string)
        if t is None or (r.ehr_phenotyping_id, t) in vues:
            continue
        vues.add((r.ehr_phenotyping_id, t))
        entites.append(
            fusion.Entite(
                id=str(r.ehr_phenotyping_id),
                type=t,
                begin=int(r.ehr_phenotyping_offset_start),
                end=int(r.ehr_phenotyping_offset_end),
                text=str(r.ehr_phenotyping_value_as_string),
            )
        )
    relations = [
        (str(r.ehr_phenotyping_source_id), str(r.ehr_phenotyping_target_id))
        for r in df_rel[df_rel["visit_id"] == report].itertuples(index=False)
    ]
    return entites, relations


def extraire(rapports: list[dict[str, str]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(lignes de predictions, lignes d'erreurs) pour des CR ``{"id", "texte"}``."""
    if not rapports:
        return [], []
    moteur = charger_moteur()

    # ezannot lit des fichiers : les textes passent par un dossier temporaire.
    with tempfile.TemporaryDirectory(prefix="regles_cu6_") as tmp:
        chemins: list[str] = []
        for rap in rapports:
            p = Path(tmp) / f"{rap['id']}.txt"
            p.write_text(rap["texte"], encoding="utf-8")
            chemins.append(str(p))
        logger.info("Moteur de regles sur {} CR...", len(chemins))
        df_ent, _, df_rel, _ = moteur.annoter_df(chemins, [r["id"] for r in rapports])

    lignes_pred: list[dict[str, Any]] = []
    lignes_err: list[dict[str, Any]] = []
    for rap in rapports:
        try:
            entites, relations = entites_relations(moteur, df_ent, df_rel, rap["id"])
            doc = moteur.searcher.nlp(length_preserving_clean_text(rap["texte"]))
            lignes = fusion.lignes_predictions(
                rap["id"], rap["texte"], fusion.bornes_phrases(doc), entites, relations, SYSTEME
            )
        except Exception as exc:
            logger.error("{} : echec ({})", rap["id"], exc)
            lignes_err.append({"report": rap["id"], "error": str(exc)})
            continue
        lignes_pred.extend(lignes)
        fusion.journaliser_document(rap["id"], entites, lignes)
    return lignes_pred, lignes_err
