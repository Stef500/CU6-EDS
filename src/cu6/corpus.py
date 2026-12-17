"""Lecture des corpus et des fichiers JSONL.

Quel que soit le format des annotations, un split est rendu sous la forme des 3 tables PARHAF
(``document_metadata``, ``spans``, ``relations``) : le reste du code ignore d'ou elles viennent.

PARHAF (HealthDataHub/PARHAF-infectiology-annotated) : tables lues dans
``data/parhaf/{split}/*.parquet``. Si elles manquent, elles sont telechargees depuis le Hub, ou,
pour un split que le Hub ne publie pas (test a ce jour), reconstruites depuis les CAS Inception ;
puis mises en cache en parquet.

BactHub : dossier brat ``data/dataset/{split}`` (``.txt`` + ``.ann``), relu a chaque appel. Le
brat ne porte aucune relation : la table ``relations`` est vide, et ``attribute_SITE`` garde
l'attribut ``Direct`` / ``Indirect`` des sites.

Conventions PARHAF : dans ``relations``, ``target_term_id`` est la bacteriemie (Governor du CAS)
et ``source_term_id`` la bacterie ou le site (Dependent). Les offsets des relations ne sont pas
fiables : on passe toujours par ``spans``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from cu6 import config

if TYPE_CHECKING:
    import pandas as pd

HF_DATASET = "HealthDataHub/PARHAF-infectiology-annotated"
TABLES = ("document_metadata", "spans", "relations")

TYPE_CONCEPT = "webanno.custom.CONCEPT"
TYPE_RELATION = "webanno.custom.RELATIONS"

COLONNES_SPANS = (
    "report",
    "span_id",
    "span_type",
    "begin",
    "end",
    "span_text",
    "attribute_LABEL",
    "attribute_NEGATION",
)
LABELS_BRAT = ("Bacteriemie", "Bacterie", "Site_primaire", "Site_secondaire", "Infection")
ATTRIBUTS_SITE = ("Direct", "Indirect")

COLONNES_RELATIONS = (
    "report",
    "relation_id",
    "begin",
    "end",
    "source_term_id",
    "source_text",
    "target_term_id",
    "target_text",
    "attribute_RelationAgentPathogene",
    "attribute_RelationSitePrimaire",
    "attribute_RelationOrigine",
)


def lire_jsonl(chemin: Path) -> list[dict[str, Any]]:
    """Lignes JSON d'un fichier, lignes vides ignorees."""
    return [json.loads(ligne) for ligne in chemin.read_text(encoding="utf-8").splitlines() if ligne.strip()]


def ecrire_jsonl(chemin: Path, lignes: list[dict[str, Any]]) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text("".join(json.dumps(ligne, ensure_ascii=False) + "\n" for ligne in lignes), encoding="utf-8")


def tables_depuis_cas(dossier: Path) -> dict[str, pd.DataFrame]:
    """Reconstruit les 3 tables PARHAF (schema du Hub) depuis un dossier de CAS Inception.

    ``%ID`` du CONCEPT = span_id ; ``@Governor`` = target_term_id ; ``@Dependent`` = source_term_id ;
    sofa = full_text. Les attributs de relation absents valent None.

    Lit aussi un CAS enrichi par ``cu6.gold.cas`` : les copies de CONCEPT (``COPIE_DE``) sont
    ecartees et leurs relations ramenees au CONCEPT d'origine, comme dans l'annotation humaine.
    """
    import cassis
    import pandas as pd

    fichiers = sorted(dossier.glob("*.json"))
    if not fichiers:
        raise FileNotFoundError(f"Aucun CAS dans {dossier} : split ni publie sur le Hub ni exporte d'Inception")
    docs: list[dict[str, Any]] = []
    spans: list[dict[str, Any]] = []
    relations: list[dict[str, Any]] = []
    for chemin in fichiers:
        report = chemin.stem
        with chemin.open(encoding="utf-8") as f:
            cas = cassis.load_cas_from_json(f)
        docs.append({"report": report, "full_text": cas.sofa_string})
        origines = {}  # copie de CONCEPT -> CONCEPT d'origine
        tous = {fs.xmiID: fs for fs in cas.select(TYPE_CONCEPT)}
        for fs in tous.values():
            if (orig := getattr(fs, "COPIE_DE", None)) and orig in tous:
                origines[fs.xmiID] = tous[orig]
        for fs in sorted(tous.values(), key=lambda x: x.xmiID):
            if fs.xmiID in origines:
                continue
            spans.append(
                {
                    "report": report,
                    "span_id": fs.xmiID,
                    "span_type": "CONCEPT",
                    "begin": fs.begin,
                    "end": fs.end,
                    "span_text": fs.get_covered_text(),
                    "attribute_LABEL": fs.LABEL,
                    "attribute_NEGATION": fs.NEGATION,
                }
            )
        for fs in sorted(cas.select(TYPE_RELATION), key=lambda x: x.xmiID):
            dep, gov = fs.Dependent, fs.Governor
            dep, gov = origines.get(dep.xmiID, dep), origines.get(gov.xmiID, gov)
            relations.append(
                {
                    "report": report,
                    "relation_id": fs.xmiID,
                    "begin": fs.begin,
                    "end": fs.end,
                    "source_term_id": dep.xmiID,
                    "source_text": dep.get_covered_text(),
                    "target_term_id": gov.xmiID,
                    "target_text": gov.get_covered_text(),
                    "attribute_RelationAgentPathogene": fs.RelationAgentPathogene,
                    "attribute_RelationSitePrimaire": fs.RelationSitePrimaire,
                    "attribute_RelationOrigine": fs.RelationOrigine,
                }
            )
    return {
        "document_metadata": pd.DataFrame(docs, columns=["report", "full_text"]),
        "spans": pd.DataFrame(spans, columns=list(COLONNES_SPANS)),
        "relations": pd.DataFrame(relations, columns=list(COLONNES_RELATIONS)),
    }


def lire_ann(chemin: Path) -> list[dict[str, Any]]:
    """Entites d'un ``.ann`` brat, dans l'ordre du fichier, avec leurs attributs.

    Span discontinu (``10 15;20 25``) : enveloppe [10, 25]. Attribut binaire (``A1 Direct T3``) :
    valeur = nom de l'attribut. Relations, evenements et notes ignores.
    """
    entites: dict[str, dict[str, Any]] = {}
    attributs: list[tuple[str, str, str]] = []
    for ligne in chemin.read_text(encoding="utf-8").splitlines():
        champs = ligne.split("\t")
        if len(champs) < 2:
            continue
        if champs[0].startswith("T"):
            label, _, offsets = champs[1].partition(" ")
            bornes = [int(n) for morceau in offsets.split(";") for n in morceau.split()]
            entites[champs[0]] = {
                "id": champs[0],
                "label": label,
                "begin": min(bornes),
                "end": max(bornes),
                "text": champs[2] if len(champs) > 2 else "",
                "attributs": {},
            }
        elif champs[0].startswith(("A", "M")):
            morceaux = champs[1].split()
            if len(morceaux) >= 2:
                attributs.append((morceaux[1], morceaux[0], morceaux[2] if len(morceaux) > 2 else morceaux[0]))
    for cible, nom, valeur in attributs:
        if cible in entites:
            entites[cible]["attributs"][nom] = valeur
    return list(entites.values())


def tables_depuis_brat(dossier: Path) -> dict[str, pd.DataFrame]:
    """Les 3 tables PARHAF depuis un dossier brat, restreintes aux labels ``LABELS_BRAT``.

    ``T12`` donne le span_id 12. BactHub n'annote pas de mention niee : tout est ``Present``.
    """
    import pandas as pd

    if not dossier.is_dir():
        raise FileNotFoundError(f"Dossier brat absent : {dossier}")
    docs: list[dict[str, Any]] = []
    spans: list[dict[str, Any]] = []
    for txt in sorted(dossier.glob("*.txt")):
        docs.append({"report": txt.stem, "full_text": txt.read_text(encoding="utf-8")})
        ann = txt.with_suffix(".ann")
        for e in lire_ann(ann) if ann.exists() else []:
            if e["label"] not in LABELS_BRAT:
                continue
            attributs = set(e["attributs"]) | set(e["attributs"].values())
            spans.append(
                {
                    "report": txt.stem,
                    "span_id": int(e["id"][1:]),
                    "span_type": "CONCEPT",
                    "begin": e["begin"],
                    "end": e["end"],
                    "span_text": e["text"],
                    "attribute_LABEL": e["label"],
                    "attribute_NEGATION": "Present",
                    "attribute_SITE": next((a for a in ATTRIBUTS_SITE if a in attributs), None),
                }
            )
    return {
        "document_metadata": pd.DataFrame(docs, columns=["report", "full_text"]),
        "spans": pd.DataFrame(spans, columns=[*COLONNES_SPANS, "attribute_SITE"]),
        "relations": pd.DataFrame(columns=list(COLONNES_RELATIONS)),
    }


def charger_tables(split: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(document_metadata, spans, relations) d'un split du corpus actif."""
    import pandas as pd

    if config.CORPUS_ACTIF.format == "brat":
        dfs = tables_depuis_brat(config.BACTHUB_DIR / split)
        docs, spans, relations = (dfs[t] for t in TABLES)
        logger.info("Split {} : {} docs, {} spans (brat)", split, len(docs), len(spans))
        return docs, spans, relations

    base = config.PARHAF_DIR / split
    chemins = {t: base / f"{t}.parquet" for t in TABLES}
    if all(p.exists() for p in chemins.values()):
        dfs = {t: pd.read_parquet(p) for t, p in chemins.items()}
    else:
        from datasets import load_dataset

        try:
            logger.info("Split {} : telechargement de {}", split, HF_DATASET)
            dfs = {t: load_dataset(HF_DATASET, t, split=split).to_pandas() for t in TABLES}
        except ValueError:
            # datasets leve ValueError pour un split que le depot ne publie pas.
            dossier = config.CAS_DIR / split.upper()
            logger.info("Split {} : absent du Hub, reconstruction depuis {}", split, dossier)
            dfs = tables_depuis_cas(dossier)
        base.mkdir(parents=True, exist_ok=True)
        for t in TABLES:
            dfs[t].to_parquet(chemins[t], index=False)
    docs, spans, relations = (dfs[t] for t in TABLES)
    logger.info("Split {} : {} docs, {} spans, {} relations", split, len(docs), len(spans), len(relations))
    return docs, spans, relations


def filtrer(reports: list[str], doc_ids: list[str], max_docs: int) -> list[str]:
    """Filtre par sous-chaines d'identifiant, sinon par nombre (0 = tous)."""
    if doc_ids:
        return [r for r in reports if any(s in r for s in doc_ids)]
    return reports[:max_docs] if max_docs > 0 else reports


def charger_rapports(
    split: str, seulement_gold: bool = True, doc_ids: list[str] | None = None, max_docs: int = 0
) -> list[dict[str, str]]:
    """CR a traiter : ``[{"id", "texte"}]``, restreints par defaut a ceux du gold ``{split}_episodes.jsonl``."""
    docs, _, _ = charger_tables(split)
    textes = dict(zip(docs["report"], docs["full_text"], strict=True))
    reports = list(textes)
    if seulement_gold:
        gold = config.GOLD / f"{split}_episodes.jsonl"
        if gold.exists():
            avec_gold = {ligne["report"] for ligne in lire_jsonl(gold)}
            reports = [r for r in reports if r in avec_gold]
            logger.info("Restriction aux {} CR presents dans {}", len(avec_gold), gold.name)
        else:
            logger.warning("Gold episodes absent ({}) : aucune restriction", gold)
    return [{"id": r, "texte": textes[r]} for r in filtrer(reports, doc_ids or [], max_docs)]


def charger_textes(split: str) -> dict[str, dict[str, Any]]:
    """Par CR : texte integral et mentions gold triees, pour la page de visualisation."""
    docs, spans, _ = charger_tables(split)
    textes: dict[str, dict[str, Any]] = {}
    for d in docs.itertuples(index=False):
        du_doc = spans[spans.report == d.report].sort_values("begin")
        textes[d.report] = {
            "full_text": d.full_text,
            "spans": [
                {
                    "id": int(s.span_id),
                    "begin": int(s.begin),
                    "end": int(s.end),
                    "text": str(s.span_text),
                    "label": str(s.attribute_LABEL),
                    "negation": str(s.attribute_NEGATION),
                }
                for s in du_doc.itertuples(index=False)
            ],
        }
    return textes
