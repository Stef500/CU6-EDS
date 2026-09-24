"""Entrainement du modele NER EDS-NLP sur le corpus actif, a part de la chaine d'extraction.

Les annotations du corpus sont d'abord exportees en brat dans ``data/entrainement/{corpus}/{split}``,
avec les labels de la tache triplet :

    Bacteriemie        mention ``Present``
    Bacteriemie_niee   mention ``Absent`` / ``Indetermine`` : le modele apprend la distinction
                       plutot que d'ignorer une mention qui ressemble a une bacteriemie
    Bacterie, Infection, Site (PARHAF), Site_primaire et Site_secondaire (BactHub)

``fusion_labels`` renomme des labels a l'export, par exemple ``{"Infection": "Site"}`` pour
entrainer un modele qui ne distingue plus l'infection du site.

``edsnlp.train`` est ensuite lance sur ``ressources/entrainement.yml`` ; le modele est ecrit dans
``artifacts/{corpus}/model-last``, ou ``cu6 ner`` et ``cu6 pipeline`` le prennent par defaut.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from loguru import logger

from cu6 import config
from cu6.corpus import charger_tables
from cu6.gold.episodes import LABEL_BACTERIEMIE, NEG_PRESENT

LABEL_NIEE = "Bacteriemie_niee"
LABELS_ENTRAINES = ("Bacteriemie", "Bacterie", "Infection", "Site", "Site_primaire", "Site_secondaire")


def _sur_une_ligne(texte: str) -> str:
    return " ".join(texte.split())


def exporter_brat(split: str, dossier: Path, fusion_labels: dict[str, str]) -> int:
    """Ecrit ``{report}.txt`` et ``{report}.ann`` pour chaque CR du split ; renvoie le nombre de mentions.

    Une mention dont le texte ne correspond pas a ses offsets est ignoree (span discontinu du brat,
    decalage d'export).
    """
    docs, spans, _ = charger_tables(split)
    dossier.mkdir(parents=True, exist_ok=True)
    mentions = 0
    for d in docs.itertuples(index=False):
        texte = str(d.full_text)
        lignes: list[str] = []
        for r in spans[spans["report"] == d.report].sort_values(["begin", "end"]).itertuples(index=False):
            label = str(r.attribute_LABEL)
            if label not in LABELS_ENTRAINES:
                continue
            if label == LABEL_BACTERIEMIE and r.attribute_NEGATION != NEG_PRESENT:
                label = LABEL_NIEE
            debut, fin = int(r.begin), int(r.end)
            if _sur_une_ligne(texte[debut:fin]) != _sur_une_ligne(str(r.span_text)):
                logger.warning("{} mention {} : {!r} absent des offsets, ignoree", d.report, r.span_id, r.span_text)
                continue
            label = fusion_labels.get(label, label)
            lignes.append(f"T{len(lignes) + 1}\t{label} {debut} {fin}\t{_sur_une_ligne(texte[debut:fin])}\n")
        (dossier / f"{d.report}.txt").write_text(texte, encoding="utf-8", newline="\n")
        (dossier / f"{d.report}.ann").write_text("".join(lignes), encoding="utf-8", newline="\n")
        mentions += len(lignes)
    logger.info("Split {} : {} CR, {} mentions -> {}", split, len(docs), mentions, dossier)
    return mentions


def entrainer(fusion_labels: dict[str, str], max_steps: int, seed: int) -> Path:
    """Exporte train et validation en brat, lance ``edsnlp.train`` ; renvoie le dossier du modele."""
    corpus = config.CORPUS_ACTIF
    donnees = config.DATA / "entrainement" / corpus.nom
    sortie = config.RACINE / "artifacts" / corpus.nom
    for split in ("train", corpus.split_validation):
        exporter_brat(split, donnees / split, fusion_labels)
    commande = [
        sys.executable,
        "-m",
        "edsnlp.train",
        "--config",
        str(config.ENTRAINEMENT_YML),
        f"--seed={seed}",
        f"--vars.train={donnees / 'train'}",
        f"--vars.dev={donnees / corpus.split_validation}",
        f"--vars.sortie={sortie}",
        f"--train.max_steps={max_steps}",
    ]
    logger.info("Entrainement : {}", " ".join(commande))
    subprocess.run(commande, check=True)
    return sortie / "model-last"
