"""Categorie anatomique d'un site primaire (ou d'une infection d'origine).

Cascade : lexique -> tables TSV -> cache LLM -> LLM (optionnel) -> ``non-categorise``.
Sert au gold (cle = ``report#span_id``, le contexte tranche) et a l'evaluation des predictions
(cle = mention sans accents). Chaque usage a son fichier de cache, au format
``cle \\t mention \\t categorie``.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Literal

from loguru import logger
from pydantic import BaseModel

from cu6 import config, llm_client
from cu6.texte import sans_accents

CATEGORIES_SITE: tuple[str, ...] = (
    "urinaire",
    "digestif",
    "respiratoire",
    "osteo-articulaire",
    "neuro-meninge",
    "orl-stomato",
    "peau-parties-molles",
    "cardiaque",
    "vasculaire",
    "dispositif",
    "genital",
    "systemique",
    "oculaire",
    "obstetrical-neonatal",
    "autre",
)
NON_CATEGORISE = "non-categorise"
TAILLE_LOT_LLM = 40

# Abreviations metier, reconnues en mot entier.
ABBREV: dict[str, str] = {
    "ecbu": "urinaire",
    "pna": "urinaire",
    "bu": "urinaire",
    "ecbc": "respiratoire",
    "coproculture": "digestif",
    "vvp": "dispositif",
    "cip": "dispositif",
    "kt": "dispositif",
    "ktc": "dispositif",
    "kta": "dispositif",
    "dai": "dispositif",
    "fav": "dispositif",
    "cvc": "dispositif",
    "pac": "dispositif",
    "dhbnn": "peau-parties-molles",
    "lig": "respiratoire",  # lobe inferieur gauche
    "mig": "peau-parties-molles",  # membre inferieur gauche
    "anal": "digestif",  # mot entier : pas 'analyse'
}

# Lexique anatomique, reconnu en sous-chaine. Ancre sur le guide CU6
# (2.4.2 infections par systeme, 2.3 sites et prelevements, 3.2.3 dispositifs).
ANATO: dict[str, str] = {
    "urinaire": "urinaire",
    "prostat": "urinaire",
    "renal": "urinaire",
    "nephr": "urinaire",
    "vesicale": "urinaire",
    "autosondage": "urinaire",
    "mictionnel": "urinaire",
    "antigenurie": "urinaire",
    "cystite": "urinaire",
    "hepatique": "digestif",
    "biliaire": "digestif",
    "colique": "digestif",
    "digesti": "digestif",
    "abdomin": "digestif",
    "pancreat": "digestif",
    "ascite": "digestif",
    "diarrhee": "digestif",
    "periton": "digestif",
    "angiocholite": "digestif",
    "toxi-infection": "digestif",
    "pulmonaire": "respiratoire",
    "pleural": "respiratoire",
    "lobaire": "respiratoire",
    "lobe": "respiratoire",
    "pneumo": "respiratoire",
    "bronch": "respiratoire",
    "crachat": "respiratoire",
    "grippe": "respiratoire",
    "tubercul": "respiratoire",
    "osseux": "osteo-articulaire",
    "articulaire": "osteo-articulaire",
    "genou": "osteo-articulaire",
    "vertebr": "osteo-articulaire",
    "osteo": "osteo-articulaire",
    "arthrite": "osteo-articulaire",
    "spondylo": "osteo-articulaire",
    "discite": "osteo-articulaire",
    "cerebral": "neuro-meninge",
    "mening": "neuro-meninge",
    "dentaire": "orl-stomato",
    "stomato": "orl-stomato",
    "sinus": "orl-stomato",
    "orl": "orl-stomato",
    "otite": "orl-stomato",
    "cutane": "peau-parties-molles",
    "escarre": "peau-parties-molles",
    "plaie": "peau-parties-molles",
    "furoncle": "peau-parties-molles",
    "intertrigo": "peau-parties-molles",
    "erysipele": "peau-parties-molles",
    "ulcere": "peau-parties-molles",
    "peau": "peau-parties-molles",
    "dermo": "peau-parties-molles",
    "hypodermite": "peau-parties-molles",
    "fasciite": "peau-parties-molles",
    "membre": "peau-parties-molles",
    "jambe": "peau-parties-molles",
    "mollet": "peau-parties-molles",
    "muscle": "peau-parties-molles",
    "psoas": "peau-parties-molles",
    "endocardit": "cardiaque",
    "pericardite": "cardiaque",
    "veinite": "vasculaire",
    "phlebite": "vasculaire",
    "aortique": "vasculaire",
    "endoprothese": "vasculaire",
    "catheter": "dispositif",
    "midline": "dispositif",
    "picc": "dispositif",
    "chambre implantable": "dispositif",
    "drain": "dispositif",
    "prothese": "dispositif",
    "pacemaker": "dispositif",
    "defibrillateur": "dispositif",
    "valve artificielle": "dispositif",
    "sonde": "dispositif",
    "tracheotomie": "dispositif",
    "derivation ventriculaire": "dispositif",
    "orchi": "genital",
    "epididym": "genital",
    "salpingite": "genital",
    "vagin": "genital",
    "choc septique": "systemique",
    "sepsis severe": "systemique",
    "sirs": "systemique",
}

CategorieSite = Literal[
    "urinaire",
    "digestif",
    "respiratoire",
    "osteo-articulaire",
    "neuro-meninge",
    "orl-stomato",
    "peau-parties-molles",
    "cardiaque",
    "vasculaire",
    "dispositif",
    "genital",
    "systemique",
    "oculaire",
    "obstetrical-neonatal",
    "autre",
]


class ItemSiteLLM(BaseModel):
    cle: str
    categorie: CategorieSite


class ReponseSitesLLM(BaseModel):
    items: list[ItemSiteLLM]


def categoriser_lexique(mention: str) -> tuple[str, str] | None:
    """(categorie, declencheur) par lexique anatomique puis abreviations, sinon None."""
    m = sans_accents(mention)
    for mot, categorie in ANATO.items():
        if mot in m:
            return categorie, mot
    for abreviation, categorie in ABBREV.items():
        if re.search(rf"\b{re.escape(abreviation)}\b", m):
            return categorie, abreviation
    return None


def lire_tsv_categories(chemin: Path) -> dict[str, str]:
    """expression (sans accents) -> categorie. Une categorie hors liste est une erreur."""
    table: dict[str, str] = {}
    if not chemin.exists():
        logger.warning("TSV de categories absent : {}", chemin)
        return table
    for ligne in chemin.read_text(encoding="utf-8").splitlines():
        colonnes = ligne.rstrip("\r").split("\t")
        if len(colonnes) < 2 or not colonnes[0].strip():
            continue
        categorie = colonnes[1].strip()
        if categorie not in CATEGORIES_SITE:
            raise ValueError(f"Categorie inconnue {categorie!r} dans {chemin} (ligne {ligne!r})")
        table[sans_accents(colonnes[0])] = categorie
    return table


@lru_cache(maxsize=1)
def table_tsv() -> dict[str, str]:
    """Table des sites, completee par celle des infections (les sites priment)."""
    table = lire_tsv_categories(config.TSV_INFECTIONS)
    table.update(lire_tsv_categories(config.TSV_SITES))
    return table


def prompt_sites(contextes: list[str]) -> str:
    lignes = "\n".join(f"{k}\t{ctx}" for k, ctx in enumerate(contextes))
    return (
        "Tu es infectiologue. Chaque ligne ci-dessous contient un identifiant, une tabulation, "
        "puis un extrait de compte rendu hospitalier ou le site primaire d'une bacteriemie "
        "(ou l'infection d'origine) est encadre par {{ }}.\n"
        "Range chaque mention encadree dans UNE categorie anatomique parmi : " + ", ".join(CATEGORIES_SITE) + ".\n"
        "Utilise le contexte (ex. 'Pneumopathie d'inhalation {{basale droite}}' = respiratoire ; "
        "'central' = dispositif). 'autre' seulement si aucune categorie ne convient.\n"
        "Reponds avec un item par ligne, 'cle' = l'identifiant recopie tel quel.\n\n" + lignes
    )


class CategoriseurSite:
    """Categorise des mentions de site et tient les compteurs par source."""

    def __init__(self, use_llm: bool, cache: Path, reference: Path | None = None) -> None:
        """``reference`` : cache versionne, lu en plus de ``cache`` mais jamais modifie."""
        self.use_llm = use_llm
        self.chemin_cache = cache
        self.reference = reference
        self.tsv = table_tsv()
        self.cache = self._lire_cache()
        self.compteurs: dict[str, int] = {"lexique": 0, "tsv": 0, "llm": 0, "aucune": 0}
        self.appels_llm = 0
        self.non_categorises: dict[str, int] = {}

    def _lire_cache(self) -> dict[str, str]:
        cache: dict[str, str] = {}
        for chemin in (self.reference, self.chemin_cache):
            if chemin is None or not chemin.exists():
                continue
            for ligne in chemin.read_text(encoding="utf-8").splitlines()[1:]:
                colonnes = ligne.rstrip("\r").split("\t")
                if len(colonnes) >= 3 and colonnes[2] in CATEGORIES_SITE:
                    cache[colonnes[0]] = colonnes[2]
        return cache

    def _ajouter_cache(self, cle: str, mention: str, categorie: str) -> None:
        self.cache[cle] = categorie
        nouveau = not self.chemin_cache.exists()
        self.chemin_cache.parent.mkdir(parents=True, exist_ok=True)
        with self.chemin_cache.open("a", encoding="utf-8", newline="\n") as f:
            if nouveau:
                f.write("cle\tmention\tcategorie\n")
            f.write(f"{cle}\t{' '.join(mention.split())}\t{categorie}\n")

    def _deterministe(self, cle: str, mention: str) -> tuple[str, str, str] | None:
        lexique = categoriser_lexique(mention)
        if lexique:
            return lexique[0], lexique[1], "lexique"
        forme = sans_accents(mention)
        if forme in self.tsv:
            return self.tsv[forme], forme, "tsv"
        if cle in self.cache:
            return self.cache[cle], "", "llm"
        return None

    def _llm(self, restants: dict[str, tuple[str, str]]) -> None:
        """``restants`` : cle -> (mention, contexte). Ecrit les reponses dans le cache."""
        cles = list(restants)
        for i in range(0, len(cles), TAILLE_LOT_LLM):
            lot = cles[i : i + TAILLE_LOT_LLM]
            self.appels_llm += 1
            try:
                brut = llm_client.appeler(prompt_sites([restants[c][1] for c in lot]), ReponseSitesLLM)
                reponse = ReponseSitesLLM(**json.loads(brut))
            except Exception as exc:  # un lot rate ne doit pas arreter le traitement
                logger.warning("Reponse LLM sites invalide ({}) : lot ignore", exc)
                continue
            par_indice = {item.cle.strip(): item.categorie for item in reponse.items}
            for k, cle in enumerate(lot):
                if str(k) in par_indice:
                    self._ajouter_cache(cle, restants[cle][0], par_indice[str(k)])

    def categoriser_lot(self, items: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
        """``[(cle, mention, contexte)]`` -> ``[(categorie, declencheur, source)]``, dans le meme ordre.

        ``contexte`` est l'extrait ou la mention est encadree par {{ }} (lu seulement par le LLM).
        """
        restants: dict[str, tuple[str, str]] = {}
        for cle, mention, ctx in items:
            if self._deterministe(cle, mention) is None:
                restants.setdefault(cle, (mention, ctx))
        if restants and self.use_llm:
            self._llm(restants)
        sorties: list[tuple[str, str, str]] = []
        for cle, mention, _ in items:
            resultat = self._deterministe(cle, mention) or (NON_CATEGORISE, "", "aucune")
            self.compteurs[resultat[2]] += 1
            if resultat[0] == NON_CATEGORISE:
                self.non_categorises[mention] = self.non_categorises.get(mention, 0) + 1
                logger.warning("Site non categorise {} : {!r}", cle, mention)
            sorties.append(resultat)
        return sorties
