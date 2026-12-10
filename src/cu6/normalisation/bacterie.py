"""Normalisation des mentions de bacteries au niveau ESPECE.

Forme canonique : ``"genre espece"`` en minuscules sans accent
(``escherichia coli``, ``staphylococcus aureus``, ``streptococcus pneumoniae``).
Un genre seul (``staphylocoque``, ``Klebsiella``), un groupe (``BGN``, ``SCN``) ou un
marqueur de resistance (``BLSE``, ``ERV``) valent ``NON_CATEGORISE`` : ils ne matchent
aucune espece, ni entre eux.

Cascade :
  1. nettoyage (accents, casse, articles, prefixe ``[Positif]``) ;
  2. lexique construit depuis ``terminologie.md`` (groupes de niveau genre + variantes)
     complete par des alias manuels (noms francais, acronymes, fautes) ;
  3. regle generique ``X. espece`` resolue par l'espece (``k. pneumoniae`` -> klebsiella) ;
  4. caches TSV, reference versionnee puis ``config.CACHE_BACTERIES`` (mention nettoyee -> espece) ;
  5. LLM par lots (sortie structuree), reponses ajoutees au cache.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from functools import lru_cache

from loguru import logger
from pydantic import BaseModel

from cu6 import config, llm_client
from cu6.normalisation.site import NON_CATEGORISE
from cu6.texte import sans_accents

LOT_LLM = 40

# Groupes de terminologie.md qui ne sont pas des bacteries.
GROUPES_HORS_BACTERIES = {"Infection", "Site primaire", "Site secondaire", "Bactériémie", ""}
# Groupes bacteriens dont aucune variante ne designe une espece.
GROUPES_SANS_ESPECE = {"BGN", "HACEK", "Résistance bactérie"}

# concept terminologie -> genre latin (sinon : le concept lui-meme en minuscules).
GROUPE_VERS_GENRE: dict[str, str] = {
    "Staph": "staphylococcus",
    "Staph doré": "staphylococcus",
    "Staph blanc": "staphylococcus",
    "Strepto": "streptococcus",
    "Pneumo": "streptococcus",
    "Enterocoque": "enterococcus",
    "Acineto": "acinetobacter",
    "Coryne": "corynebacterium",
    "Clostri": "clostridium",
    "Steno": "stenotrophomonas",
    "Propioni": "cutibacterium",
    "Egghertella": "eggerthella",
    "Erysipelothryx": "erysipelothrix",
}

# Espece abregee / mal orthographiee / francisee -> espece latine.
ESPECE_CORRIGEE: dict[str, str] = {
    "epi": "epidermidis",
    "lugdu": "lugdunensis",
    "dore": "aureus",
    "heamolyticus": "haemolyticus",
    "morgani": "morganii",
    "morganni": "morganii",
    "morgannii": "morganii",
    "varicola": "variicola",
    "difficil": "difficile",
    "koserii": "koseri",
    "clocae": "cloacae",
    "enteriditis": "enteritidis",
    "inlfluenzae": "influenzae",
}

# Alias manuels (mention nettoyee -> canonique). Priment sur la derivation automatique.
ALIAS_MANUELS: dict[str, str] = {
    # noms francais / usuels
    "pneumocoque": "streptococcus pneumoniae",
    "pneumococcique": "streptococcus pneumoniae",
    "staphylocoque dore": "staphylococcus aureus",
    "staph dore": "staphylococcus aureus",
    "staphylococcus dore": "staphylococcus aureus",
    "colibacille": "escherichia coli",
    "escherichia": NON_CATEGORISE,
    "gonocoque": "neisseria gonorrhoeae",
    "meningocoque": "neisseria meningitidis",
    "pyo": "pseudomonas aeruginosa",
    "pyocyanique": "pseudomonas aeruginosa",
    "bk": "mycobacterium tuberculosis",
    "baar": "mycobacterium tuberculosis",
    "bacille de koch": "mycobacterium tuberculosis",
    "legionellose": "legionella pneumophila",
    "legionnella pneumophila": "legionella pneumophila",
    "strepto a": "streptococcus pyogenes",
    "streptocoque a": "streptococcus pyogenes",
    "streptocoque groupe a": "streptococcus pyogenes",
    "streptocoque du groupe a": "streptococcus pyogenes",
    "strepto b": "streptococcus agalactiae",
    "streptocoque b": "streptococcus agalactiae",
    "streptocoque groupe b": "streptococcus agalactiae",
    "streptocoque du groupe b": "streptococcus agalactiae",
    "salmonella enterica serotype enteritidis": "salmonella enteritidis",
    "salmonella enterica serotype enteriditis": "salmonella enteritidis",
    "salmonella enterica serovar enteritidis": "salmonella enteritidis",
    "salmonella enterica serovar enteriditis": "salmonella enteritidis",
    "salmonella enteritidis": "salmonella enteritidis",
    # especes absentes de la terminologie mais presentes dans le corpus
    "mycobacterium tuberculosis": "mycobacterium tuberculosis",
    "mycoplasma pneumoniae": "mycoplasma pneumoniae",
    "chlamydia trachomatis": "chlamydia trachomatis",
    "salmonella enterica": "salmonella enterica",
    "escherichia hermanii": "escherichia hermannii",
    "citrobacter koseri": "citrobacter koseri",
    "meningo c": "neisseria meningitidis",
    "legionnelle": "legionella pneumophila",
    "streptocoque beta-hemolytique du groupe a": "streptococcus pyogenes",
    "streptocoque beta-hemolytique du groupe b": "streptococcus agalactiae",
    # acronymes de sensibilite/resistance
    "sams": "staphylococcus aureus",
    "sasm": "staphylococcus aureus",
    "mssa": "staphylococcus aureus",
    "sarm": "staphylococcus aureus",
    "mrsa": "staphylococcus aureus",
    "serm": "staphylococcus epidermidis",
    "mrse": "staphylococcus epidermidis",
    # groupes / marqueurs sans espece
    "erv": NON_CATEGORISE,
    "bhre": NON_CATEGORISE,
    "epc": NON_CATEGORISE,
    "blse": NON_CATEGORISE,
    "abri": NON_CATEGORISE,
    "scn": NON_CATEGORISE,
    "bgn": NON_CATEGORISE,
    "cgp": NON_CATEGORISE,
    "eblse": NON_CATEGORISE,
    "chlamydia": NON_CATEGORISE,
    "corynebacterie": NON_CATEGORISE,
    "staphylocoques blancs": NON_CATEGORISE,
    "bacterie": NON_CATEGORISE,
    "bacterie hautement resistante emergente": NON_CATEGORISE,
    "staph coag neg": NON_CATEGORISE,
    "staph coagulase negative": NON_CATEGORISE,
    "staphylocoque a coagulase negative": NON_CATEGORISE,
    "cocci gram + en amas": NON_CATEGORISE,
    "cocci gram positif": NON_CATEGORISE,
    "bacille gram positif": NON_CATEGORISE,
    "bacille gram negatif": NON_CATEGORISE,
}

# Mots qui ne sont pas des especes quand ils suivent un genre.
MOTS_NON_ESPECE = {"a", "b", "c", "d", "g", "groupe", "du", "oraux", "coag", "coagulase", "neg", "negative"}

# Genre francise / abrege -> genre latin (pour les binomes hors terminologie).
GENRE_FRANCAIS: dict[str, str] = {
    "staphylocoque": "staphylococcus",
    "staph": "staphylococcus",
    "streptocoque": "streptococcus",
    "strepto": "streptococcus",
    "enterocoque": "enterococcus",
    "klebsielle": "klebsiella",
    "salmonelle": "salmonella",
    "morganelle": "morganella",
    "shigelle": "shigella",
}


def nettoyer(texte: str) -> str:
    """Forme de recherche : sans accents, sans article, initiale separee de l'espece."""
    m = sans_accents(texte)
    m = re.sub(r"^\[[^\]]*\]\s*", "", m)  # [Positif] SARM
    m = re.sub(r"^(?:l'|d'|un |une |le |la |les |des |du )+", "", m)
    m = re.sub(r"^([a-z])\.\s*", r"\1 ", m)  # e.coli / e. coli -> e coli
    m = re.sub(r"\.$", "", m)
    m = re.sub(r"\s*\([^)]*\)", "", m)  # 'S. aureus (SAMS)'
    m = re.sub(  # qualificatifs de sensibilite / resistance
        r"\s+(?:blse|sauvage|multi-?resistante?|meti[- ]?[sr]|"
        r"meth?icillin[eo]?-?\s*(?:sensible|resistante?)|"
        r"(?:sensible|resistante?) a la meth?icilline|"
        r"(?:sensible|resistante?) a l'oxacilline)\s*$",
        "",
        m,
    )
    m = re.sub(r"[\s.]+", " ", m).strip()
    return m


def _canonique_variante(groupe: str, variante: str) -> str | None:
    """Canonique d'une variante de terminologie, ou None si la forme n'est pas exploitable."""
    genre = GROUPE_VERS_GENRE.get(groupe, sans_accents(groupe))
    v = nettoyer(variante)
    if not v or "\\" in v or "…" in variante or "..." in variante:
        return None
    if v in ALIAS_MANUELS:
        return ALIAS_MANUELS[v]
    tokens = v.split()
    if len(tokens) == 1 or (len(tokens) == 2 and tokens[1] in MOTS_NON_ESPECE):
        return NON_CATEGORISE  # genre seul, ou genre + groupe (Strepto C)
    if len(tokens) == 2 and tokens[1].isalpha():
        espece = ESPECE_CORRIGEE.get(tokens[1], tokens[1])
        return f"{genre} {espece}"
    return None


@lru_cache(maxsize=1)
def construire_lexique() -> dict[str, str]:
    """mention nettoyee -> canonique, depuis terminologie.md + alias manuels."""
    lexique: dict[str, str] = {}
    if config.TERMINOLOGIE_MD.exists():
        for ligne in config.TERMINOLOGIE_MD.read_text(encoding="utf-8").splitlines()[1:]:
            cols = ligne.rstrip("\r").split("\t")
            if len(cols) < 2:
                continue
            groupe, variante = cols[0].strip(), cols[1].strip()
            if groupe in GROUPES_HORS_BACTERIES or not variante:
                continue
            if groupe in GROUPES_SANS_ESPECE:
                lexique.setdefault(nettoyer(variante), NON_CATEGORISE)
                continue
            canon = _canonique_variante(groupe, variante)
            if canon is not None:
                lexique.setdefault(nettoyer(variante), canon)
    else:
        logger.warning("Terminologie absente : {}", config.TERMINOLOGIE_MD)
    lexique.update(ALIAS_MANUELS)
    # Tout canonique est aussi son propre alias.
    for canon in list(lexique.values()):
        if canon != NON_CATEGORISE:
            lexique.setdefault(canon, canon)
    return lexique


@lru_cache(maxsize=1)
def especes_vers_genres() -> dict[str, set[str]]:
    """espece -> genres connus (pour resoudre 'k. pneumoniae' sans entree explicite)."""
    table: dict[str, set[str]] = {}
    for canon in set(construire_lexique().values()):
        if canon == NON_CATEGORISE:
            continue
        genre, espece = canon.split(" ", 1)
        table.setdefault(espece, set()).add(genre)
    return table


@lru_cache(maxsize=1)
def genres_connus() -> set[str]:
    return {g for genres in especes_vers_genres().values() for g in genres} | set(GENRE_FRANCAIS.values())


def normaliser_bacterie(texte: str | None) -> str | None:
    """Lexique + regles genre/espece. None si l'entree est vide ou inconnue."""
    if texte is None or not str(texte).strip():
        return None
    m = nettoyer(texte)
    lexique = construire_lexique()
    if m in lexique:
        return lexique[m]
    tokens = m.split()
    if len(tokens) != 2 or tokens[1] in MOTS_NON_ESPECE or not tokens[1].isalpha():
        return None
    premier, espece = tokens
    espece = ESPECE_CORRIGEE.get(espece, espece)
    # binome latin (ou genre francise) avec un genre connu
    genre = GENRE_FRANCAIS.get(premier, premier)
    if genre in genres_connus():
        return f"{genre} {espece}"
    # initiale + espece connue : 'k pneumoniae' -> klebsiella
    if len(premier) == 1:
        candidats = {g for g in especes_vers_genres().get(espece, set()) if g.startswith(premier)}
        if len(candidats) == 1:
            return f"{next(iter(candidats))} {espece}"
    return None


SEPARATEURS_BACTERIES = re.compile(r"\s+et\s+|\s*[,/+]\s*", re.IGNORECASE)
# Espece sans serovar : absorbee par un serovar du meme genre cite dans le meme episode.
ESPECES_MERES = {"salmonella enterica"}


def decouper_bacteries(texte: str | None) -> list[str]:
    """'E. coli et Klebsiella pneumoniae' -> les deux mentions ; le texte tel quel sinon.

    Le decoupage n'est retenu que si le texte entier est inconnu du lexique et chaque fragment connu
    ('cocci gram + en amas' reste entier).
    """
    if texte is None or not str(texte).strip():
        return []
    if normaliser_bacterie(texte) is None:
        fragments = [f.strip() for f in SEPARATEURS_BACTERIES.split(texte) if f.strip()]
        if len(fragments) > 1 and all(normaliser_bacterie(f) is not None for f in fragments):
            return fragments
    return [texte]


def reduire_especes(canoniques: Iterable[str | None]) -> list[str]:
    """Especes distinctes d'un episode, dans l'ordre : un groupe sans espece (BGN) s'efface devant une
    espece, 'salmonella enterica' devant un serovar ; plus d'une espece restante = polymicrobien."""
    especes = list(dict.fromkeys(c for c in canoniques if c))
    if any(e != NON_CATEGORISE for e in especes):
        especes = [e for e in especes if e != NON_CATEGORISE]
    genres = [e.split(" ", 1)[0] for e in especes]
    return [e for e, g in zip(especes, genres, strict=True) if e not in ESPECES_MERES or genres.count(g) == 1]


class ItemBacterieLLM(BaseModel):
    cle: str
    espece: str


class ReponseBacteriesLLM(BaseModel):
    items: list[ItemBacterieLLM]


def valider_espece(brut: str) -> str:
    """Reponse LLM -> canonique 'genre espece' ou NON_CATEGORISE."""
    v = sans_accents(brut)
    if re.fullmatch(r"[a-z]+ [a-z]+", v):
        return v
    return NON_CATEGORISE


class NormaliseurBacterie:
    """Cascade lexique -> cache TSV -> LLM (lots) -> non-categorise. Compte les sources."""

    def __init__(self, use_llm: bool) -> None:
        self.use_llm = use_llm
        self.chemin_cache = config.CACHE_BACTERIES
        self.cache = self._lire_cache()
        self.compteurs: dict[str, int] = {"lexique": 0, "tsv": 0, "llm": 0, "aucune": 0}
        self.appels_llm = 0
        self.non_categorises: dict[str, int] = {}

    def _lire_cache(self) -> dict[str, str]:
        cache: dict[str, str] = {}
        for chemin in (config.CACHE_REF_BACTERIES, self.chemin_cache):
            if not chemin.exists():
                continue
            for ligne in chemin.read_text(encoding="utf-8").splitlines():
                cols = ligne.rstrip("\r").split("\t")
                if len(cols) >= 2 and cols[0] != "mention":
                    cache[cols[0]] = cols[1]
        return cache

    def _ajouter_cache(self, mention: str, espece: str) -> None:
        self.cache[mention] = espece
        nouveau = not self.chemin_cache.exists()
        self.chemin_cache.parent.mkdir(parents=True, exist_ok=True)
        with self.chemin_cache.open("a", encoding="utf-8", newline="\n") as f:
            if nouveau:
                f.write("mention\tespece\n")
            f.write(f"{mention}\t{espece}\n")

    def _deterministe(self, mention: str) -> str | None:
        canon = normaliser_bacterie(mention)
        if canon is not None:
            self.compteurs["lexique"] += 1
            return canon
        cle = nettoyer(mention)
        if cle in self.cache:
            self.compteurs["tsv"] += 1
            return self.cache[cle]
        return None

    def _llm(self, mentions: list[str]) -> dict[str, str]:
        """mention nettoyee -> espece, pour un lot ; ecrit le cache."""
        resultats: dict[str, str] = {}
        for i in range(0, len(mentions), LOT_LLM):
            lot = mentions[i : i + LOT_LLM]
            lignes = "\n".join(f"{k}\t{m}" for k, m in enumerate(lot))
            prompt = (
                "Tu es microbiologiste. Chaque ligne ci-dessous contient un identifiant, une tabulation, "
                "puis une mention de micro-organisme extraite d'un compte rendu hospitalier francais.\n"
                "Pour chaque mention, donne le nom latin binomial de l'ESPECE en minuscules "
                "('genre espece', ex : 'escherichia coli', 'staphylococcus aureus'). "
                "Developpe les abreviations et noms usuels (SAMS -> staphylococcus aureus, "
                "pneumocoque -> streptococcus pneumoniae).\n"
                f"Reponds '{NON_CATEGORISE}' si la mention ne designe qu'un genre, un groupe "
                "(BGN, cocci Gram +), un marqueur de resistance (BLSE, ERV) ou n'est pas identifiable.\n"
                "Reponds avec un item par ligne, 'cle' = l'identifiant recopie tel quel.\n\n" + lignes
            )
            logger.debug("Prompt LLM bacteries ({} items) :\n{}", len(lot), prompt)
            self.appels_llm += 1
            try:
                brut = llm_client.appeler(prompt, ReponseBacteriesLLM)
                rep = ReponseBacteriesLLM(**json.loads(brut))
            except Exception as e:  # un lot rate ne doit pas arreter le traitement
                logger.warning("Reponse LLM bacteries invalide ({}) : lot ignore", e)
                continue
            par_cle = {it.cle.strip(): valider_espece(it.espece) for it in rep.items}
            for k, m in enumerate(lot):
                if str(k) in par_cle:
                    resultats[m] = par_cle[str(k)]
                    self._ajouter_cache(m, par_cle[str(k)])
        return resultats

    def normaliser_lot(self, textes: list[str | None]) -> list[str | None]:
        """Normalise une liste (un seul appel LLM par lot d'inconnues)."""
        sorties: list[str | None] = [None] * len(textes)
        restants: dict[str, list[int]] = {}
        for i, t in enumerate(textes):
            if t is None or not str(t).strip():
                continue
            canon = self._deterministe(t)
            if canon is not None:
                sorties[i] = canon
            else:
                restants.setdefault(nettoyer(t), []).append(i)
        trouves: dict[str, str] = self._llm(list(restants)) if restants and self.use_llm else {}
        for cle, idx in restants.items():
            if cle in trouves:
                self.compteurs["llm"] += len(idx)
            else:
                self.compteurs["aucune"] += len(idx)
            for i in idx:
                sorties[i] = trouves.get(cle, NON_CATEGORISE)
        for t, s in zip(textes, sorties, strict=True):
            if s == NON_CATEGORISE:
                self.non_categorises[str(t)] = self.non_categorises.get(str(t), 0) + 1
        return sorties

    def normaliser(self, texte: str | None) -> str | None:
        return self.normaliser_lot([texte])[0]
