"""Utilitaires de texte partages."""

from __future__ import annotations

import re
import unicodedata


def sans_accents(s: str) -> str:
    """Minuscules, sans accents, espaces normalises (matching robuste)."""
    s = unicodedata.normalize("NFD", str(s).lower())
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", s).strip()


def contexte(texte: str, debut: int, fin: int, marge: int = 60) -> str:
    """Fenetre de texte autour d'une mention, la mention etant encadree par {{ }}."""
    gauche = texte[max(0, debut - marge) : debut]
    droite = texte[fin : fin + marge]
    return " ".join(f"{gauche}{{{{{texte[debut:fin]}}}}}{droite}".split())


def reduire_texte(texte: str, offsets: list[tuple[int, int]], voisins: int = 1) -> str:
    """Texte reduit aux paragraphes contenant un des ``offsets``, plus ``voisins`` paragraphes de chaque cote.

    Les passages retires sont remplaces par ``[...]``.
    """
    paragraphes: list[tuple[int, int]] = []
    position = 0
    for separateur in re.finditer(r"\n\n+", texte):
        paragraphes.append((position, separateur.start()))
        position = separateur.end()
    paragraphes.append((position, len(texte)))

    gardes: set[int] = set()
    for k, (a, b) in enumerate(paragraphes):
        if any(a <= debut < b or a < fin <= b for debut, fin in offsets):
            gardes.update(range(max(0, k - voisins), min(len(paragraphes), k + voisins + 1)))

    morceaux: list[str] = []
    precedent = -1
    for k in sorted(gardes):
        if k != precedent + 1:
            morceaux.append("[...]")
        morceaux.append(texte[paragraphes[k][0] : paragraphes[k][1]])
        precedent = k
    if precedent != len(paragraphes) - 1:
        morceaux.append("[...]")
    return "\n\n".join(morceaux)
