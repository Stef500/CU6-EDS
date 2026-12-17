"""Episodes gold lus dans les CAS enrichis par cu6.gold.cas -> jsonl pour l'evaluation.

    uv run python -m cu6.gold.depuis_cas data/gold/parhaf/cas/DEV data/gold/parhaf/dev_episodes_cas.jsonl
    uv run cu6 --corpus parhaf evaluer --split dev --gold data/gold/parhaf/dev_episodes_cas.jsonl

Sert a evaluer contre un gold relu et corrige dans Inception : les episodes sont ceux des calques
EPISODE_n_GOLD, leurs mentions celles qui portent ELEMENT_EPISODE = n.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

from cu6.corpus import TYPE_CONCEPT
from cu6.extraction.fusion import TYPE_BACTERIE, TYPES_SITE
from cu6.gold.cas import PREFIXE_EPISODE, PRINCIPALE, SEP_ESPECES, TYPE_SOFA
from cu6.gold.episodes import LABEL_BACTERIEMIE

TYPE_GOLD = re.compile(rf"^{re.escape(PREFIXE_EPISODE)}(\d+)_GOLD$")
TRIPLET = re.compile(r"^\(bacteriemie: (.*?) \| bacteries \[(.*)\] \| site \[(.*)\]\)$", re.S)


def _origine(fs: dict[str, Any]) -> int:
    """Id du CONCEPT annote : celui d'origine pour une copie faite par ``cas.ajouter_episodes``."""
    return fs.get("COPIE_DE") or fs["%ID"]


def episodes(chemin: Path) -> list[dict[str, Any]]:
    """Une ligne par calque EPISODE_n_GOLD du CAS, au format de ``{split}_episodes.jsonl``."""
    fss = json.loads(chemin.read_text(encoding="utf-8"))["%FEATURE_STRUCTURES"]
    texte = next(fs["sofaString"] for fs in fss if fs["%TYPE"] == TYPE_SOFA)
    concepts = sorted((fs for fs in fss if fs["%TYPE"] == TYPE_CONCEPT), key=lambda fs: fs["begin"])
    lignes = []
    for gold in fss:
        if not (m := TYPE_GOLD.match(gold["%TYPE"])):
            continue
        n = int(m.group(1))
        if not (t := TRIPLET.match(gold["triplet_gold"])):
            raise ValueError(f"{chemin.stem} : triplet_gold illisible pour l'episode {n} : {gold['triplet_gold']!r}")
        bacteriemie, liste_bact, site_text = t.groups()
        membres = [(fs, texte[fs["begin"] : fs["end"]]) for fs in concepts if fs.get("ELEMENT_EPISODE") == n]
        retenues = [(fs, txt) for fs, txt in membres if fs.get("PRINCIPALE") == PRINCIPALE]
        site = next((r for r in retenues if r[0].get("LABEL") in TYPES_SITE), None)
        # ordre du triplet_gold (la principale en tete), a defaut celui du texte
        noms = [x.strip() for x in liste_bact.split(", ")]
        bacts = sorted(
            (r for r in retenues if r[0].get("LABEL") == TYPE_BACTERIE),
            key=lambda r: noms.index(r[1]) if r[1] in noms else len(noms),
        )
        especes: list[str | None] = gold["bacteries_espece"].split(SEP_ESPECES) if gold.get("bacteries_espece") else []
        especes += [None] * (len(bacts) - len(especes))
        bacteries = [
            {"id": _origine(fs), "text": txt, "begin": fs["begin"], "end": fs["end"], "espece": e}
            for (fs, txt), e in zip(bacts, especes, strict=False)
        ]
        lignes.append(
            {
                "report": chemin.stem,
                "episode_id": n,
                "mention_ids": [fs["%ID"] for fs, _ in membres if fs.get("LABEL") == LABEL_BACTERIEMIE],
                "bacteriemie_text": bacteriemie,
                "site_text": site[1] if site else (site_text.strip() or None),
                "site_id": _origine(site[0]) if site else None,
                "site_categorie": gold.get("site_categorie"),
                "justification": gold.get("justification", ""),
                "source": gold.get("source", "cas"),
                "bacteries": bacteries,
                "polymicrobien": gold.get("polymicrobien", len(bacteries) > 1),
            }
        )
    return sorted(lignes, key=lambda ligne: ligne["episode_id"])


def ecrire(dossier: Path, sortie: Path) -> int:
    """Ecrit les episodes de tous les CAS de ``dossier`` dans ``sortie`` ; renvoie leur nombre."""
    lignes = [ligne for chemin in sorted(dossier.glob("*.json")) for ligne in episodes(chemin)]
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_text("".join(json.dumps(ligne, ensure_ascii=False) + "\n" for ligne in lignes), encoding="utf-8")
    return len(lignes)


if __name__ == "__main__":
    print(ecrire(Path(sys.argv[1]), Path(sys.argv[2])), "episodes ecrits")
