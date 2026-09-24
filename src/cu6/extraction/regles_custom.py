"""Regles du projet appliquees apres la recherche terminologique, communes aux regles et au NER.

Chaque regle recoit et renvoie ``(matches_by_id, matches_by_ent_types)``, les structures d'ezannot :
``matches_by_id[id]`` est une liste de matches (``type``, ``related``, ...), et
``matches_by_ent_types[slug]`` l'ensemble des ids de ce type.
"""

from __future__ import annotations

from typing import Any

from cu6.vendor.ezannot.toolbox import slugify

Matches = dict[str, list[dict[str, Any]]]
IdsParType = dict[str, set[str]]

SITE_ET_BACTERIEMIE = slugify("Site et bactériémie")
SITE_ET_BACTERIE = slugify("Site et bactérie")
DATE_ET_BACTERIEMIE = slugify("Date et bactériémie")
DATE_ET_BACTERIE = slugify("Date et bactérie")
INFECTION_ET_BACTERIEMIE = slugify("Infection et bactériémie")
INFECTION_ET_BACTERIE = slugify("Infection et bactérie")
BACTERIE = slugify("Bactérie")
BACTERIE_ET_BACTERIEMIE = slugify("Bactérie et bactériémie")
BACTERIEMIE = slugify("Bactériémie")
SITE = slugify("Site")
SITE_PRIMAIRE = slugify("Site primaire")
SITE_SECONDAIRE = slugify("Site secondaire")
SITE_PRIMAIRE_DIRECT = slugify("Site primaire direct")
SITE_PRIMAIRE_INDIRECT = slugify("Site primaire indirect")
SITE_SECONDAIRE_DIRECT = slugify("Site secondaire direct")
SITE_SECONDAIRE_INDIRECT = slugify("Site secondaire indirect")
DATE_HEMOCULTURE = slugify("Date hémoculture")
INFECTION = slugify("Infection")


def _types_bacteries_liees(matches_by_id: Matches, matches_by_ent_types: IdsParType) -> set[str]:
    """Types des bacteries liees a une bacteriemie quelque part dans le document."""
    toutes_bacteries = matches_by_ent_types.get(BACTERIE, set())
    types: set[str] = set()
    for candidat in matches_by_ent_types[BACTERIE_ET_BACTERIEMIE]:
        if candidat in matches_by_id:
            for rel in matches_by_id[candidat][0]["related"]:
                if rel in matches_by_id and rel in toutes_bacteries:
                    types.update(matches_by_id[rel][0]["type"])
    return types


def _retirer_non_retenus(matches_by_id: Matches, candidats: set[str], retenus: set[str]) -> None:
    for c in candidats:
        if c not in retenus and c in matches_by_id:
            del matches_by_id[c]


def get_site(matches_by_id: Matches, matches_by_ent_types: IdsParType) -> tuple[Matches, IdsParType]:
    """Retient un site primaire ou secondaire si

    1. un terme Bacteriemie est dans la meme phrase, OU
    2. un terme Bacterie est dans la meme phrase, et une bacterie de meme type est liee ailleurs
       dans le document a un terme Bacteriemie.
    """
    kept_sites: set[str] = set()
    candidates = matches_by_ent_types.get(SITE, set())

    for site_bacteriemie in matches_by_ent_types.get(SITE_ET_BACTERIEMIE, set()):
        if site_bacteriemie in matches_by_id:
            match = matches_by_id[site_bacteriemie][0]
            for rel in match["related"]:
                if rel in candidates and rel in matches_by_id:
                    m = matches_by_id[rel][0]
                    if SITE_PRIMAIRE in m["type"]:
                        m["type"] = {SITE_PRIMAIRE_DIRECT}
                    elif SITE_SECONDAIRE in m["type"]:
                        m["type"] = {SITE_SECONDAIRE_DIRECT}
                    else:
                        raise ValueError()
                    matches_by_id[rel] = [m]
                    kept_sites.add(rel)

    if BACTERIE_ET_BACTERIEMIE in matches_by_ent_types:
        bact_types = _types_bacteries_liees(matches_by_id, matches_by_ent_types)
        for site_bacterie in matches_by_ent_types.get(SITE_ET_BACTERIE, set()):
            if site_bacterie in matches_by_id:
                related_sites: set[str] = set()
                related_bact: set[str] = set()
                for rel in matches_by_id[site_bacterie][0]["related"]:
                    if rel in matches_by_id:
                        match_lie = matches_by_id[rel][0]
                        for t in match_lie["type"]:
                            if t in bact_types:
                                related_bact.add(rel)
                            if t == SITE_PRIMAIRE:
                                match_lie["type"] = {SITE_PRIMAIRE_INDIRECT}
                                related_sites.add(rel)
                            elif t == SITE_SECONDAIRE:
                                match_lie["type"] = {SITE_SECONDAIRE_INDIRECT}
                                related_sites.add(rel)
                if len(related_sites) > 0 and len(related_bact) > 0:
                    kept_sites.update(related_sites)

    _retirer_non_retenus(matches_by_id, candidates, kept_sites)
    return matches_by_id, matches_by_ent_types


def get_infection(matches_by_id: Matches, matches_by_ent_types: IdsParType) -> tuple[Matches, IdsParType]:
    """Retient une infection aux memes conditions que ``get_site``."""
    kept_infections: set[str] = set()
    candidates = matches_by_ent_types.get(INFECTION, set())

    for infection_bacteriemie in matches_by_ent_types.get(INFECTION_ET_BACTERIEMIE, set()):
        if infection_bacteriemie in matches_by_id:
            match = matches_by_id[infection_bacteriemie][0]
            for rel in match["related"]:
                if rel in candidates and rel in matches_by_id:
                    m = matches_by_id[rel][0]
                    if INFECTION in m["type"]:
                        m["type"] = {INFECTION}
                    else:
                        raise ValueError()
                    matches_by_id[rel] = [m]
                    kept_infections.add(rel)

    if BACTERIE_ET_BACTERIEMIE in matches_by_ent_types:
        bact_types = _types_bacteries_liees(matches_by_id, matches_by_ent_types)
        for infection_bacterie in matches_by_ent_types.get(INFECTION_ET_BACTERIE, set()):
            if infection_bacterie in matches_by_id:
                related_infections: set[str] = set()
                related_bact: set[str] = set()
                for rel in matches_by_id[infection_bacterie][0]["related"]:
                    if rel in matches_by_id:
                        match_lie = matches_by_id[rel][0]
                        for t in match_lie["type"]:
                            if t in bact_types:
                                related_bact.add(rel)
                            if t == INFECTION:
                                match_lie["type"] = {INFECTION}
                                related_infections.add(rel)
                if len(related_infections) > 0 and len(related_bact) > 0:
                    kept_infections.update(related_infections)

    _retirer_non_retenus(matches_by_id, candidates, kept_infections)
    return matches_by_id, matches_by_ent_types


def get_date_hemoculture(matches_by_id: Matches, matches_by_ent_types: IdsParType) -> tuple[Matches, IdsParType]:
    """Retient une date d'hemoculture aux memes conditions que ``get_site``."""
    kept_dates: set[str] = set()
    candidates = matches_by_ent_types.get(DATE_HEMOCULTURE, set())

    for date_bacteriemie in matches_by_ent_types.get(DATE_ET_BACTERIEMIE, set()):
        if date_bacteriemie in matches_by_id:
            match = matches_by_id[date_bacteriemie][0]
            for rel in match["related"]:
                if rel in matches_by_id:
                    for date_id in matches_by_id[rel][0]["related"]:
                        if date_id in candidates:
                            kept_dates.add(date_id)

    if BACTERIE_ET_BACTERIEMIE in matches_by_ent_types:
        bact_types = _types_bacteries_liees(matches_by_id, matches_by_ent_types)
        for date_bacterie in matches_by_ent_types.get(DATE_ET_BACTERIE, set()):
            if date_bacterie in matches_by_id:
                related_dates: set[str] = set()
                related_bact: set[str] = set()
                for rel in matches_by_id[date_bacterie][0]["related"]:
                    if rel in matches_by_id:
                        match_lie = matches_by_id[rel][0]
                        for t in match_lie["type"]:
                            if t in bact_types:
                                related_bact.add(rel)
                            if t == DATE_HEMOCULTURE:
                                match_lie["type"] = {DATE_HEMOCULTURE}
                                related_dates.add(rel)
                if len(related_dates) > 0 and len(related_bact) > 0:
                    kept_dates.update(related_dates)

    _retirer_non_retenus(matches_by_id, candidates, kept_dates)
    return matches_by_id, matches_by_ent_types


def transitive_closure(matches_by_id: Matches, matches_by_ent_types: IdsParType) -> tuple[Matches, IdsParType]:
    """Relie directement chaque bacteriemie a tout ce qu'elle atteint par un chemin de relations."""
    bacteriemies = [i for i in matches_by_ent_types.get(BACTERIEMIE, set()) if i in matches_by_id]

    for bacteriemie in bacteriemies:
        to_parse = {bacteriemie}
        visited: set[str] = set()

        while len(to_parse) > 0:
            elem_id = to_parse.pop()
            for match in matches_by_id[elem_id]:
                for rel in match["related"]:
                    if (
                        rel not in visited
                        and rel in matches_by_id
                        and rel != bacteriemie
                        and match["type"] != BACTERIEMIE
                    ):
                        visited.add(rel)
                        to_parse.add(rel)

        for match in matches_by_id[bacteriemie]:
            match["related"] = list(visited)
    return matches_by_id, matches_by_ent_types
