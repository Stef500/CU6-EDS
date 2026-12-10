"""CAS Inception enrichis (cu6.gold.cas) et relus (depuis_cas, corpus) : mini CAS, ni reseau ni modele.

Situation du CR PARHAF 00627 : une bacterie reliee a deux mentions de bacteriemie du meme episode.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from cu6 import corpus
from cu6.corpus import TYPE_CONCEPT, TYPE_RELATION
from cu6.gold import cas as gc
from cu6.gold import depuis_cas
from cu6.gold.episodes import Episode, Mention, SiteNorm, Triplet

TEXTE = "Bactériémie à SAMS sur PAC. HC à SAMS. Hémocultures à E. coli et K. pneumoniae."
STRING = "uima.cas.String"


def pos(fragment: str) -> tuple[int, int]:
    debut = TEXTE.index(fragment)
    return debut, debut + len(fragment)


# id -> (label, fragment)
CONCEPTS = {
    10: ("Bacteriemie", "Bactériémie"),
    11: ("Bacterie", "SAMS"),
    12: ("Site", "sur PAC"),
    13: ("Bacteriemie", "HC"),
    14: ("Bacteriemie", "Hémocultures"),
    15: ("Bacterie", "E. coli"),
    16: ("Bacterie", "K. pneumoniae"),
}
# (id, gouverneur, dependant, type de relation)
RELATIONS = [
    (20, 10, 11, "AgentPathogene"),
    (21, 10, 12, "SitePrimaire"),
    (22, 13, 11, "AgentPathogene"),
    (23, 14, 15, "AgentPathogene"),
    (24, 14, 16, "AgentPathogene"),
]


def mention(cid: int) -> Mention:
    label, fragment = CONCEPTS[cid]
    return Mention(cid, fragment, *pos(fragment), label)


def cas_inception() -> dict[str, Any]:
    """Export Inception minimal : CONCEPT, RELATIONS et definitions de calques."""
    concept = {
        "%NAME": TYPE_CONCEPT,
        "%SUPER_TYPE": "uima.tcas.Annotation",
        "LABEL": {"%NAME": "LABEL", "%RANGE": STRING},
        "NEGATION": {"%NAME": "NEGATION", "%RANGE": STRING},
    }
    relation = {
        "%NAME": TYPE_RELATION,
        "%SUPER_TYPE": "uima.tcas.Annotation",
        "Governor": {"%NAME": "Governor", "%RANGE": TYPE_CONCEPT},
        "Dependent": {"%NAME": "Dependent", "%RANGE": TYPE_CONCEPT},
        **{
            f: {"%NAME": f, "%RANGE": STRING}
            for f in ("RelationAgentPathogene", "RelationSitePrimaire", "RelationOrigine")
        },
    }
    fss: list[dict[str, Any]] = [
        {
            "%ID": 1,
            "%TYPE": gc.TYPE_SOFA,
            "sofaNum": 1,
            "sofaID": "_InitialView",
            "mimeType": "text",
            "sofaString": TEXTE,
        },
        {"%ID": 2, "%TYPE": gc.TYPE_LAYER_DEF, "name": TYPE_CONCEPT, "uiName": "CONCEPT"},
    ]
    for cid, (label, fragment) in CONCEPTS.items():
        debut, fin = pos(fragment)
        fss.append(
            {
                "%ID": cid,
                "%TYPE": TYPE_CONCEPT,
                "@sofa": 1,
                "begin": debut,
                "end": fin,
                "LABEL": label,
                "NEGATION": "Present",
            }
        )
    for rid, gov, dep, rel in RELATIONS:
        b, e = pos(CONCEPTS[dep][1])
        fss.append(
            {
                "%ID": rid,
                "%TYPE": TYPE_RELATION,
                "@sofa": 1,
                "begin": b,
                "end": e,
                "@Governor": gov,
                "@Dependent": dep,
                f"Relation{rel}": rel,
            }
        )
    return {
        "%TYPES": {TYPE_CONCEPT: concept, TYPE_RELATION: relation, **gc.TYPES_DEFINITIONS},
        "%FEATURE_STRUCTURES": fss,
        "%VIEWS": {"_InitialView": {"%SOFA": 1, "%MEMBERS": [fs["%ID"] for fs in fss[2:]]}},
    }


def triplets() -> list[Triplet]:
    b, e = pos("Bactériémie")
    pac = mention(12)
    t1 = Triplet(
        "CR",
        10,
        "Bactériémie",
        b,
        e,
        "Present",
        [mention(11)],
        [SiteNorm(pac.id, pac.text, pac.begin, pac.end, pac.label, categorie="dispositif")],
    )
    t2 = Triplet("CR", 13, "HC", *pos("HC"), "Present", [mention(11)], [])
    t3 = Triplet("CR", 14, "Hémocultures", *pos("Hémocultures"), "Present", [mention(15), mention(16)], [])
    return [t1, t2, t3]


def bact(cid: int, espece: str) -> dict[str, Any]:
    return {**mention(cid).to_dict(), "espece": espece}


EPISODES = [
    Episode(
        "CR",
        1,
        [10, 13],
        "Bactériémie",
        ["Bactériémie", "HC"],
        "SAMS",
        11,
        "sur PAC",
        12,
        "dispositif",
        "SAMS sur PAC",
        "llm",
        [bact(11, "staphylococcus aureus")],
    ),
    Episode(
        "CR",
        2,
        [14],
        "Hémocultures",
        ["Hémocultures"],
        "E. coli",
        15,
        None,
        None,
        None,
        "deux germes",
        "llm",
        [bact(15, "escherichia coli"), bact(16, "klebsiella pneumoniae")],
    ),
]


@pytest.fixture
def enrichi(tmp_path: Path) -> Path:
    entree = tmp_path / "entree" / "CR.json"
    entree.parent.mkdir()
    entree.write_text(json.dumps(cas_inception(), ensure_ascii=False), encoding="utf-8")
    sortie = tmp_path / "sortie" / "CR.json"
    gc.injecter(entree, TEXTE, triplets(), EPISODES, sortie, fusion=True)
    return sortie


def structures(chemin: Path) -> dict[int, dict[str, Any]]:
    return {fs["%ID"]: fs for fs in json.loads(chemin.read_text(encoding="utf-8"))["%FEATURE_STRUCTURES"]}


def test_copie_marquee_et_relation_redirigee(enrichi: Path) -> None:
    fss = structures(enrichi)
    (copie,) = [fs for fs in fss.values() if fs.get("COPIE_DE")]
    assert copie["COPIE_DE"] == 11 and (copie["begin"], copie["end"]) == (fss[11]["begin"], fss[11]["end"])
    assert (fss[11]["ELEMENT_EPISODE"], fss[11]["ELEMENT_TRIPLET"]) == (1, 1)
    assert (copie["ELEMENT_EPISODE"], copie["ELEMENT_TRIPLET"]) == (1, 2)
    assert fss[22]["@Dependent"] == copie["%ID"] and fss[20]["@Dependent"] == 11
    assert fss[11]["PRINCIPALE"] == gc.PRINCIPALE and "PRINCIPALE" not in copie


def test_calques_episode(enrichi: Path) -> None:
    fss = list(structures(enrichi).values())
    gold = {fs["%TYPE"]: fs for fs in fss if fs["%TYPE"].endswith("_GOLD")}
    g1, g2 = gold[f"{gc.PREFIXE_EPISODE}1_GOLD"], gold[f"{gc.PREFIXE_EPISODE}2_GOLD"]
    assert g1["triplet_gold"] == "(bacteriemie: Bactériémie | bacteries [SAMS] | site [sur PAC])"
    assert (g1["site_categorie"], g1["polymicrobien"]) == ("dispositif", False)
    assert g2["bacteries_espece"] == "escherichia coli | klebsiella pneumoniae" and g2["polymicrobien"] is True
    assert "site_categorie" not in g2
    triplets_ep1 = [fs["Triplet"] for fs in fss if fs["%TYPE"] == f"{gc.PREFIXE_EPISODE}1"]
    assert triplets_ep1 == [
        "(bacteriemie: Bactériémie | bacteries [SAMS] | site [sur PAC (dispositif)])",
        "(bacteriemie: HC | bacteries [SAMS] | site [])",
    ]


def test_cas_enrichi_lisible_par_cassis(enrichi: Path) -> None:
    cassis = pytest.importorskip("cassis")
    with enrichi.open(encoding="utf-8") as f:
        cas = cassis.load_cas_from_json(f)
    assert cas.sofa_string == TEXTE
    (g2,) = cas.select(f"{gc.PREFIXE_EPISODE}2_GOLD")
    assert g2.polymicrobien is True


def test_tables_depuis_cas_enrichi_sans_les_copies(enrichi: Path) -> None:
    pytest.importorskip("cassis")
    tables = corpus.tables_depuis_cas(enrichi.parent)
    assert sorted(tables["spans"]["span_id"]) == sorted(CONCEPTS)
    rel = tables["relations"].set_index("relation_id")
    assert rel.loc[22, "source_term_id"] == 11 and rel.loc[22, "source_text"] == "SAMS"


def test_depuis_cas_retrouve_les_episodes(enrichi: Path) -> None:
    e1, e2 = depuis_cas.episodes(enrichi)
    assert (e1["mention_ids"], e1["site_id"], e1["site_text"], e1["site_categorie"]) == (
        [10, 13],
        12,
        "sur PAC",
        "dispositif",
    )
    assert [(b["id"], b["espece"]) for b in e1["bacteries"]] == [(11, "staphylococcus aureus")]
    assert e2["site_id"] is None and e2["site_text"] is None and e2["polymicrobien"] is True
    assert [b["text"] for b in e2["bacteries"]] == ["E. coli", "K. pneumoniae"]


def test_cas_deja_enrichi_refuse(enrichi: Path, tmp_path: Path) -> None:
    with pytest.raises(gc.ErreurMapping, match="deja enrichi"):
        gc.injecter(enrichi, TEXTE, triplets(), EPISODES, tmp_path / "x.json", fusion=True)


def test_creer_sans_relations_avec_bacterie_partagee(tmp_path: Path) -> None:
    """BactHub : CAS cree depuis les spans, une bacterie partagee est copiee sans relation a rediriger."""
    spans = pd.DataFrame(
        [
            {
                "report": "CR",
                "span_id": cid,
                "begin": pos(fr)[0],
                "end": pos(fr)[1],
                "attribute_LABEL": label,
                "attribute_NEGATION": None,
            }
            for cid, (label, fr) in CONCEPTS.items()
        ]
    )
    sortie = tmp_path / "CR.json"
    gc.creer("CR", TEXTE, spans, triplets(), EPISODES, sortie, fusion=True)
    fss = structures(sortie)
    assert [fs["COPIE_DE"] for fs in fss.values() if fs.get("COPIE_DE")] == [11]
    assert [e["episode_id"] for e in depuis_cas.episodes(sortie)] == [1, 2]
    cassis = pytest.importorskip("cassis")
    with sortie.open(encoding="utf-8") as f:
        assert cassis.load_cas_from_json(f).sofa_string == TEXTE
