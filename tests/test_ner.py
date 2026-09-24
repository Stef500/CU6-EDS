"""Tests de cu6.extraction.ner sans modele : conversion des matches et segmenteur de phrases (spaCy blank)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import huggingface_hub
import pytest
import spacy
from huggingface_hub.errors import RepositoryNotFoundError

from cu6 import config
from cu6.extraction import fusion as rt
from cu6.extraction import ner


def match(type_slug: str, related: list[str], text: str, start: int, is_entity: bool = True) -> list[dict[str, Any]]:
    return [
        {
            "type": {type_slug},
            "related": list(related),
            "text": text,
            "start": start,
            "end": start + len(text),
            "is_entity": is_entity,
        }
    ]


def test_depuis_matches_entites_et_relations() -> None:
    """Structure de build_matches_from_doc : entites T*, relations R_* (noeuds), 'related' bidirectionnel
    puis clos transitivement sur la bacteriemie."""
    matches = {
        "T1": match("bacteriemie", ["R_3", "T2", "T3"], "bactériémie", 0),
        "T2": match("bacterie", ["R_3"], "E. coli", 20),
        "T3": match("site_primaire", ["R_4"], "pyélonéphrite", 40),
        "R_3": match("bacterie_et_bacteriemie", ["T2", "T1"], "E. coli - bactériémie", 0, is_entity=False),
        "R_4": match("site_et_bacterie", ["T3", "T2"], "pyélonéphrite - E. coli", 20, is_entity=False),
    }
    labels = {"T1": "Bacteriemie", "T2": "Bacterie", "T3": "Site_primaire"}
    entites, relations = ner.depuis_matches(matches, labels)
    assert [(e.id, e.type, e.begin, e.end, e.text) for e in entites] == [
        ("T1", "Bacteriemie", 0, 11, "bactériémie"),
        ("T2", "Bacterie", 20, 27, "E. coli"),
        ("T3", "Site_primaire", 40, 53, "pyélonéphrite"),
    ]
    # les noeuds R_* sont exclus des entites mais transmis tels quels dans les relations
    assert ("T1", "T2") in relations and ("T1", "T3") in relations
    assert not any(a.startswith("R_") for a, _ in relations)

    mentions = rt.extraire_mentions(entites, relations)
    assert len(mentions) == 1
    assert [b.id for b in mentions[0].bacteries] == ["T2"] and mentions[0].site.id == "T3"


def test_depuis_matches_entite_supprimee_par_les_regles() -> None:
    """Une entite retiree de matches_by_id par les regles custom ne doit pas reapparaitre."""
    matches = {"T1": match("bacteriemie", ["T9"], "bactériémie", 0)}
    labels = {"T1": "Bacteriemie", "T9": "Site_primaire"}
    entites, relations = ner.depuis_matches(matches, labels)
    assert [e.id for e in entites] == ["T1"]
    assert relations == [("T1", "T9")]  # ignoree en aval : T9 absent des entites


def test_depuis_matches_label_manquant_prend_le_slug() -> None:
    matches = {"T1": match("Bacteriemie", [], "bactériémie", 0)}
    entites, _ = ner.depuis_matches(matches, {})
    assert entites[0].type == "Bacteriemie"


NLP = spacy.blank("fr")


def phrases(texte: str) -> list[str]:
    doc = ner.segmenter_phrases(NLP(texte))
    return [s.text.strip() for s in doc.sents if s.text.strip()]


def sites_predits(texte: str, annotations: list[tuple[str, str]]) -> list[str | None]:
    """Sites des episodes predits pour un doc dont les entites sont posees a la main."""
    doc = ner.segmenter_phrases(spacy.blank("fr")(texte))
    doc.ents = [
        doc.char_span(texte.index(mention), texte.index(mention) + len(mention), label=label)
        for mention, label in annotations
    ]
    entites, relations = ner.depuis_matches(*ner.appliquer_regles(doc))
    lignes = rt.lignes_predictions("D", texte, rt.bornes_phrases(doc), entites, relations, ner.SYSTEME)
    return [ligne.get("site_text") for ligne in lignes]


TEXTE_SITE = "Bactériémie sur pyélonéphrite. Abcès hépatique secondaire."


@pytest.mark.parametrize("label", ["Site", "Site_primaire", "Infection"])
def test_site_de_la_phrase_relie_quel_que_soit_le_schema_du_modele(label: str) -> None:
    assert sites_predits(TEXTE_SITE, [("Bactériémie", "Bacteriemie"), ("pyélonéphrite", label)]) == ["pyélonéphrite"]


def test_site_secondaire_jamais_relie() -> None:
    assert sites_predits(TEXTE_SITE, [("Bactériémie", "Bacteriemie"), ("pyélonéphrite", "Site_secondaire")]) == [None]


def test_coupe_sur_point_suivi_de_majuscule() -> None:
    assert phrases("Sepsis à E. coli. Point de départ urinaire.") == ["Sepsis à E. coli.", "Point de départ urinaire."]


def test_coupe_sur_double_saut_de_ligne() -> None:
    assert phrases("Microbiologie\n\nHémocultures positives à E. coli") == [
        "Microbiologie",
        "Hémocultures positives à E. coli",
    ]


def test_coupe_sur_saut_de_ligne_simple_entre_items() -> None:
    texte = "- Hémocultures : 3 flacons positifs à Klebsiella pneumoniae\n- ECBU : stérile\n- Radiographie : foyer"
    assert phrases(texte) == [
        "- Hémocultures : 3 flacons positifs à Klebsiella pneumoniae",
        "- ECBU : stérile",
        "- Radiographie : foyer",
    ]


def test_pas_de_coupe_sur_point_suivi_de_minuscule() -> None:
    assert phrases("Hémocultures du 24/11 positives à E. coli sauvage.") == [
        "Hémocultures du 24/11 positives à E. coli sauvage."
    ]


def test_pas_de_coupe_sur_deux_points() -> None:
    """'Hémocultures : ... à E. coli' doit rester une phrase (lien bacteriemie -> bacterie)."""
    assert phrases("Hémocultures : 3 flacons sur 4 positifs à E. coli BLSE") == [
        "Hémocultures : 3 flacons sur 4 positifs à E. coli BLSE"
    ]


def test_entete_seule_sur_sa_ligne_est_une_phrase() -> None:
    assert phrases("Conclusion :\nbactériémie à E. coli sur pyélonéphrite") == [
        "Conclusion :",
        "bactériémie à E. coli sur pyélonéphrite",
    ]


def test_document_vide() -> None:
    assert phrases("") == []


def test_modele_local_prioritaire(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "RACINE", tmp_path)
    (tmp_path / "modeles" / "ner").mkdir(parents=True)
    assert ner.resoudre_modele("modeles/ner") == tmp_path / "modeles" / "ner"


def test_modele_par_defaut_absent_pris_sur_hugging_face(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "RACINE", tmp_path)
    demandes: list[tuple[str, str | None]] = []

    def faux_telechargement(repo_id: str, revision: str | None) -> str:
        demandes.append((repo_id, revision))
        return str(tmp_path / "cache_hf")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", faux_telechargement)
    assert ner.resoudre_modele(config.MODELE_NER_DEFAUT) == tmp_path / "cache_hf"
    assert demandes == [("Stef500/ner-parhaf-cu6", "v1")]


def test_chemin_local_inexistant_n_est_pas_un_depot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "RACINE", tmp_path)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **k: pytest.fail("aucun telechargement attendu"))
    with pytest.raises(FileNotFoundError, match="Modele introuvable"):
        ner.resoudre_modele("artifacts/autre/model-last")


def test_depot_prive_ou_absent_message_clair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "RACINE", tmp_path)

    def refus(repo_id: str, revision: str | None) -> str:
        raise RepositoryNotFoundError("401 Unauthorized")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", refus)
    with pytest.raises(FileNotFoundError, match="HF_TOKEN"):
        ner.resoudre_modele("quelquun/modele-prive")
