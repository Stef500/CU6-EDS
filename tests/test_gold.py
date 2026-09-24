"""Tests du gold : cu6.gold (episodes, cas, generer) et cu6.normalisation.site."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from cu6 import config, llm_client
from cu6.corpus import COLONNES_RELATIONS, COLONNES_SPANS, TYPE_CONCEPT, TYPE_RELATION
from cu6.gold import cas as gc
from cu6.gold import episodes as eg
from cu6.gold.generer import categoriser_sites, generer_gold
from cu6.normalisation import site as ns
from cu6.texte import reduire_texte

DOC = "MALADIES-INFECTIEUSES-00562_CRH"


@pytest.fixture
def mini() -> tuple[pd.DataFrame, pd.DataFrame]:
    spans = pd.DataFrame(
        columns=list(COLONNES_SPANS),
        data=[
            ("D", 1, "CONCEPT", 10, 21, "bactériémie", "Bacteriemie", "Present"),
            ("D", 2, "CONCEPT", 25, 32, "E. coli", "Bacterie", "Present"),
            ("D", 3, "CONCEPT", 34, 45, "Klebsiella", "Bacterie", "Present"),
            ("D", 4, "CONCEPT", 50, 62, "pyélonéphrite", "Infection", "Present"),
            ("D", 5, "CONCEPT", 70, 81, "bactériémie", "Bacteriemie", "Absent"),
            ("D", 6, "CONCEPT", 90, 102, "hémocultures", "Bacteriemie", "Indetermine"),
            ("D", 7, "CONCEPT", 110, 120, "sepsis", "Bacteriemie", "Present"),
            ("AUTRE", 8, "CONCEPT", 0, 5, "x", "Bacteriemie", "Present"),
        ],
    )
    nan = float("nan")
    rels = pd.DataFrame(
        columns=list(COLONNES_RELATIONS),
        data=[
            ("D", 100, 25, 32, 2, "E. coli", 1, "bactériémie", "AgentPathogene", nan, nan),
            ("D", 101, 34, 45, 3, "Klebsiella", 1, "bactériémie", "AgentPathogene", nan, nan),
            ("D", 102, 0, 0, 4, "pyélonéphrite", 1, "bactériémie", nan, "SitePrimaire", nan),  # offsets faux
            ("D", 103, 50, 62, 4, "pyélonéphrite", 2, "E. coli", nan, nan, "Origine"),
            ("D", 104, 25, 32, 2, "E. coli", 5, "bactériémie", "AgentPathogene", nan, nan),  # cible Absent
        ],
    )
    return spans, rels


def test_construire_triplets_present_seulement(mini: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    spans, rels = mini
    triplets, niees = eg.construire_triplets("D", spans, rels)
    assert [t.bacteriemie_id for t in triplets] == [1, 7]  # tries par begin, Present seulement
    assert {n.id: n.negation for n in niees} == {5: "Absent", 6: "Indetermine"}


def test_construire_triplets_relations_et_offsets(mini: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    spans, rels = mini
    triplets, _ = eg.construire_triplets("D", spans, rels)
    t = triplets[0]
    assert [b.text for b in t.bacteries] == ["E. coli", "Klebsiella"]
    assert [s.text for s in t.sites] == ["pyélonéphrite"]
    assert (t.sites[0].begin, t.sites[0].end) == (50, 62)  # offsets du span, pas de la relation
    assert t.sites[0].label == "Infection"
    assert triplets[1].bacteries == [] and triplets[1].sites == []  # Origine ignoree, rien relie


def test_categoriser_lexique() -> None:
    assert ns.categoriser_lexique("d'origine pulmonaire") == ("respiratoire", "pulmonaire")
    assert ns.categoriser_lexique("ECBU") == ("urinaire", "ecbu")
    assert ns.categoriser_lexique("Érysipèle du membre") == ("peau-parties-molles", "erysipele")
    assert ns.categoriser_lexique("basale droite") is None


def test_peau_et_parties_molles_une_seule_categorie() -> None:
    assert "cutane" not in ns.CATEGORIES_SITE and "parties-molles" not in ns.CATEGORIES_SITE
    assert "peau-parties-molles" in ns.table_tsv().values()
    for mention in ("dermo-hypodermite", "abcès du psoas", "infection de plaie", "jambe", "fasciite"):
        assert ns.categoriser_lexique(mention)[0] == "peau-parties-molles", mention


def test_categoriseur_cascade() -> None:
    cat = ns.CategoriseurSite(use_llm=False, cache=config.CACHE_SITES_GOLD / "train.tsv")
    assert set(cat.tsv.values()) <= set(ns.CATEGORIES_SITE)
    # expression presente uniquement dans un TSV existant (pas dans le lexique)
    expr_tsv = next(k for k in cat.tsv if ns.categoriser_lexique(k) is None)
    sites = [
        eg.SiteNorm(1, "origine pulmonaire", 0, 1, "Site"),
        eg.SiteNorm(2, expr_tsv, 0, 1, "Site"),
        eg.SiteNorm(3, "basale droite", 0, 1, "Site"),
    ]
    t = eg.Triplet("D", 9, "bactériémie", 0, 1, "Present", [], sites)
    categoriser_sites(cat, "D", "texte", [t])
    assert (sites[0].categorie, sites[0].source) == ("respiratoire", "lexique")
    assert (sites[1].categorie, sites[1].source) == (cat.tsv[expr_tsv], "tsv")
    assert (sites[2].categorie, sites[2].source) == (ns.NON_CATEGORISE, "aucune")
    assert cat.compteurs == {"lexique": 1, "tsv": 1, "llm": 0, "aucune": 1}
    assert cat.appels_llm == 0
    assert t.site_categories_uniques == sorted({"respiratoire", cat.tsv[expr_tsv], ns.NON_CATEGORISE})


def test_categoriseur_lit_le_cache_par_cle(tmp_path: Path) -> None:
    cache = tmp_path / "sites.tsv"
    cache.write_text("cle\tmention\tcategorie\nD#3\tbasale droite\trespiratoire\n", encoding="utf-8")
    cat = ns.CategoriseurSite(use_llm=False, cache=cache)
    assert cat.categoriser_lot([("D#3", "basale droite", "ctx"), ("D#4", "basale droite", "ctx")]) == [
        ("respiratoire", "", "llm"),
        (ns.NON_CATEGORISE, "", "aucune"),
    ]


def test_categoriseur_lit_la_reference_sans_la_modifier(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reference = tmp_path / "reference.tsv"
    reference.write_text("cle\tmention\tcategorie\nD#3\tbasale droite\trespiratoire\n", encoding="utf-8")
    avant = reference.read_text(encoding="utf-8")
    monkeypatch.setattr(
        llm_client, "appeler", lambda *a, **k: json.dumps({"items": [{"cle": "0", "categorie": "peau-parties-molles"}]})
    )
    cat = ns.CategoriseurSite(use_llm=True, cache=tmp_path / "local.tsv", reference=reference)
    assert cat.categoriser_lot([("D#3", "basale droite", "ctx"), ("D#4", "zone inconnue", "ctx")]) == [
        ("respiratoire", "", "llm"),
        ("peau-parties-molles", "", "llm"),
    ]
    assert reference.read_text(encoding="utf-8") == avant
    assert "D#4" in (tmp_path / "local.tsv").read_text(encoding="utf-8")


def test_tsv_categorie_inconnue(tmp_path: Path) -> None:
    p = tmp_path / "bad.tsv"
    p.write_text("truc\tinconnue\n", encoding="utf-8")
    with pytest.raises(ValueError):
        ns.lire_tsv_categories(p)


def _triplets_fusion() -> list[eg.Triplet]:
    b1 = eg.Mention(2, "E. coli", 25, 32, "Bacterie")
    b2 = eg.Mention(12, "Escherichia coli", 125, 141, "Bacterie")
    s1 = eg.SiteNorm(4, "pyélonéphrite", 50, 62, "Infection", "urinaire", "nephr", "lexique")
    return [
        eg.Triplet("D", 1, "bactériémie", 10, 21, "Present", [b1], [s1]),
        eg.Triplet("D", 11, "hémocultures positives", 100, 122, "Present", [b2], []),
        eg.Triplet("D", 21, "sepsis", 200, 206, "Present", [], []),
    ]


def test_valider_fusion_ok() -> None:
    triplets = _triplets_fusion()
    data = {
        "episodes": [
            {
                "mentions": [1, 11],
                "bacterie": "escherichia coli",
                "site_primaire": "Pyélonéphrite",
                "justification": "meme germe",
            },
            {"mentions": [21], "bacterie": None, "site_primaire": None, "justification": "isole"},
        ]
    }
    eps = eg.valider_fusion("D", triplets, data)
    assert eps is not None and len(eps) == 2
    assert (eps[0].bacterie_id, eps[0].bacterie_text) == (12, "Escherichia coli")  # texte recopie du span
    assert (eps[0].site_id, eps[0].site_categorie) == (4, "urinaire")
    assert eps[0].bacteriemie_text == "bactériémie"  # premiere mention (begin=10)
    assert eps[0].mention_texts == ["bactériémie", "hémocultures positives"]
    assert eps[1].bacterie_id is None and eps[1].source == "llm" and eps[1].bacteriemie_text == "sepsis"
    assert [t.episode_id for t in triplets] == [1, 1, 2]


def test_valider_fusion_tolere_suffixe_categorie() -> None:
    triplets = _triplets_fusion()
    data = {
        "episodes": [
            {
                "mentions": [1, 11, 21],
                "bacterie": "'E. coli'",
                "site_primaire": "pyélonéphrite (urinaire)",
                "justification": "j",
            }
        ]
    }
    eps = eg.valider_fusion("D", triplets, data)
    assert eps is not None and (eps[0].bacterie_id, eps[0].site_id) == (2, 4)


def _ep(mentions: list[int], bacterie: str | None = None, site: str | None = None) -> dict[str, Any]:
    return {"mentions": mentions, "bacterie": bacterie, "site_primaire": site, "justification": "j"}


@pytest.mark.parametrize(
    "data",
    [
        {"episodes": [_ep([1, 11])]},  # 21 manquant
        {"episodes": [_ep([1, 11]), _ep([11, 21])]},  # 11 en double
        {"episodes": [_ep([1, 11, 21, 99])]},  # id inconnu
        {"episodes": [_ep([1, 11, 21], bacterie="Klebsiella")]},  # bacterie inventee
        {"episodes": [_ep([1, 11, 21], site="poumon")]},  # site invente
        {"episodes": [{"mentions": [1, 11, 21]}]},  # champs requis absents
        {"pas_le_bon_schema": 1},
    ],
)
def test_valider_fusion_rejet(data: dict[str, Any]) -> None:
    assert eg.valider_fusion("D", _triplets_fusion(), data) is None


def test_episodes_fallback() -> None:
    triplets = _triplets_fusion()
    eps = eg.episodes_fallback("D", triplets)
    assert [e.mention_ids for e in eps] == [[1], [11], [21]]
    assert all(e.source == "fallback" for e in eps)
    assert [t.episode_id for t in triplets] == [1, 2, 3]


def _triplets_polymicrobiens() -> list[eg.Triplet]:
    hermanii = eg.Mention(1601, "Escherichia hermanii", 30, 50, "Bacterie")
    faecalis = eg.Mention(1602, "E.faecalis", 54, 64, "Bacterie")
    faecalis_bis = eg.Mention(1630, "Enterococcus faecalis", 130, 151, "Bacterie")
    bgn = eg.Mention(1631, "BGN", 160, 163, "Bacterie")
    return [
        eg.Triplet("D", 1599, "hémocultures", 10, 22, "Present", [hermanii, faecalis], []),
        eg.Triplet("D", 1629, "hémocultures", 110, 122, "Present", [faecalis_bis, bgn], []),
    ]


def test_episode_polymicrobien_garde_une_bacterie_par_espece() -> None:
    ancien = {"episodes": [_ep([1599, 1629], bacterie="Escherichia hermanii")]}
    nouveau = {
        "episodes": [
            {
                "mentions": [1599, 1629],
                "bacteries": ["Escherichia hermanii", "E.faecalis"],
                "site_primaire": None,
                "justification": "j",
            }
        ]
    }
    eps_ancien = eg.valider_fusion("D", _triplets_polymicrobiens(), ancien)
    eps_nouveau = eg.valider_fusion("D", _triplets_polymicrobiens(), nouveau)
    assert eps_ancien is not None and eps_nouveau is not None
    assert eps_ancien[0].to_dict() == eps_nouveau[0].to_dict()  # cache d'avant ou fusion refaite : meme gold
    ep = eps_nouveau[0]
    assert (ep.bacterie_id, ep.bacterie_text) == (1601, "Escherichia hermanii")
    assert [(b["id"], b["espece"]) for b in ep.bacteries] == [
        (1601, "escherichia hermannii"),
        (1602, "enterococcus faecalis"),
    ]
    assert ep.polymicrobien and ep.to_dict()["polymicrobien"] is True


def test_variantes_d_ecriture_ne_font_pas_un_polymicrobien() -> None:
    eps = eg.valider_fusion("D", _triplets_fusion(), {"episodes": [_ep([1, 11, 21], bacterie="E. coli")]})
    assert eps is not None
    assert [b["text"] for b in eps[0].bacteries] == ["E. coli"] and not eps[0].polymicrobien


def test_valider_fusion_rejette_une_bacterie_inventee_dans_la_liste() -> None:
    data = {
        "episodes": [
            {
                "mentions": [1599, 1629],
                "bacteries": ["E.faecalis", "Klebsiella"],
                "site_primaire": None,
                "justification": "j",
            }
        ]
    }
    assert eg.valider_fusion("D", _triplets_polymicrobiens(), data) is None


def test_episodes_fallback_polymicrobien() -> None:
    eps = eg.episodes_fallback("D", _triplets_polymicrobiens())
    assert [b["text"] for b in eps[0].bacteries] == ["Escherichia hermanii", "E.faecalis"] and eps[0].polymicrobien
    assert [b["text"] for b in eps[1].bacteries] == ["Enterococcus faecalis"] and not eps[1].polymicrobien


def test_prompt_fusion_demande_toutes_les_bacteries() -> None:
    prompt = eg.prompt_fusion("texte", _triplets_polymicrobiens(), [])
    assert "'bacteries' = TOUTES" in prompt and "polymicrobienne" in prompt and "UNE bacterie" not in prompt


def test_fusionneur_cache_sans_reseau(monkeypatch: pytest.MonkeyPatch) -> None:
    """Un cache valide evite tout appel LLM ; un cache invalide -> fallback."""
    f = eg.FusionneurEpisodes("train", overwrite_cache=False)
    dossier = config.CACHE_FUSION / "train"
    dossier.mkdir(parents=True)
    (dossier / "D.json").write_text(
        json.dumps(
            {
                "model": llm_client.MODEL_NAME,
                "reponse": {
                    "episodes": [
                        {
                            "mentions": [1, 11, 21],
                            "bacterie": "E. coli",
                            "site_primaire": "pyélonéphrite",
                            "justification": "j",
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    eps = f.fusionner("D", "texte", _triplets_fusion(), [])
    assert len(eps) == 1 and eps[0].source == "llm" and f.hits_cache == 1 and f.appels_llm == 0
    # cache produit par un autre modele -> nouvel appel (ici en echec simule -> fallback)
    (dossier / "E.json").write_text(
        json.dumps({"model": "autre-modele", "reponse": {"episodes": []}}), encoding="utf-8"
    )

    def reseau_coupe(*args: object, **kwargs: object) -> str:
        raise RuntimeError("reseau coupe")

    monkeypatch.setattr(llm_client, "appeler", reseau_coupe)
    eps = f.fusionner("E", "texte", _triplets_fusion(), [])
    assert f.appels_llm == 1 and all(e.source == "fallback" for e in eps) and "E" in f.docs_fallback


def test_fusionneur_lit_la_reference_d_un_autre_modele() -> None:
    """La fusion versionnee (gpt-5) sert de gold meme si le modele courant differe ; elle n'est pas recopiee."""
    dossier = config.CACHE_REF_FUSION / "train"
    dossier.mkdir(parents=True)
    episode = {"mentions": [1, 11, 21], "bacterie": "E. coli", "site_primaire": "pyélonéphrite", "justification": "j"}
    (dossier / "D.json").write_text(
        json.dumps({"model": "gpt-5", "reponse": {"episodes": [episode]}}), encoding="utf-8"
    )
    f = eg.FusionneurEpisodes("train", overwrite_cache=False)
    eps = f.fusionner("D", "texte", _triplets_fusion(), [])
    assert len(eps) == 1 and eps[0].source == "llm" and f.hits_cache == 1 and f.appels_llm == 0
    assert not (config.CACHE_FUSION / "train").exists()


def test_reduire_texte_garde_les_paragraphes_annotes_et_leurs_voisins() -> None:
    texte = "\n\n".join(f"paragraphe {k}" for k in range(6))
    debut = texte.index("paragraphe 4")
    assert (
        reduire_texte(texte, [(debut, debut + 5)], voisins=1) == "[...]\n\nparagraphe 3\n\nparagraphe 4\n\nparagraphe 5"
    )
    assert reduire_texte(texte, [(0, 5)], voisins=0) == "paragraphe 0\n\n[...]"


def test_fusionneur_reduit_le_texte_si_le_contexte_depasse(monkeypatch: pytest.MonkeyPatch) -> None:
    prompts: list[str] = []
    episode = {"mentions": [1, 11, 21], "bacterie": "E. coli", "site_primaire": "pyélonéphrite", "justification": "j"}

    def appeler(prompt: str, schema: type) -> str:
        prompts.append(prompt)
        if len(prompts) == 1:
            raise llm_client.ContexteDepasse("prompt trop long")
        return json.dumps({"episodes": [episode]})

    monkeypatch.setattr(llm_client, "appeler", appeler)
    texte = "x" * 210 + "\n\nparagraphe hors sujet" * 5
    eps = eg.FusionneurEpisodes("train", overwrite_cache=False).fusionner("D", texte, _triplets_fusion(), [])
    assert len(eps) == 1 and eps[0].source == "llm"
    assert prompts[1].count("hors sujet") < prompts[0].count("hors sujet")


CAS_00562 = config.CAS_DIR / "TRAIN" / f"{DOC}.json"
PARQUET_TRAIN = config.PARHAF_DIR / "train"


def test_gold_produit_sans_export_inception(
    mini: tuple[pd.DataFrame, pd.DataFrame], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    spans, rels = mini
    docs = pd.DataFrame({"report": ["D"], "full_text": ["x" * 130]})
    monkeypatch.setattr("cu6.gold.generer.charger_tables", lambda split: (docs, spans, rels))
    monkeypatch.setattr(config, "CAS_DIR", tmp_path / "aucun_export")
    monkeypatch.setattr(config, "DATASET_DIR", tmp_path / "dataset")

    resume = generer_gold("dev", llm_sites=False, fusion=False)

    triplets = [json.loads(ligne) for ligne in (config.GOLD / "dev_triplets.jsonl").read_text("utf-8").splitlines()]
    assert [t["bacteriemie_id"] for t in triplets] == [1, 7]
    assert not config.CAS_GOLD.exists()
    assert (tmp_path / "dataset" / "dev" / "triplets.parquet").exists()
    assert "CAS Inception absents" in resume and "1 CR" in resume


integration = pytest.mark.skipif(
    not (CAS_00562.exists() and (PARQUET_TRAIN / "spans.parquet").exists()),
    reason="donnees locales absentes (config.CAS_DIR, config.PARHAF_DIR)",
)


@integration
def test_integration_00562(tmp_path: Path) -> None:
    cassis = pytest.importorskip("cassis")
    docs = pd.read_parquet(PARQUET_TRAIN / "document_metadata.parquet")
    spans = pd.read_parquet(PARQUET_TRAIN / "spans.parquet")
    rels = pd.read_parquet(PARQUET_TRAIN / "relations.parquet")
    full_text = docs.loc[docs.report == DOC, "full_text"].iloc[0]

    triplets, niees = eg.construire_triplets(DOC, spans, rels)
    assert [t.bacteriemie_id for t in triplets] == [1100, 1087, 1099, 1090, 1095, 1096]
    assert [(n.id, n.negation) for n in niees] == [(1094, "Absent")]
    par_id = {t.bacteriemie_id: t for t in triplets}
    assert [b.id for b in par_id[1087].bacteries] == [1088]
    assert [s.id for s in par_id[1087].sites] == [1086]
    assert par_id[1099].bacteries == [] and par_id[1099].sites == []

    categoriser_sites(
        ns.CategoriseurSite(use_llm=False, cache=config.CACHE_SITES_GOLD / "train.tsv"), DOC, full_text, triplets
    )
    assert (par_id[1087].sites[0].categorie, par_id[1087].sites[0].source) == ("respiratoire", "lexique")

    episodes = eg.episodes_fallback(DOC, triplets)
    out = tmp_path / "TRAIN" / f"{DOC}.json"
    gc.injecter(CAS_00562, full_text, triplets, episodes, out, fusion=True)

    with out.open(encoding="utf-8") as f:
        cas = cassis.load_cas_from_json(f)
    trip = sorted(cas.select(gc.TYPE_TRIPLET), key=lambda x: x.begin)
    assert len(trip) == 6
    t1087 = next(x for x in trip if x.bacteriemie.xmiID == 1087)
    assert t1087.get_covered_text() == "bactériémie"
    assert [b.xmiID for b in t1087.bacteries.elements] == [1088]
    assert t1087.sites_text == "pneumopathie franche lobaire aiguë droite"
    assert t1087.sites_categorie == "respiratoire"
    t1099 = next(x for x in trip if x.bacteriemie.xmiID == 1099)
    assert t1099.bacteries is None and t1099.sites is None and t1099.bacteries_text == ""
    eps = list(cas.select(gc.TYPE_EPISODE))
    assert len(eps) == 6 and all(e.source == "fallback" for e in eps)
    assert {e.bacteriemie_text for e in eps} >= {"SIRS d'origine infectieuse", "Hémocultures positives"}
    assert all(e.mentions_text == e.bacteriemie_text for e in eps)  # 1 mention par episode en fallback
    e1087 = next(e for e in eps if e.begin == t1087.begin)
    assert [b.xmiID for b in e1087.bacteries.elements] == [1088] and e1087.polymicrobien is False
    assert e1087.bacteries_text == e1087.bacterie_text and e1087.bacteries_espece
    # rien d'autre n'a change : memes CONCEPT/RELATIONS, meme texte
    orig = json.loads(CAS_00562.read_text(encoding="utf-8"))
    n_orig = sum(1 for fs in orig["%FEATURE_STRUCTURES"] if fs["%TYPE"] in (TYPE_CONCEPT, TYPE_RELATION))
    assert len(list(cas.select(TYPE_CONCEPT))) + len(list(cas.select(TYPE_RELATION))) == n_orig
    assert cas.sofa_string == full_text


@integration
def test_integration_mapping_errone(tmp_path: Path) -> None:
    pytest.importorskip("cassis")
    t = eg.Triplet(DOC, 1087, "bactériémie", 3350, 3361, "Present", [eg.Mention(9999, "x", 0, 1, "Bacterie")], [])
    docs = pd.read_parquet(PARQUET_TRAIN / "document_metadata.parquet")
    full_text = docs.loc[docs.report == DOC, "full_text"].iloc[0]
    with pytest.raises(gc.ErreurMapping):
        gc.injecter(CAS_00562, full_text, [t], [], tmp_path / "x.json", fusion=False)
    with pytest.raises(gc.ErreurMapping):
        gc.injecter(CAS_00562, "autre texte", [], [], tmp_path / "y.json", fusion=False)
