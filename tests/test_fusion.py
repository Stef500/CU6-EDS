"""Tests de cu6.extraction.fusion (logique pure, sans ezannot ni reseau)."""

from __future__ import annotations

from cu6 import config
from cu6.corpus import lire_jsonl
from cu6.extraction import fusion as rt


def ent(ident: str, type_: str, begin: int, text: str) -> rt.Entite:
    return rt.Entite(id=ident, type=type_, begin=begin, end=begin + len(text), text=text)


def test_mention_avec_bacterie_et_site() -> None:
    entites = [
        ent("b1", "Bacteriemie", 0, "bactériémie"),
        ent("g1", "Bacterie", 20, "Escherichia coli"),
        ent("s1", "Site_primaire", 40, "point d'appel urinaire"),
    ]
    mentions = rt.extraire_mentions(entites, [("b1", "g1"), ("b1", "s1")])
    assert len(mentions) == 1
    assert mentions[0].bacteriemie.id == "b1"
    assert [b.text for b in mentions[0].bacteries] == ["Escherichia coli"]
    assert mentions[0].site.text == "point d'appel urinaire"


def test_polymicrobien_donne_une_mention_a_plusieurs_bacteries() -> None:
    entites = [
        ent("b1", "Bacteriemie", 0, "bactériémie"),
        ent("g1", "Bacterie", 20, "E. coli"),
        ent("g2", "Bacterie", 30, "Klebsiella pneumoniae"),
        ent("s1", "Infection", 60, "pyélonéphrite"),
    ]
    mentions = rt.extraire_mentions(entites, [("b1", "g1"), ("b1", "g2"), ("b1", "s1")])
    assert len(mentions) == 1
    assert [b.id for b in mentions[0].bacteries] == ["g1", "g2"]
    assert mentions[0].site.id == "s1"


def test_infection_vaut_site_et_site_secondaire_ignore() -> None:
    entites = [
        ent("b1", "Bacteriemie", 0, "bactériémie"),
        ent("s2", "Site_secondaire", 20, "spondylodiscite"),
        ent("i1", "Infection", 40, "pneumonie"),
    ]
    mentions = rt.extraire_mentions(entites, [("b1", "s2"), ("b1", "i1")])
    assert len(mentions) == 1
    assert mentions[0].site.id == "i1"


def test_label_site_parhaf_vaut_site() -> None:
    entites = [ent("b1", "Bacteriemie", 0, "bactériémie"), ent("s1", "Site", 20, "point d'appel urinaire")]
    assert rt.extraire_mentions(entites, [("b1", "s1")])[0].site.id == "s1"


def test_bacteriemie_sans_lien_donne_mention_orpheline() -> None:
    entites = [ent("b1", "Bacteriemie", 0, "hémocultures positives"), ent("t1", "Traitement", 30, "amoxicilline")]
    mentions = rt.extraire_mentions(entites, [("b1", "t1")])
    assert len(mentions) == 1
    assert mentions[0].bacteries == [] and mentions[0].site is None


def test_span_bacterie_imbrique_est_ignore() -> None:
    """ezannot emet 'Streptococcus' et 'Streptococcus pneumoniae' sur le meme texte : garder le plus long."""
    entites = [
        ent("b1", "Bacteriemie", 0, "bactériémie"),
        ent("g1", "Bacterie", 20, "Streptococcus"),
        ent("g2", "Bacterie", 20, "Streptococcus pneumoniae"),
        ent("s1", "Infection", 60, "pneumopathie"),
        ent("s2", "Infection", 60, "pneumopathie d'inhalation"),
    ]
    mentions = rt.extraire_mentions(entites, [("b1", "g1"), ("b1", "g2"), ("b1", "s1"), ("b1", "s2")])
    assert len(mentions) == 1
    assert [b.id for b in mentions[0].bacteries] == ["g2"]
    assert mentions[0].site.id == "s2"


def test_relation_inverse_est_aussi_suivie() -> None:
    """ezannot peut emettre la relation depuis la bacterie vers la bacteriemie."""
    entites = [ent("b1", "Bacteriemie", 0, "bactériémie"), ent("g1", "Bacterie", 20, "E. coli")]
    mentions = rt.extraire_mentions(entites, [("g1", "b1")])
    assert [b.id for b in mentions[0].bacteries] == ["g1"]


def test_cle_site_par_lexique() -> None:
    assert rt.cle_site("pyélonéphrite aiguë") == "urinaire"
    assert rt.cle_site("infection urinaire masculine") == "urinaire"


def test_cle_site_inconnue_est_none() -> None:
    assert rt.cle_site("zzz inconnu") is None
    assert rt.cle_site(None) is None


def test_cle_bacterie_espece_canonique() -> None:
    assert rt.cle_bacterie("E. coli") == rt.cle_bacterie("Escherichia coli") == "escherichia coli"
    assert rt.cle_bacterie(None) is None


def test_cle_bacterie_groupe_sans_espece_est_none() -> None:
    """'BGN' est un groupe (bacille Gram negatif), pas une espece : pas de cle de fusion."""
    assert rt.cle_bacterie("BGN") is None


def test_cle_site_lexique_complements_dev() -> None:
    assert rt.cle_site("point de départ anal") == "digestif"
    assert rt.cle_site("Tuberculose") == "respiratoire"
    assert rt.cle_site("endocarditique") == "cardiaque"
    assert rt.cle_site("analyse") is None  # 'anal' en mot entier seulement


def mention(bid: str, begin: int, *bacts: str | None, site: str | None = None) -> rt.MentionTriplet:
    return rt.MentionTriplet(
        bacteriemie=ent(bid, "Bacteriemie", begin, "bactériémie"),
        bacteries=[ent(f"g{bid}{k}", "Bacterie", begin + 20 + k, b) for k, b in enumerate(bacts) if b],
        site=ent(f"s{bid}", "Site_primaire", begin + 50, site) if site else None,
    )


def test_fusion_par_categorie_de_site() -> None:
    eps = rt.fusionner(
        [mention("b1", 0, "E. coli", site="pyélonéphrite"), mention("b2", 100, None, site="infection urinaire")]
    )
    assert len(eps) == 1
    assert eps[0].site.text == "pyélonéphrite"
    assert eps[0].bacterie.text == "E. coli"
    assert [m.bacteriemie.id for m in eps[0].mentions] == ["b1", "b2"]


def test_sites_de_categories_differentes_restent_separes() -> None:
    eps = rt.fusionner(
        [mention("b1", 0, "E. coli", site="pyélonéphrite"), mention("b2", 100, "E. coli", site="pneumonie")]
    )
    assert len(eps) == 2


def test_fusion_fallback_par_espece_sans_site() -> None:
    eps = rt.fusionner([mention("b1", 0, "E. coli"), mention("b2", 100, "Escherichia coli")])
    assert len(eps) == 1
    assert eps[0].bacterie.text == "E. coli"


def test_mention_sans_site_rejoint_episode_de_meme_espece() -> None:
    """Une mention sans site mais de meme espece qu'un episode avec site le rejoint."""
    eps = rt.fusionner([mention("b1", 0, "E. coli", site="pyélonéphrite"), mention("b2", 100, "Escherichia coli")])
    assert len(eps) == 1
    assert eps[0].site.text == "pyélonéphrite"


def test_mention_avec_site_rejoint_episode_sans_site_de_meme_espece() -> None:
    """Cas frequent : 'hémocultures ... E. coli' (sans site) precede 'bactériémie ... pyélonéphrite'."""
    eps = rt.fusionner([mention("b1", 0, "E.coli"), mention("b2", 100, "E. coli", site="pyélonéphrite")])
    assert len(eps) == 1
    assert eps[0].site.text == "pyélonéphrite"
    assert eps[0].mentions[0].bacteriemie.id == "b1"


def test_groupe_site_scinde_par_espece() -> None:
    eps = rt.fusionner(
        [
            mention("b1", 0, "E. coli", site="pyélonéphrite"),
            mention("b2", 100, "Klebsiella pneumoniae", site="infection urinaire"),
        ]
    )
    assert len(eps) == 2
    assert {e.bacterie.text for e in eps} == {"E. coli", "Klebsiella pneumoniae"}


def test_espece_inconnue_ne_fusionne_pas() -> None:
    eps = rt.fusionner([mention("b1", 0, "germe bizarre"), mention("b2", 100, "germe bizarre")])
    assert len(eps) == 2


def test_orphelins_donnent_un_seul_episode() -> None:
    eps = rt.fusionner([mention("b1", 0), mention("b2", 100), mention("b3", 200)])
    assert len(eps) == 1
    assert eps[0].bacterie is None and eps[0].site is None
    assert len(eps[0].mentions) == 3


def test_groupe_bgn_rejoint_l_episode_de_son_site_ou_est_abandonne() -> None:
    """'BGN' (identifie plus tard comme E. coli) ne fait pas un episode a part."""
    eps = rt.fusionner(
        [
            mention("b1", 0, "BGN", site="point de départ digestif"),
            mention("b2", 100, "E.coli", site="translocation digestive"),
        ]
    )
    assert len(eps) == 1
    assert eps[0].bacterie.text == "E.coli"
    eps = rt.fusionner([mention("b1", 0, "BGN"), mention("b2", 100, "E.coli", site="translocation digestive")])
    assert len(eps) == 1


def test_episode_espece_sans_site_et_episode_site_sans_espece_se_rejoignent() -> None:
    """dev 00639 : 'Hémocultures ... Enterobacter aerogenes' (sans site), puis 'septicémie à BGN ...
    point de départ anal' (site sans espece), puis 'E. aerogenes' + anal : un seul episode."""
    eps = rt.fusionner(
        [
            mention("b1", 0, "Enterobacter aerogenes"),
            mention("b2", 100, "BGN", site="point de départ anal"),
            mention("b3", 200, "E. aerogenes", site="point de départ anal"),
        ]
    )
    assert len(eps) == 1
    assert [b.text for b in eps[0].bacteries] == ["Enterobacter aerogenes"]
    assert eps[0].site.text == "point de départ anal"
    assert [m.bacteriemie.id for m in eps[0].mentions] == ["b1", "b2", "b3"]


def test_polymicrobien_une_mention_a_deux_especes_fait_un_episode() -> None:
    """dev 00639 : 'Septicémie à Enterobacter aerogenes et Bacteroides fragilis à point de départ digestif'."""
    eps = rt.fusionner(
        [
            mention("b1", 0, "Enterobacter aerogenes"),
            mention("b2", 100, "E. aerogenes", "BGN", "Bacteroides fragilis", site="point de départ digestif"),
            mention("b3", 200, "Bacteroides fragilis"),
        ]
    )
    assert len(eps) == 1
    assert [b.text for b in eps[0].bacteries] == ["Enterobacter aerogenes", "Bacteroides fragilis"]
    assert [m.bacteriemie.id for m in eps[0].mentions] == ["b1", "b2", "b3"]


def test_polymicrobien_reunit_les_episodes_ouverts_par_espece() -> None:
    eps = rt.fusionner(
        [
            mention("b1", 0, "E. coli"),
            mention("b2", 100, "Klebsiella pneumoniae"),
            mention("b3", 200, "E. coli", "K. pneumoniae"),
        ]
    )
    assert len(eps) == 1
    assert [b.text for b in eps[0].bacteries] == ["E. coli", "Klebsiella pneumoniae"]


def test_orphelin_abandonne_si_un_episode_documente_existe() -> None:
    """'Hémocultures, ECBU prélevés' seul sur sa ligne ne fait pas un second episode."""
    eps = rt.fusionner([mention("b1", 0), mention("b2", 100, "E. coli", site="pyélonéphrite")])
    assert len(eps) == 1
    assert eps[0].bacterie.text == "E. coli"


def test_orphelin_garde_si_l_episode_documente_n_a_qu_une_espece_inconnue() -> None:
    """Un episode avec bacterie non normalisable reste 'documente' : l'orphelin est abandonne aussi."""
    eps = rt.fusionner([mention("b1", 0), mention("b2", 100, "germe bizarre")])
    assert len(eps) == 1
    assert eps[0].bacterie.text == "germe bizarre"


def test_episode_garde_la_premiere_mention_comme_ancre() -> None:
    eps = rt.fusionner(
        [mention("b2", 100, "E. coli", site="pyélonéphrite"), mention("b1", 0, None, site="infection urinaire")]
    )
    assert eps[0].mentions[0].bacteriemie.id == "b1"
    assert eps[0].bacterie.text == "E. coli"


TEXTE = "Bactériémie à E. coli. Point de départ urinaire sur pyélonéphrite. Bonne évolution."
PHRASES = [(0, 22), (23, 66), (67, len(TEXTE))]


def test_phrase_contenant() -> None:
    assert rt.phrase_contenant(TEXTE, PHRASES, 23) == "Point de départ urinaire sur pyélonéphrite."
    assert rt.phrase_contenant(TEXTE, PHRASES, 999) == ""


def test_lignes_predictions_contrat() -> None:
    entites = [
        ent("b1", "Bacteriemie", 0, "Bactériémie"),
        ent("g1", "Bacterie", 14, "E. coli"),
        ent("s1", "Site_primaire", 52, "pyélonéphrite"),
    ]
    lignes = rt.lignes_predictions("DOC", TEXTE, PHRASES, entites, [("b1", "g1"), ("b1", "s1")], "regles")
    assert lignes == [
        {
            "report": "DOC",
            "index": 0,
            "bacteriemie": "Bactériémie",
            "bacterie_text": "E. coli",
            "bacteries_text": ["E. coli"],
            "site_text": "pyélonéphrite",
            "evidence": "Bactériémie à E. coli.",
            "begin": 0,
            "end": 11,
            "model": "regles",
            "mention_ids": ["b1"],
        }
    ]


def test_lignes_predictions_document_vide() -> None:
    assert rt.lignes_predictions("DOC", TEXTE, PHRASES, [], [], "regles") == [
        {"report": "DOC", "vide": True, "model": "regles"}
    ]


def test_lignes_predictions_systeme_parametrable() -> None:
    entites = [rt.Entite("T1", "Bacteriemie", 0, 11, "bactériémie")]
    lignes = rt.lignes_predictions("DOC", "bactériémie.", [(0, 12)], entites, [], "ner")
    assert lignes[0]["model"] == "ner"
    assert rt.lignes_predictions("DOC", "x", [(0, 1)], [], [], "ner") == [
        {"report": "DOC", "vide": True, "model": "ner"}
    ]


def test_ecrire_predictions() -> None:
    lignes = [{"report": "A", "index": 0, "bacteriemie": "bactériémie"}, {"report": "B", "vide": True}]
    erreurs = [{"report": "C", "error": "boom"}]
    chemin = rt.ecrire_predictions("dev", "regles", lignes, erreurs)
    assert chemin == config.SORTIES / "dev_predictions_regles.jsonl"
    assert lire_jsonl(chemin) == lignes
    assert lire_jsonl(config.SORTIES / "dev_predictions_regles_erreurs.jsonl") == erreurs
