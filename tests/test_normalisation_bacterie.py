"""Tests de cu6.normalisation.bacterie (aucun appel reseau)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from cu6 import config, llm_client
from cu6.normalisation import bacterie as nb

GAZETTEER = Path(__file__).resolve().parent / "donnees" / "gazetteer.txt"


@pytest.mark.parametrize(
    "texte, attendu",
    [
        (None, None),
        ("", None),
        ("Escherichia coli", "escherichia coli"),
        ("E.coli", "escherichia coli"),
        ("E. coli", "escherichia coli"),
        ("E coli", "escherichia coli"),
        ("l'E. coli", "escherichia coli"),
        ("d'Escherichia coli", "escherichia coli"),
        ("SAMS", "staphylococcus aureus"),
        ("MSSA", "staphylococcus aureus"),
        ("SARM", "staphylococcus aureus"),
        ("[Positif] SARM", "staphylococcus aureus"),
        ("Staphylocoque doré", "staphylococcus aureus"),
        ("staphylocoque aureus", "staphylococcus aureus"),
        ("S. aureus", "staphylococcus aureus"),
        ("pneumocoque", "streptococcus pneumoniae"),
        ("Pneumocoque", "streptococcus pneumoniae"),
        ("pneumococcique", "streptococcus pneumoniae"),
        ("S.pneumoniae", "streptococcus pneumoniae"),
        ("Streptococcus pneumoniae", "streptococcus pneumoniae"),
        ("K. pneumoniae", "klebsiella pneumoniae"),
        ("Klebsielle pneumoniae", "klebsiella pneumoniae"),
        ("M. pneumoniae", "mycoplasma pneumoniae"),
        ("P. aeruginosa", "pseudomonas aeruginosa"),
        ("Pyocyanique", "pseudomonas aeruginosa"),
        ("S. epidermidis", "staphylococcus epidermidis"),
        ("Staph épi", "staphylococcus epidermidis"),
        ("Staphylocoque capitis", "staphylococcus capitis"),
        ("S.capitis", "staphylococcus capitis"),
        ("M. morganii", "morganella morganii"),
        ("Morganella morgani", "morganella morganii"),
        ("H.influenzae", "haemophilus influenzae"),
        ("Haemophilus Inlfluenzae", "haemophilus influenzae"),
        ("Citrobacter koserii", "citrobacter koseri"),
        ("C. koserii", "citrobacter koseri"),
        ("E. clocae", "enterobacter cloacae"),
        ("E.faecalis", "enterococcus faecalis"),
        ("Klebsiella aerogenes", "enterobacter aerogenes"),
        ("Branhamella catarrhalis", "moraxella catarrhalis"),
        ("M. tuberculosis", "mycobacterium tuberculosis"),
        ("BK", "mycobacterium tuberculosis"),
        ("BAAR", "mycobacterium tuberculosis"),
        ("Gonocoque", "neisseria gonorrhoeae"),
        ("Legionnella pneumophila", "legionella pneumophila"),
        ("Salmonella enterica sérotype enteriditis", "salmonella enteritidis"),
        ("Streptocoque du groupe A", "streptococcus pyogenes"),
        ("Staphylococcus aureus méthicilline-sensible (SAMS)", "staphylococcus aureus"),
        ("Staphylococcus aureus méticillino-sensible", "staphylococcus aureus"),
        ("Staphylococcus aureus résistant à la méticilline", "staphylococcus aureus"),
        ("Escherichia coli BLSE", "escherichia coli"),
        ("E. coli sauvage", "escherichia coli"),
        ("Staphylococcus aureus méti-S", "staphylococcus aureus"),
        ("S. epidermidis méti-R", "staphylococcus epidermidis"),
        ("Strepto B", "streptococcus agalactiae"),
        # genre seul / groupe / resistance -> non-categorise (jamais egal a une espece)
        ("staphylocoque", nb.NON_CATEGORISE),
        ("Staphylococcus", nb.NON_CATEGORISE),
        ("Klebsiella", nb.NON_CATEGORISE),
        ("BGN", nb.NON_CATEGORISE),
        ("CGP", nb.NON_CATEGORISE),
        ("BHRe", nb.NON_CATEGORISE),
        ("EPC", nb.NON_CATEGORISE),
        ("ERV", nb.NON_CATEGORISE),
        ("SCN", nb.NON_CATEGORISE),
        ("Staph coag neg", nb.NON_CATEGORISE),
        ("Streptocoque C", nb.NON_CATEGORISE),
        ("cocci gram + en amas", nb.NON_CATEGORISE),
        # inconnu du lexique -> None (a resoudre par cache/LLM)
        ("dengue", None),
        ("germe totalement inconnu", None),
    ],
)
def test_normaliser_bacterie(texte: str | None, attendu: str | None) -> None:
    assert nb.normaliser_bacterie(texte) == attendu


def test_lexique_non_vide_et_canoniques_bien_formes() -> None:
    lex = nb.construire_lexique()
    assert len(lex) > 400
    for alias, canon in lex.items():
        assert alias == nb.nettoyer(alias), alias
        assert canon == nb.NON_CATEGORISE or re.fullmatch(r"[a-z]+ [a-z]+", canon), (alias, canon)


def test_couverture_gazetteer_sans_llm() -> None:
    """Toute ligne Bacterie du gazetteer en forme binome ou 'X. espece' sort du lexique."""
    if not GAZETTEER.exists():
        pytest.skip("gazetteer absent")
    formes = set()
    for ligne in GAZETTEER.read_text(encoding="utf-8", errors="replace").splitlines():
        cols = ligne.rstrip("\r").split("\t")
        if len(cols) >= 2 and cols[1] == "Bacterie":
            f = cols[0].strip()
            if re.fullmatch(r"[A-Z][a-z]+ [a-z]+", f) or re.fullmatch(r"[A-Z]\.? ?[a-zé]+", f):
                formes.add(f)
    assert len(formes) > 300
    echecs = sorted(f for f in formes if nb.normaliser_bacterie(f) is None)
    # Quelques abreviations ambigues (S. xxx sans espece connue) sont tolerees.
    assert len(echecs) <= 10, echecs


def appel_interdit(*args: object, **kwargs: object) -> str:
    raise AssertionError("appel LLM interdit dans les tests")


def test_normaliseur_sans_llm_et_cache() -> None:
    n = nb.NormaliseurBacterie(use_llm=False)
    assert n.normaliser(None) is None
    assert n.normaliser("E.coli") == "escherichia coli"
    assert n.normaliser("germe inconnu") == nb.NON_CATEGORISE
    assert n.compteurs == {"lexique": 1, "tsv": 0, "llm": 0, "aucune": 1}
    assert n.non_categorises == {"germe inconnu": 1}
    assert not config.CACHE_BACTERIES.exists()


def test_normaliseur_llm_alimente_le_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    appels: list[str] = []

    def faux_llm(prompt: str, schema: type, max_tokens: int = 4000) -> str:
        appels.append(prompt)
        return '{"items": [{"cle": "0", "espece": "Leptospira interrogans"}, {"cle": "1", "espece": "virus"}]}'

    monkeypatch.setattr(llm_client, "appeler", faux_llm)
    n = nb.NormaliseurBacterie(use_llm=True)
    res = n.normaliser_lot(["leptospirose", "dengue", "E. coli", "Leptospirose"])
    assert res == ["leptospira interrogans", nb.NON_CATEGORISE, "escherichia coli", "leptospira interrogans"]
    assert len(appels) == 1 and "0\tleptospirose" in appels[0] and "E. coli" not in appels[0]
    assert n.compteurs == {"lexique": 1, "tsv": 0, "llm": 3, "aucune": 0}
    lignes = config.CACHE_BACTERIES.read_text(encoding="utf-8").splitlines()
    assert lignes[0] == "mention\tespece"
    assert "leptospirose\tleptospira interrogans" in lignes
    assert "dengue\tnon-categorise" in lignes

    # Relance : tout vient du cache, aucun appel.
    monkeypatch.setattr(llm_client, "appeler", appel_interdit)
    n2 = nb.NormaliseurBacterie(use_llm=True)
    assert n2.normaliser("Dengue") == nb.NON_CATEGORISE
    assert n2.normaliser("leptospirose") == "leptospira interrogans"
    assert n2.compteurs["tsv"] == 2


@pytest.mark.parametrize(
    "brut, attendu",
    [
        ("Escherichia coli", "escherichia coli"),
        ("staphylococcus  aureus", "staphylococcus aureus"),
        ("non-categorise", nb.NON_CATEGORISE),
        ("Klebsiella", nb.NON_CATEGORISE),
        ("Salmonella enterica serovar Typhi", nb.NON_CATEGORISE),
    ],
)
def test_valider_espece(brut: str, attendu: str) -> None:
    assert nb.valider_espece(brut) == attendu


@pytest.mark.parametrize(
    "texte, attendu",
    [
        (None, []),
        ("E. coli", ["E. coli"]),
        ("Enterobacter aerogenes et Bacteroides fragilis", ["Enterobacter aerogenes", "Bacteroides fragilis"]),
        ("E. coli, K. pneumoniae", ["E. coli", "K. pneumoniae"]),
        ("SAMS + BGN", ["SAMS", "BGN"]),
        ("cocci gram + en amas", ["cocci gram + en amas"]),
        ("germe bizarre et autre chose", ["germe bizarre et autre chose"]),
    ],
)
def test_decouper_bacteries(texte: str | None, attendu: list[str]) -> None:
    assert nb.decouper_bacteries(texte) == attendu


@pytest.mark.parametrize(
    "canoniques, attendu",
    [
        ([], []),
        ([None, "escherichia coli", "escherichia coli"], ["escherichia coli"]),
        (["klebsiella oxytoca", "citrobacter koseri"], ["klebsiella oxytoca", "citrobacter koseri"]),
        ([nb.NON_CATEGORISE, "escherichia coli"], ["escherichia coli"]),
        ([nb.NON_CATEGORISE, nb.NON_CATEGORISE], [nb.NON_CATEGORISE]),
        (["salmonella enterica", "salmonella enteritidis"], ["salmonella enteritidis"]),
        (["salmonella enterica"], ["salmonella enterica"]),
    ],
)
def test_reduire_especes(canoniques: list[str | None], attendu: list[str]) -> None:
    assert nb.reduire_especes(canoniques) == attendu
