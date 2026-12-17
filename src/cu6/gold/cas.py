"""Ajout des episodes gold dans un CAS JSON Inception, au format de la plateforme d'annotation.

Ajouts :
  - CONCEPT : ELEMENT_EPISODE (numero d'episode, 0 sinon), ELEMENT_TRIPLET (numero du
    triplet dans l'episode, 0 sinon), PRINCIPALE = Retenue_pour_triplet sur la mention
    d'ancrage, chaque bacterie de l'episode (toutes si polymicrobien) et le site retenu ;
  - un calque de metadonnees EPISODE_n par episode : une entree par triplet (Triplet) ;
  - un calque EPISODE_n_GOLD par episode : justification, triplet_gold,
    bacteries_espece (especes normalisees, absent si pas de bacterie), site_categorie (absent
    si pas de site), polymicrobien ;
  - les LayerDefinition / FeatureDefinition correspondantes.

Une mention ne porte qu'un numero de triplet : si une bacterie ou un site sert a plusieurs
triplets, le CONCEPT est copie (memes offsets) et la relation du triplet suivant pointe vers la
copie. La copie porte ``COPIE_DE`` = id du CONCEPT d'origine ; ``corpus.tables_depuis_cas`` les
ecarte, si bien que les tables spans / relations restent celles de l'annotation humaine.

``injecter`` enrichit un export Inception (PARHAF) ; ``creer`` fabrique le CAS d'un corpus sans
export (BactHub, annote sans relations) puis l'enrichit de la meme facon.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from cu6.corpus import TYPE_CONCEPT, TYPE_RELATION
from cu6.gold.episodes import LABEL_BACTERIEMIE, Episode, Mention, Triplet

if TYPE_CHECKING:
    import pandas as pd

TYPE_SOFA = "uima.cas.Sofa"
TYPE_LAYER_DEF = "de.tudarmstadt.ukp.clarin.webanno.api.type.LayerDefinition"
TYPE_FEATURE_DEF = "de.tudarmstadt.ukp.clarin.webanno.api.type.FeatureDefinition"
PREFIXE_EPISODE = "webanno.custom.EPISODE_"
PRINCIPALE = "Retenue_pour_triplet"
SEP_ESPECES = " | "

STRING = "uima.cas.String"
INTEGER = "uima.cas.Integer"
BOOLEAN = "uima.cas.Boolean"
FEATURES_CONCEPT = {"ELEMENT_EPISODE": INTEGER, "ELEMENT_TRIPLET": INTEGER, "PRINCIPALE": STRING, "COPIE_DE": INTEGER}
FEATURES_EPISODE = {"i7n_uiOrder": INTEGER, "Triplet": STRING}
FEATURES_GOLD = {
    "i7n_uiOrder": INTEGER,
    "justification": STRING,
    "triplet_gold": STRING,
    "bacteries_espece": STRING,
    "site_categorie": STRING,
    "polymicrobien": BOOLEAN,
}
ENTETE_FS = ("%ID", "%TYPE", "@sofa", "begin", "end")
# Types des definitions de calques, declares s'ils manquent (CAS cree de toutes pieces).
TYPES_DEFINITIONS = {
    TYPE_LAYER_DEF: {
        "%NAME": TYPE_LAYER_DEF,
        "%SUPER_TYPE": "uima.cas.TOP",
        "name": {"%NAME": "name", "%RANGE": STRING},
        "uiName": {"%NAME": "uiName", "%RANGE": STRING},
    },
    TYPE_FEATURE_DEF: {
        "%NAME": TYPE_FEATURE_DEF,
        "%SUPER_TYPE": "uima.cas.TOP",
        "layer": {"%NAME": "layer", "%RANGE": TYPE_LAYER_DEF},
        "name": {"%NAME": "name", "%RANGE": STRING},
        "uiName": {"%NAME": "uiName", "%RANGE": STRING},
    },
}


class ErreurMapping(RuntimeError):
    """Le CAS ne correspond pas au document PARHAF (texte ou spans)."""


def injecter(
    cas_path: Path, texte: str, triplets: list[Triplet], episodes: list[Episode], out_path: Path, fusion: bool
) -> None:
    """Controle le mapping CAS / PARHAF, ajoute les episodes (si fusion), ecrit le CAS.

    Sans fusion il n'y a pas d'episode, les CONCEPT recoivent seulement ELEMENT = 0.
    """
    report = cas_path.stem
    data = json.loads(cas_path.read_text(encoding="utf-8"))
    ajouter_episodes(data, report, texte, triplets, episodes if fusion else [])
    _ecrire(data, out_path)
    logger.info("  CAS ecrit : {} ({} episodes)", out_path, len(episodes) if fusion else 0)


def creer(
    report: str,
    texte: str,
    spans: pd.DataFrame,
    triplets: list[Triplet],
    episodes: list[Episode],
    out_path: Path,
    fusion: bool,
) -> None:
    """CAS neuf pour un corpus sans export Inception : un CONCEPT par mention, puis les episodes."""
    data = cas_vierge(texte, spans[spans["report"] == report])
    ajouter_episodes(data, report, texte, triplets, episodes if fusion else [], relations=False)
    _ecrire(data, out_path)
    logger.info("  CAS cree : {} ({} episodes)", out_path, len(episodes) if fusion else 0)


def cas_vierge(texte: str, spans: pd.DataFrame) -> dict[str, Any]:
    """CAS JSON minimal : le texte et un CONCEPT par span (``%ID`` = span_id), sans relation."""
    concepts = [
        {
            "%ID": int(r.span_id),
            "%TYPE": TYPE_CONCEPT,
            "begin": int(r.begin),
            "end": int(r.end),
            "LABEL": _chaine(r.attribute_LABEL),
            "NEGATION": _chaine(r.attribute_NEGATION),
        }
        for r in spans.sort_values("begin").itertuples(index=False)
    ]
    concepts = [{k: v for k, v in c.items() if v is not None} for c in concepts]
    id_sofa = max((c["%ID"] for c in concepts), default=0) + 1
    for c in concepts:
        c["@sofa"] = id_sofa
    couche = {"%ID": id_sofa + 1, "%TYPE": TYPE_LAYER_DEF, "name": TYPE_CONCEPT, "uiName": "CONCEPT"}
    return {
        "%TYPES": {
            TYPE_CONCEPT: {
                "%NAME": TYPE_CONCEPT,
                "%SUPER_TYPE": "uima.tcas.Annotation",
                "LABEL": {"%NAME": "LABEL", "%RANGE": STRING},
                "NEGATION": {"%NAME": "NEGATION", "%RANGE": STRING},
            },
            **TYPES_DEFINITIONS,
        },
        "%FEATURE_STRUCTURES": [
            {
                "%ID": id_sofa,
                "%TYPE": TYPE_SOFA,
                "sofaNum": 1,
                "sofaID": "_InitialView",
                "mimeType": "text",
                "sofaString": texte,
            },
            couche,
            *concepts,
        ],
        "%VIEWS": {"_InitialView": {"%SOFA": id_sofa, "%MEMBERS": [c["%ID"] for c in concepts]}},
    }


def texte_triplet(t: Triplet) -> str:
    """'(bacteriemie: X | bacteries [a, b] | site [s (categorie)])'."""
    bacteries = ", ".join(b.text for b in t.bacteries)
    sites = ", ".join(f"{s.text} ({s.categorie})" for s in t.sites)
    return f"(bacteriemie: {t.bacteriemie_text} | bacteries [{bacteries}] | site [{sites}])"


def texte_triplet_gold(ep: Episode) -> str:
    """'(bacteriemie: X | bacteries [a, b] | site [s])'."""
    bacteries = ", ".join(b["text"] for b in ep.bacteries)
    return f"(bacteriemie: {ep.bacteriemie_text} | bacteries [{bacteries}] | site [{ep.site_text or ''}])"


def ajouter_episodes(
    data: dict[str, Any],
    report: str,
    texte: str,
    triplets: list[Triplet],
    episodes: list[Episode],
    relations: bool = True,
) -> None:
    """Enrichit un CAS JSON Inception en place.

    ``relations`` : le CAS porte les relations des triplets (PARHAF) ; celle qui mene a un CONCEPT
    copie est redirigee vers la copie. Sans relations (BactHub), la copie est faite sans redirection.
    """
    types = data["%TYPES"]
    fss: list[dict[str, Any]] = data["%FEATURE_STRUCTURES"]
    if any(nom.startswith(PREFIXE_EPISODE) for nom in types):
        raise ErreurMapping(f"{report} : CAS deja enrichi (calques EPISODE_n presents), partir du CAS d'origine")

    sofa = next((fs for fs in fss if fs["%TYPE"] == TYPE_SOFA), None)
    if sofa is None or sofa.get("sofaString") != texte:
        raise ErreurMapping(f"{report} : texte du CAS != full_text PARHAF")
    concepts = {fs["%ID"]: fs for fs in fss if fs["%TYPE"] == TYPE_CONCEPT}

    def verifier(m: Mention) -> None:
        fs = concepts.get(m.id)
        if fs is None or fs.get("begin") != m.begin or fs.get("end") != m.end or fs.get("LABEL") != m.label:
            raise ErreurMapping(
                f"{report} : span {m.id} ({m.label} {m.begin}-{m.end}) introuvable ou different dans le CAS"
            )

    for t in triplets:
        verifier(Mention(t.bacteriemie_id, t.bacteriemie_text, t.begin, t.end, LABEL_BACTERIEMIE))
        for m in [*t.bacteries, *t.sites]:
            verifier(m)

    for nom, definition in TYPES_DEFINITIONS.items():
        types.setdefault(nom, definition)
    prochain = max(fs["%ID"] for fs in fss) + 1
    nouveaux: list[dict[str, Any]] = []

    def nouveau(fs: dict[str, Any]) -> dict[str, Any]:
        nonlocal prochain
        fs = {"%ID": prochain, **fs}
        prochain += 1
        nouveaux.append(fs)
        return fs

    _ajouter_features(types, TYPE_CONCEPT, FEATURES_CONCEPT)
    definitions: list[dict[str, Any]] = []
    couche_concept = next((fs for fs in fss if fs["%TYPE"] == TYPE_LAYER_DEF and fs.get("name") == TYPE_CONCEPT), None)
    if couche_concept is not None:
        for nom in FEATURES_CONCEPT:
            definitions.append(nouveau(_def_feature(couche_concept["%ID"], nom)))

    par_id = {t.bacteriemie_id: t for t in triplets}
    annotations: list[dict[str, Any]] = []
    valeurs: dict[int, dict[str, Any]] = {}  # id de CONCEPT (ou de copie) -> ELEMENT_* / PRINCIPALE
    copies: dict[int, list[dict[str, Any]]] = {}  # id d'origine -> ses copies
    instances: dict[tuple[int, int], int] = {}  # (episode, id d'origine) -> premiere instance utilisee
    for ep in sorted(episodes, key=lambda e: e.episode_id):
        n = ep.episode_id
        for suffixe, features in ((f"{n}", FEATURES_EPISODE), (f"{n}_GOLD", FEATURES_GOLD)):
            nom_type = f"{PREFIXE_EPISODE}{suffixe}"
            types[nom_type] = _type_metadonnees(nom_type, features)
            couche = nouveau({"%TYPE": TYPE_LAYER_DEF, "name": nom_type, "uiName": nom_type.rsplit(".", 1)[1]})
            definitions.append(couche)
            definitions += [nouveau(_def_feature(couche["%ID"], f)) for f in features if f != "i7n_uiOrder"]

        groupe = sorted((par_id[m] for m in ep.mention_ids), key=lambda t: t.begin)
        for k, t in enumerate(groupe, start=1):
            annotations.append(
                {
                    "%TYPE": f"{PREFIXE_EPISODE}{n}",
                    "@sofa": sofa["%ID"],
                    "i7n_uiOrder": k,
                    "Triplet": texte_triplet(t),
                }
            )
            for cid in [t.bacteriemie_id, *(b.id for b in t.bacteries), *(s.id for s in t.sites)]:
                utilise = cid
                if cid in valeurs:
                    copie = nouveau({**{c: v for c, v in concepts[cid].items() if c != "%ID"}, "COPIE_DE": cid})
                    copies.setdefault(cid, []).append(copie)
                    if relations:
                        _rediriger_relation(fss, report, t.bacteriemie_id, cid, copie["%ID"])
                    logger.info("{} : CONCEPT {} dans plusieurs triplets, copie {}", report, cid, copie["%ID"])
                    utilise = copie["%ID"]
                valeurs[utilise] = {"ELEMENT_EPISODE": n, "ELEMENT_TRIPLET": k}
                instances.setdefault((n, cid), utilise)
        retenus = [groupe[0].bacteriemie_id, *(b["id"] for b in ep.bacteries)]
        if ep.site_id is not None:
            retenus.append(ep.site_id)
        for cid in retenus:
            valeurs[instances[(n, cid)]]["PRINCIPALE"] = PRINCIPALE

        gold: dict[str, Any] = {
            "%TYPE": f"{PREFIXE_EPISODE}{n}_GOLD",
            "@sofa": sofa["%ID"],
            "i7n_uiOrder": 1,
            "justification": ep.justification,
            "triplet_gold": texte_triplet_gold(ep),
        }
        if ep.bacteries:
            gold["bacteries_espece"] = SEP_ESPECES.join(b["espece"] for b in ep.bacteries)
        if ep.site_categorie is not None:
            gold["site_categorie"] = ep.site_categorie
        gold["polymicrobien"] = ep.polymicrobien
        annotations.append(gold)

    for cs in copies.values():
        for c in cs:
            concepts[c["%ID"]] = c
    for cid, fs in concepts.items():
        ajout = valeurs.get(cid, {"ELEMENT_EPISODE": 0, "ELEMENT_TRIPLET": 0})
        complet = {**fs, **ajout}
        entete = {k: complet[k] for k in ENTETE_FS if k in complet}
        fs.clear()
        fs.update(entete)
        fs.update({k: complet[k] for k in sorted(complet) if k not in entete})

    for a in annotations:
        nouveau(a)
    dernier_def = max((i for i, fs in enumerate(fss) if fs["%TYPE"] in (TYPE_LAYER_DEF, TYPE_FEATURE_DEF)), default=-1)
    fss[dernier_def + 1 : dernier_def + 1] = definitions
    for cid, cs in copies.items():  # chaque copie juste apres son CONCEPT d'origine
        i = next(i for i, fs in enumerate(fss) if fs["%ID"] == cid)
        fss[i + 1 : i + 1] = cs
    places = {fs["%ID"] for fs in definitions} | {c["%ID"] for cs in copies.values() for c in cs}
    fss.extend(fs for fs in nouveaux if fs["%ID"] not in places)

    vue = next(v for v in data["%VIEWS"].values() if v.get("%SOFA") == sofa["%ID"])
    vue["%MEMBERS"].extend(fs["%ID"] for fs in nouveaux)


def _chaine(valeur: Any) -> str | None:
    """Valeur d'attribut de span, None si absente (NaN des tables pandas)."""
    return valeur if isinstance(valeur, str) else None


def _ecrire(data: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _rediriger_relation(fss: list[dict[str, Any]], report: str, gouverneur: int, ancien: int, nouveau: int) -> None:
    """La relation mention -> CONCEPT ``ancien`` pointe desormais vers la copie ``nouveau``."""
    for fs in fss:
        if fs["%TYPE"] == TYPE_RELATION and fs.get("@Governor") == gouverneur and fs.get("@Dependent") == ancien:
            fs["@Dependent"] = nouveau
            return
    raise ErreurMapping(f"{report} : relation {gouverneur} -> {ancien} introuvable dans le CAS")


def _ajouter_features(types: dict[str, Any], nom_type: str, features: dict[str, str]) -> None:
    """Ajoute des features a un type existant, sans toucher aux autres."""
    t = types[nom_type]
    entete = {k: v for k, v in t.items() if k.startswith("%")}
    nouvelles = {f: {"%NAME": f, "%RANGE": r} for f, r in features.items()}
    autres = {k: v for k, v in t.items() if not k.startswith("%") and k not in nouvelles}
    t.clear()
    t.update({**entete, **nouvelles, **autres})


def _type_metadonnees(nom: str, features: dict[str, str]) -> dict[str, Any]:
    """Type d'un calque de metadonnees de document Inception (sans begin/end)."""
    return {
        "%NAME": nom,
        "%SUPER_TYPE": "uima.cas.AnnotationBase",
        **{f: {"%NAME": f, "%RANGE": r} for f, r in features.items()},
    }


def _def_feature(id_couche: int, nom: str) -> dict[str, Any]:
    return {"%TYPE": TYPE_FEATURE_DEF, "@layer": id_couche, "name": nom, "uiName": nom}
