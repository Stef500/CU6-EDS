"""Evaluation des triplets predits (bacteriemie / bacterie / site) contre les episodes gold.

Gold : ``{split}_episodes.jsonl`` dans ``config.GOLD``.
Pred : ``{split}_predictions_{systeme}.jsonl``, un fichier par systeme (llm, regles, ner). Contrat commun,
une ligne par triplet : report, index, bacteriemie, bacterie_text, bacteries_text, site_text, evidence [, begin, end],
plus une ligne marqueur ``{"report", "vide": true}`` pour un document traite sans triplet
et ``{"report", "error"}`` pour un echec.
Sorties : ``{split}_eval.json`` (tous les systemes, entree de ``rapport_html``) et
``{split}_eval_{systeme}.md`` (rapport lisible par systeme).

Toute l'equivalence est calculee ici, des deux cotes :
  - bacterie : espece canonique (lexique -> cache -> LLM) de chaque bacterie de l'episode ; la valeur
    comparee est l'ensemble des especes ('bacteroides fragilis + enterobacter aerogenes' si polymicrobien) ;
  - site : gold = ``site_categorie`` deja present ; pred = cascade de ``cu6.normalisation.site``.

Regles de comparaison (decisions CU6) :
  - granularite bacterie = espece ; un genre seul vaut ``non-categorise`` et ne matche rien ;
  - ``None == None`` est un match (le modele n'a rien invente) ; ``None`` contre valeur = faux ;
  - ``non-categorise`` n'est jamais egal, meme a lui-meme.

Appariement par document : score = 2*[bacterie egale] + 1*[site egal], affectation optimale
(scipy), paires gardees si score > 0. Metriques micro (TP/FP/FN/P/R/F1) :
triplet_strict (bacterie ET site egaux), bacterie, site.
Deux variantes : gold complet, et gold restreint aux episodes ayant bacterie ET site.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

from cu6 import config
from cu6.corpus import lire_jsonl
from cu6.normalisation import bacterie as nb
from cu6.normalisation.site import NON_CATEGORISE, CategoriseurSite
from cu6.texte import sans_accents

CRITERES = ("triplet_strict", "bacterie", "site")
SEP_BACTERIES = " + "
LIBELLES_SYSTEMES = {"llm": "LLM", "regles": "Regles", "ner": "NER"}


@dataclass
class Item:
    """Un episode gold ou un triplet predit, apres normalisation."""

    report: str
    ident: str
    bacteriemie: str
    bacterie_text: str | None
    bacterie: str | None
    site_text: str | None
    site: str | None
    extra: dict[str, Any] = field(default_factory=dict)
    bacteries: list[dict[str, str]] = field(default_factory=list)  # text, espece ; une entree par bacterie lue

    @property
    def complet(self) -> bool:
        return self.bacterie_text is not None and self.site is not None and self.site != NON_CATEGORISE

    def to_dict(self) -> dict[str, Any]:
        return {
            "report": self.report,
            "id": self.ident,
            "bacteriemie": self.bacteriemie,
            "bacterie_text": self.bacterie_text,
            "bacterie": self.bacterie,
            "bacteries": self.bacteries,
            "polymicrobien": self.bacterie is not None and SEP_BACTERIES in self.bacterie,
            "site_text": self.site_text,
            "site": self.site,
            **self.extra,
        }


@dataclass
class Paire:
    gold: Item
    pred: Item
    bacterie_ok: bool
    site_ok: bool

    @property
    def score(self) -> int:
        return 2 * self.bacterie_ok + self.site_ok

    def to_dict(self) -> dict[str, Any]:
        return {
            "gold": self.gold.ident,
            "pred": self.pred.ident,
            "bacterie_ok": self.bacterie_ok,
            "site_ok": self.site_ok,
            "score": self.score,
        }


def egal(a: str | None, b: str | None) -> bool:
    """None == None ; non-categorise jamais egal ; sinon egalite stricte."""
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    if a == NON_CATEGORISE or b == NON_CATEGORISE:
        return False
    return a == b


def apparier(golds: list[Item], preds: list[Item]) -> list[Paire]:
    """Affectation optimale gold x pred sur le score ; paires de score > 0 uniquement."""
    if not golds or not preds:
        return []
    scores = [[2 * egal(g.bacterie, p.bacterie) + egal(g.site, p.site) for p in preds] for g in golds]
    from scipy.optimize import linear_sum_assignment

    lig, col = linear_sum_assignment(scores, maximize=True)
    paires: list[Paire] = []
    for i, j in zip(lig, col, strict=True):
        if scores[i][j] > 0:
            g, p = golds[i], preds[j]
            paires.append(Paire(g, p, egal(g.bacterie, p.bacterie), egal(g.site, p.site)))
    return paires


def critere_ok(paire: Paire, critere: str) -> bool:
    if critere == "triplet_strict":
        return paire.bacterie_ok and paire.site_ok
    if critere == "bacterie":
        return paire.bacterie_ok
    return paire.site_ok


def metriques(paires: list[Paire], n_gold: int, n_pred: int) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for crit in CRITERES:
        tp = sum(1 for p in paires if critere_ok(p, crit))
        fp, fn = n_pred - tp, n_gold - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rap = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rap / (prec + rap) if prec + rap else 0.0
        out[crit] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "rappel": round(rap, 4),
            "f1": round(f1, 4),
        }
    return out


def evaluer(golds: list[Item], preds: list[Item]) -> dict[str, Any]:
    """Evalue les deux variantes (gold complet / gold restreint aux episodes complets)."""
    reports = sorted({g.report for g in golds})
    preds_par_doc: dict[str, list[Item]] = {}
    for p in preds:
        preds_par_doc.setdefault(p.report, []).append(p)
    docs_sans_pred = [r for r in reports if r not in preds_par_doc]
    preds_hors_gold = sorted({p.report for p in preds} - set(reports))

    variantes: dict[str, Any] = {}
    for nom, filtre in (("tous", lambda g: True), ("complets", lambda g: g.complet)):
        toutes_paires: list[Paire] = []
        documents: list[dict[str, Any]] = []
        n_gold = n_pred = 0
        for r in reports:
            g_doc = [g for g in golds if g.report == r and filtre(g)]
            p_doc = preds_par_doc.get(r, [])
            paires = apparier(g_doc, p_doc)
            toutes_paires.extend(paires)
            n_gold += len(g_doc)
            n_pred += len(p_doc)
            apparies_g = {id(p.gold) for p in paires}
            apparies_p = {id(p.pred) for p in paires}
            documents.append(
                {
                    "report": r,
                    "gold": [g.to_dict() for g in g_doc],
                    "pred": [p.to_dict() for p in p_doc],
                    "paires": [p.to_dict() for p in paires],
                    "gold_non_apparies": [g.ident for g in g_doc if id(g) not in apparies_g],
                    "pred_non_apparies": [p.ident for p in p_doc if id(p) not in apparies_p],
                }
            )
        variantes[nom] = {
            "n_gold": n_gold,
            "n_pred": n_pred,
            "metriques": metriques(toutes_paires, n_gold, n_pred),
            "documents": documents,
        }
    return {"variantes": variantes, "docs_sans_prediction": docs_sans_pred, "docs_predits_hors_gold": preds_hors_gold}


def normaliser_bacteries(
    textes_par_ligne: list[list[str]], norm_bact: nb.NormaliseurBacterie
) -> list[tuple[str | None, str | None, list[dict[str, str]]]]:
    """Par ligne : (texte affiche, ensemble des especes sous forme de chaine triee, detail par bacterie).

    Une mention 'X et Y' est decoupee ; un groupe sans espece s'efface devant une espece.
    """
    decoupes = [[f for t in textes for f in nb.decouper_bacteries(t)] for textes in textes_par_ligne]
    especes = iter(norm_bact.normaliser_lot([f for fragments in decoupes for f in fragments]))
    sorties: list[tuple[str | None, str | None, list[dict[str, str]]]] = []
    for fragments in decoupes:
        detail = [{"text": f, "espece": next(especes) or NON_CATEGORISE} for f in fragments]
        retenues = nb.reduire_especes(d["espece"] for d in detail)
        sorties.append(
            (
                SEP_BACTERIES.join(fragments) or None,
                SEP_BACTERIES.join(sorted(retenues)) or None,
                detail,
            )
        )
    return sorties


def _textes_bacteries(ligne: dict[str, Any], cle_liste: str) -> list[str]:
    """Liste des bacteries d'une ligne ; a defaut le champ scalaire des fichiers d'avant le polymicrobien."""
    if ligne.get(cle_liste) is not None:
        return [b["text"] if isinstance(b, dict) else b for b in ligne[cle_liste]]
    return [ligne["bacterie_text"]] if ligne.get("bacterie_text") else []


def charger_gold(chemin: Path, norm_bact: nb.NormaliseurBacterie) -> list[Item]:
    lignes = lire_jsonl(chemin)
    especes = normaliser_bacteries([_textes_bacteries(ligne, "bacteries") for ligne in lignes], norm_bact)
    return [
        Item(
            report=ligne["report"],
            ident=f"ep{ligne['episode_id']}",
            bacteriemie=ligne.get("bacteriemie_text", ""),
            bacterie_text=texte,
            bacterie=espece,
            site_text=ligne.get("site_text"),
            site=ligne.get("site_categorie") if ligne.get("site_text") else None,
            extra={
                "mention_ids": ligne.get("mention_ids", []),
                "bacterie_id": ligne.get("bacterie_id"),
                "bacterie_ids": [b["id"] for b in ligne.get("bacteries") or []],
                "site_id": ligne.get("site_id"),
            },
            bacteries=detail,
        )
        for ligne, (texte, espece, detail) in zip(lignes, especes, strict=True)
    ]


def documents_traites(chemin: Path) -> set[str]:
    """Reports ayant ete soumis au modele (triplets ou ligne marqueur vide), erreurs exclues."""
    return {ligne["report"] for ligne in lire_jsonl(chemin) if "error" not in ligne}


def contexte_site(site: str, evidence: str | None) -> str:
    """L'evidence avec la premiere occurrence du site encadree par {{ }}, sinon le site seul encadre."""
    ctx = evidence if evidence and site in evidence else site
    return ctx.replace(site, "{{" + site + "}}", 1)


def charger_pred(chemin: Path, norm_bact: nb.NormaliseurBacterie, cat_site: CategoriseurSite) -> list[Item]:
    lignes = [ligne for ligne in lire_jsonl(chemin) if "error" not in ligne and not ligne.get("vide")]
    especes = normaliser_bacteries([_textes_bacteries(ligne, "bacteries_text") for ligne in lignes], norm_bact)
    avec_site = [k for k, ligne in enumerate(lignes) if ligne.get("site_text") and str(ligne["site_text"]).strip()]
    categories = cat_site.categoriser_lot(
        [
            (
                sans_accents(lignes[k]["site_text"]),
                lignes[k]["site_text"],
                contexte_site(lignes[k]["site_text"], lignes[k].get("evidence")),
            )
            for k in avec_site
        ]
    )
    sites: list[str | None] = [None] * len(lignes)
    for k, (categorie, _, _) in zip(avec_site, categories, strict=True):
        sites[k] = categorie
    return [
        Item(
            report=ligne["report"],
            ident=f"pred{ligne.get('index', k)}",
            bacteriemie=ligne.get("bacteriemie", ""),
            bacterie_text=texte,
            bacterie=espece,
            site_text=ligne.get("site_text"),
            site=site,
            extra={"evidence": ligne.get("evidence"), "begin": ligne.get("begin"), "end": ligne.get("end")},
            bacteries=detail,
        )
        for k, (ligne, (texte, espece, detail), site) in enumerate(zip(lignes, especes, sites, strict=True))
    ]


def nom_systeme(chemin: Path) -> str:
    """'train_predictions_llm.jsonl' -> 'LLM' (via LIBELLES_SYSTEMES) ; sinon le suffixe / le stem."""
    stem = chemin.stem
    brut = stem.split("predictions_", 1)[1] if "predictions_" in stem else stem
    return LIBELLES_SYSTEMES.get(brut, brut)


def _fmt(x: str | None) -> str:
    return "∅" if x is None else x


def _ligne_triplet(cote: str, t: dict[str, Any], verdict: str) -> str:
    return (
        f"| {cote} | {t['id']} | {t['bacteriemie'][:40]} | {_fmt(t['bacterie_text'])} → {_fmt(t['bacterie'])} "
        f"| {_fmt(t['site_text'])} → {_fmt(t['site'])} | {verdict} |"
    )


def rapport_markdown(
    res: dict[str, Any], split: str, non_cat_bact: dict[str, int], non_cat_site: dict[str, int]
) -> str:
    lignes: list[str] = [f"# Evaluation triplets — split {split}", ""]
    lignes.append("| variante | critere | gold | pred | TP | FP | FN | P | R | F1 |")
    lignes.append("|---|---|---|---|---|---|---|---|---|---|")
    for nom, v in res["variantes"].items():
        for crit, m in v["metriques"].items():
            lignes.append(
                f"| {nom} | {crit} | {v['n_gold']} | {v['n_pred']} | {m['tp']} | {m['fp']} | {m['fn']} "
                f"| {m['precision']:.3f} | {m['rappel']:.3f} | {m['f1']:.3f} |"
            )
    lignes.append("")
    lignes.append("Variantes : `tous` = tous les episodes gold ; `complets` = episodes gold avec bacterie ET site.")
    lignes.append("Criteres : `triplet_strict` = bacterie et site egaux ; `bacterie` / `site` = ce champ seul egal.")
    lignes.append("Egalite : espece canonique / categorie de site ; `∅ == ∅` vrai ; `non-categorise` jamais egal.")
    lignes.append("Polymicrobien : toutes les especes de l'episode, jointes par ` + `, doivent etre les memes.")
    if res["docs_sans_prediction"]:
        lignes += ["", f"**Documents gold sans prediction (tout en FN)** : {', '.join(res['docs_sans_prediction'])}"]
    if res["docs_predits_hors_gold"]:
        lignes += ["", f"**Documents predits sans gold (ignores)** : {', '.join(res['docs_predits_hors_gold'])}"]

    lignes += ["", "## Detail par document (variante `tous`)", ""]
    for d in res["variantes"]["tous"]["documents"]:
        lignes.append(f"### {d['report']}")
        lignes.append("")
        lignes.append("| | id | bacteriemie | bacterie (brut → espece) | site (brut → categorie) | verdict |")
        lignes.append("|---|---|---|---|---|---|")
        verdict_g = {p["gold"]: p for p in d["paires"]}
        verdict_p = {p["pred"]: p for p in d["paires"]}
        for g in d["gold"]:
            p = verdict_g.get(g["id"])
            v = (
                "non apparie (FN)"
                if p is None
                else (f"↔ {p['pred']} b={'ok' if p['bacterie_ok'] else 'ko'} s={'ok' if p['site_ok'] else 'ko'}")
            )
            lignes.append(_ligne_triplet("gold", g, v))
        for p in d["pred"]:
            pp = verdict_p.get(p["id"])
            v = "non apparie (FP)" if pp is None else f"↔ {pp['gold']}"
            lignes.append(_ligne_triplet("pred", p, v))
        lignes.append("")

    lignes += ["## Valeurs non categorisees (a ajouter aux lexiques)", ""]
    lignes.append("Bacteries : " + (", ".join(f"{k} ({v})" for k, v in sorted(non_cat_bact.items())) or "aucune"))
    lignes.append("")
    lignes.append("Sites predits : " + (", ".join(f"{k} ({v})" for k, v in sorted(non_cat_site.items())) or "aucun"))
    lignes.append("")
    return "\n".join(lignes)


def evaluer_split(
    split: str,
    use_llm: bool = False,
    docs_predits: bool = False,
    gold: Path | None = None,
    preds: tuple[Path, ...] = (),
) -> dict[str, Any]:
    """Evalue un ou plusieurs systemes -> ``{split}_eval.json`` (tous) et ``{split}_eval_{systeme}.md`` (chacun).

    ``preds`` vide = tous les ``{split}_predictions_*.jsonl`` de ``config.SORTIES``.
    ``docs_predits`` restreint le gold, pour chaque systeme, aux documents qu'il a traites (echantillon).
    """
    sorties = config.SORTIES
    gold = gold or config.GOLD / f"{split}_episodes.jsonl"
    chemins = list(preds) or sorted(sorties.glob(f"{split}_predictions_*.jsonl"))
    chemins = [c for c in chemins if not c.name.endswith("_erreurs.jsonl")]
    if not gold.exists():
        raise FileNotFoundError(f"Fichier absent : {gold}")
    if not chemins:
        raise FileNotFoundError(f"Aucun fichier de predictions ({split}_predictions_*.jsonl) dans {sorties}")
    for chemin in chemins:
        if not chemin.exists():
            raise FileNotFoundError(f"Fichier absent : {chemin}")

    norm_bact = nb.NormaliseurBacterie(use_llm=use_llm)
    cat_site = CategoriseurSite(use_llm=use_llm, cache=config.CACHE_SITES_PRED, reference=config.CACHE_REF_SITES_PRED)
    golds_tous = charger_gold(gold, norm_bact)
    logger.info("{} episodes gold ({} docs)", len(golds_tous), len({g.report for g in golds_tous}))

    sortie: dict[str, Any] = {
        "split": split,
        "gold": str(gold),
        "n_gold": len(golds_tous),
        "docs_predits": docs_predits,
        "systemes": {},
    }
    sorties.mkdir(parents=True, exist_ok=True)
    for chemin in chemins:
        systeme = nom_systeme(chemin)
        triplets = charger_pred(chemin, norm_bact, cat_site)
        golds = golds_tous
        if docs_predits:
            # Un document traite sans triplet (ligne marqueur "vide") compte aussi comme predit.
            traites = documents_traites(chemin)
            golds = [g for g in golds_tous if g.report in traites]
            logger.info(
                "[{}] docs_predits : gold restreint a {} episodes ({} docs) sur {}",
                systeme,
                len(golds),
                len({g.report for g in golds}),
                len(golds_tous),
            )
        logger.info("[{}] {} triplets predits ({} docs)", systeme, len(triplets), len({p.report for p in triplets}))
        res = evaluer(golds, triplets)
        for nom, v in res["variantes"].items():
            for crit, m in v["metriques"].items():
                logger.info(
                    "[{}] {:<9} {:<15} P={:.3f} R={:.3f} F1={:.3f}  (TP {} FP {} FN {})",
                    systeme,
                    nom,
                    crit,
                    m["precision"],
                    m["rappel"],
                    m["f1"],
                    m["tp"],
                    m["fp"],
                    m["fn"],
                )
        res["pred"] = str(chemin)
        res["non_categorises"] = {"bacteries": dict(norm_bact.non_categorises), "sites": dict(cat_site.non_categorises)}
        sortie["systemes"][systeme] = res
        out_md = sorties / f"{split}_eval_{systeme}.md"
        out_md.write_text(
            rapport_markdown(res, f"{split} — {systeme}", norm_bact.non_categorises, cat_site.non_categorises),
            encoding="utf-8",
        )
        logger.info("-> {}", out_md)

    logger.info("Normalisation bacteries : {} | appels LLM : {}", norm_bact.compteurs, norm_bact.appels_llm)
    logger.info("Categorisation sites predits : {} | appels LLM : {}", cat_site.compteurs, cat_site.appels_llm)
    out_json = sorties / f"{split}_eval.json"
    out_json.write_text(json.dumps(sortie, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("-> {}", out_json)
    return sortie
