"""Page HTML autonome de comparaison des systemes d'extraction de triplets (CU6).

Entrees : ``{split}_eval.json`` (sortie de ``metriques.evaluer_split``, 1..n systemes) et les textes
des CR avec leurs mentions gold (``corpus.charger_textes``).

Sortie : ``{split}_eval.html`` dans ``config.SORTIES``, sans serveur ni dependance externe :
  - tableau de bord P/R/F1 par systeme x variante x critere ; clic sur FP/FN = filtre des documents ;
  - liste des documents avec un badge par systeme (exact / partiel / manque / absent) ;
  - detail : CR avec mentions gold surlignees, evidences predites soulignees, tableau
    gold x systemes (verdict bacterie / site), clic sur une ligne = surlignage dans le texte.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from loguru import logger

from cu6 import config, corpus

COULEURS_GOLD = {
    "Bacteriemie": "#ffd54f",
    "Bacterie": "#90caf9",
    "Site": "#a5d6a7",
    "Site_primaire": "#a5d6a7",
    "Infection": "#ce93d8",
}
COULEURS_SYS = ["#e53935", "#1e88e5", "#43a047", "#8e24aa", "#fb8c00", "#00acc1"]
STATUTS = {"exact": "#43a047", "partiel": "#fb8c00", "manque": "#e53935", "absent": "#9e9e9e"}
DESCRIPTIONS_STATUTS = {
    "exact": "tous les episodes gold apparies avec bacterie ET site corrects, aucun faux positif",
    "partiel": "au moins un appariement, mais un verdict faux, un faux positif ou un episode manque",
    "manque": "document soumis au systeme, aucune prediction ne s'apparie au gold (reponse vide comprise)",
    "absent": "document non soumis a ce systeme (ni prediction, ni marqueur vide)",
}


def segments(texte: str, spans: list[dict[str, Any]]) -> str:
    """Decoupe le texte a chaque borne et enveloppe chaque segment dans ses spans (gold + predits).

    Chaque span : id (str), begin, end, text, css (classe), style, titre.
    """
    bornes = sorted({0, len(texte), *(s["begin"] for s in spans), *(s["end"] for s in spans)})
    out: list[str] = []
    for a, b in zip(bornes, bornes[1:], strict=False):
        couvrants = [s for s in spans if s["begin"] <= a and b <= s["end"]]
        frag = html.escape(texte[a:b])
        if not couvrants:
            out.append(frag)
            continue
        ids = " ".join(f"s{s['id']}" for s in couvrants)
        cls = " ".join(s["css"] for s in couvrants)
        style = ";".join(s["style"] for s in couvrants if s.get("style"))
        titre = " | ".join(s["titre"] for s in couvrants)
        out.append(f'<mark class="sp {ids} {cls}" style="{style}" title="{html.escape(titre)}">{frag}</mark>')
    return "".join(out)


def spans_predits(systeme: str, couleur: str, preds: list[dict[str, Any]], texte: str) -> list[dict[str, Any]]:
    """Un span par triplet predit : offsets si fournis, sinon recherche de l'evidence dans le CR."""
    out: list[dict[str, Any]] = []
    for p in preds:
        begin, end = p.get("begin"), p.get("end")
        if begin is None or end is None:
            ev = p.get("evidence") or ""
            pos = texte.find(ev) if ev else -1
            if pos < 0:
                continue
            begin, end = pos, pos + len(ev)
        out.append(
            {
                "id": f"{systeme}_{p['id']}",
                "begin": int(begin),
                "end": int(end),
                "text": texte[begin:end],
                "css": f"pred pred-{systeme}",
                "style": f"border-bottom:3px solid {couleur}",
                "titre": f"[{systeme}] {p['id']} : {p.get('bacterie_text') or '∅'} / {p.get('site_text') or '∅'}",
            }
        )
    return out


def statut_document(doc: dict[str, Any], absent: bool) -> str:
    if absent:
        return "absent"
    n_gold, n_pred = len(doc["gold"]), len(doc["pred"])
    stricts = sum(1 for p in doc["paires"] if p["bacterie_ok"] and p["site_ok"])
    if n_gold == 0 and n_pred == 0:
        return "exact"
    if stricts == n_gold and n_pred == n_gold:
        return "exact"
    if doc["paires"]:
        return "partiel"
    return "manque"


def construire_donnees(evaluation: dict[str, Any], textes: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """evaluation = contenu de {split}_eval.json ; textes[report] = {"full_text", "spans": [...]}."""
    systemes = list(evaluation["systemes"])
    couleurs = {s: COULEURS_SYS[i % len(COULEURS_SYS)] for i, s in enumerate(systemes)}
    resume = {s: {v: r["metriques"] for v, r in res["variantes"].items()} for s, res in evaluation["systemes"].items()}
    tailles = {
        s: {v: {"n_gold": r["n_gold"], "n_pred": r["n_pred"]} for v, r in res["variantes"].items()}
        for s, res in evaluation["systemes"].items()
    }

    # index report -> systeme -> doc (variante "tous")
    par_doc: dict[str, dict[str, dict[str, Any]]] = {}
    for s, res in evaluation["systemes"].items():
        for d in res["variantes"]["tous"]["documents"]:
            par_doc.setdefault(d["report"], {})[s] = d
    absents = {s: set(res["docs_sans_prediction"]) for s, res in evaluation["systemes"].items()}

    docs: list[dict[str, Any]] = []
    for report in sorted(par_doc):
        t = textes.get(report)
        texte = t["full_text"] if t else ""
        spans: list[dict[str, Any]] = []
        for sp in t["spans"] if t else []:
            spans.append(
                {
                    "id": str(sp["id"]),
                    "begin": sp["begin"],
                    "end": sp["end"],
                    "text": sp["text"],
                    "css": f"gold neg-{str(sp['negation']).lower()}",
                    "style": f"background:{COULEURS_GOLD.get(sp['label'], '#eee')}",
                    "titre": f"#{sp['id']} {sp['label']} ({sp['negation']}) : {sp['text']}",
                }
            )
        entree: dict[str, Any] = {"report": report, "gold": [], "systemes": {}}
        for s in systemes:
            d = par_doc[report].get(s)
            if d is None:
                continue
            if not entree["gold"]:
                entree["gold"] = d["gold"]
            spans.extend(spans_predits(s, couleurs[s], d["pred"], texte))
            entree["systemes"][s] = {
                "pred": d["pred"],
                "paires": d["paires"],
                "gold_non_apparies": d["gold_non_apparies"],
                "pred_non_apparies": d["pred_non_apparies"],
                "statut": statut_document(d, report in absents[s]),
            }
        entree["html"] = segments(texte, spans) if texte else "<i>texte indisponible</i>"
        docs.append(entree)

    return {
        "split": evaluation["split"],
        "systemes": systemes,
        "couleurs": couleurs,
        "resume": resume,
        "tailles": tailles,
        "docs_predits": evaluation.get("docs_predits", False),
        "statuts": STATUTS,
        "descriptions": DESCRIPTIONS_STATUTS,
        "docs": docs,
    }


PAGE = """<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8"><title>Évaluation triplets CU6 — __SPLIT__</title>
<style>
 body{font-family:system-ui,sans-serif;margin:0;display:grid;grid-template-columns:300px 1fr;height:100vh}
 nav{border-right:1px solid #ddd;overflow:auto;padding:8px}
 nav button.doc{display:flex;gap:6px;align-items:center;width:100%;text-align:left;border:0;background:none;padding:4px 6px;cursor:pointer;font:inherit}
 nav button.doc.actif{background:#e3f2fd;font-weight:bold}
 .badge{display:inline-block;width:10px;height:10px;border-radius:50%;flex:none}
 main{overflow:auto;padding:12px 20px}
 #cr{white-space:pre-wrap;line-height:1.7;border:1px solid #ddd;padding:12px;background:#fafafa;max-height:45vh;overflow:auto}
 mark.sp{padding:1px 2px;border-radius:3px;background:none}
 mark.neg-absent{text-decoration:line-through;opacity:.6}
 mark.neg-indetermine{outline:2px dotted #888}
 mark.focus{outline:3px solid #e53935;background:#fff59d}
 table{border-collapse:collapse;margin:8px 0;font-size:14px}
 th,td{border:1px solid #ccc;padding:3px 8px;vertical-align:top;text-align:left}
 tr.trip{cursor:pointer} tr.trip:hover{background:#fff8e1}
 td.num{text-align:right;font-variant-numeric:tabular-nums}
 td.clic{cursor:pointer;text-decoration:underline dotted} td.clic.actif{background:#ffe0b2}
 .ok{color:#2e7d32;font-weight:bold} .ko{color:#c62828;font-weight:bold} .nul{color:#999}
 .cat{font-size:12px;color:#555}
 .poly{font-size:11px;color:#fff;background:#6a1b9a;border-radius:3px;padding:0 4px}
 .legende > span{display:inline-block;padding:2px 8px;margin-right:6px;border-radius:3px}
 .explication{font-size:13px;color:#555;margin:4px 0 8px} .explication label{margin-right:14px;cursor:pointer}
 .t3 > div{padding:2px 0;border-top:1px dashed #bbb} .t3 > div:first-child{border-top:0}
 .t3 .lbl{display:inline-block;width:1.6em;color:#888;font-size:11px}
 summary{cursor:pointer;user-select:none}
 .sys{display:inline-block;padding:0 6px;border-radius:3px;color:#fff;font-size:12px}
 h3{margin:14px 0 4px} #filtre-info{margin:6px 0;font-size:13px;color:#555}
 details{margin:6px 0}
</style></head><body>
<nav>
 <input id="filtre" placeholder="filtrer un identifiant…" style="width:100%;margin-bottom:6px">
 <div id="filtre-info"></div>
 <div id="liste"></div>
</nav>
<main>
 <h2>Évaluation triplets — __SPLIT__ <span class="cat" id="mode"></span></h2>
 <details open><summary><b>Tableau de bord</b> (cliquer un FP ou un FN pour filtrer les documents)</summary>
 <div class="explication">Cibles :
  <label><input type="radio" name="variante" value="tous" checked> tous les épisodes gold</label>
  <label title="seuls les épisodes gold ayant une bactérie ET un site"><input type="radio" name="variante" value="complets"> épisodes complets (bactérie et site)</label>
 </div>
 <table id="bord"></table></details>
 <div class="legende">__LEGENDE__</div>
 <h2 id="titre"></h2>
 <details id="bloc-cr"><summary>Texte du compte rendu (cliquer pour afficher / masquer)</summary><div id="cr"></div></details>
 <h3>Épisodes gold × systèmes — cliquer une ligne pour surligner</h3>
 <table id="detail"></table>
</main>
<script>
const DATA = __DATA__;
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const nul = '<span class="nul">∅</span>';
const CRIT = ["triplet_strict","bacterie","site"];
const LIBELLE_CRIT = {triplet_strict:"triplet strict", bacterie:"bactérie", site:"site"};
const variante = () => document.querySelector("input[name=variante]:checked").value;
let courant = 0, filtre = null;   // filtre = {sys, crit, type:"fp"|"fn"}

const critOk = (p, c) => c==="triplet_strict" ? (p.bacterie_ok && p.site_ok) : c==="bacterie" ? p.bacterie_ok : c==="site" ? p.site_ok : true;
function erreurs(d, sys, crit){
  const s = d.systemes[sys]; if(!s) return {fp:0, fn:0};
  const okG = new Set(s.paires.filter(p=>critOk(p,crit)).map(p=>p.gold));
  const okP = new Set(s.paires.filter(p=>critOk(p,crit)).map(p=>p.pred));
  return {fp: s.pred.filter(p=>!okP.has(p.id)).length, fn: d.gold.filter(g=>!okG.has(g.id)).length};
}
function visible(d){
  if(!filtre) return true;
  return erreurs(d, filtre.sys, filtre.crit)[filtre.type] > 0;
}
function bord(){
  const T = document.getElementById("bord"), v = variante();
  let h = "<tr><th>système</th><th>gold</th><th>pred</th>" + CRIT.map(c=>`<th colspan=6>${LIBELLE_CRIT[c]}</th>`).join("") + "</tr>";
  h += "<tr><th></th><th></th><th></th>" + CRIT.map(()=>"<th>TP</th><th>FP</th><th>FN</th><th>P</th><th>R</th><th>F1</th>").join("") + "</tr>";
  DATA.systemes.forEach(sys => { const m = DATA.resume[sys][v], t = DATA.tailles[sys][v];
    h += `<tr><td><span class="sys" style="background:${DATA.couleurs[sys]}">${esc(sys)}</span></td><td class="num">${t.n_gold}</td><td class="num">${t.n_pred}</td>`;
    CRIT.forEach(c => { const x = m[c]; const act = (type) => filtre && filtre.sys===sys && filtre.crit===c && filtre.type===type && v==="tous" ? " actif" : "";
      const clic = v==="tous" ? "clic" : "";
      h += `<td class="num">${x.tp}</td><td class="num ${clic}${act("fp")}" onclick="filtrer('${sys}','${c}','fp')">${x.fp}</td><td class="num ${clic}${act("fn")}" onclick="filtrer('${sys}','${c}','fn')">${x.fn}</td><td class="num">${x.precision.toFixed(3)}</td><td class="num">${x.rappel.toFixed(3)}</td><td class="num"><b>${x.f1.toFixed(3)}</b></td>`; });
    h += "</tr>"; });
  T.innerHTML = h;
}
function filtrer(sys, crit, type){
  filtre = (filtre && filtre.sys===sys && filtre.crit===crit && filtre.type===type) ? null : {sys, crit, type};
  document.getElementById("filtre-info").innerHTML = filtre ? `Filtre : <b>${esc(sys)}</b> · ${crit} · ${type.toUpperCase()} <a href="#" onclick="filtrer('${sys}','${crit}','${type}');return false">retirer</a>` : "";
  bord(); liste(document.getElementById("filtre").value);
  const i = DATA.docs.findIndex(visible); if(i >= 0 && !visible(DATA.docs[courant])) afficher(i);
}
function liste(f=""){
  const el = document.getElementById("liste"); el.innerHTML = "";
  DATA.docs.forEach((d,i) => { if(!d.report.includes(f) || !visible(d)) return;
    const b = document.createElement("button"); b.className = "doc" + (i===courant ? " actif" : "");
    b.innerHTML = DATA.systemes.map(s => { const st = d.systemes[s] ? d.systemes[s].statut : "absent";
      return `<span class="badge" style="background:${DATA.statuts[st]}" title="${esc(s)} : ${st} — ${DATA.descriptions[st]}"></span>`; }).join("") +
      `<span>${esc(d.report.replace("MALADIES-INFECTIEUSES-",""))} <span class="cat">(${d.gold.length} ép.)</span></span>`;
    b.onclick = () => afficher(i); el.appendChild(b); });
}
function surligner(ids){
  document.querySelectorAll("mark.focus").forEach(m => m.classList.remove("focus"));
  let premier = null;
  ids.filter(x => x!=null).forEach(id => document.querySelectorAll("mark.s"+CSS.escape(String(id))).forEach(m => { m.classList.add("focus"); premier = premier || m; }));
  if(premier){ document.getElementById("bloc-cr").open = true; premier.scrollIntoView({block:"center", behavior:"smooth"}); }
}
const v = ok => ok ? '<span class="ok">ok</span>' : '<span class="ko">ko</span>';
const norm = (brut, canon) => `${brut ? esc(brut) : nul} <span class="cat">→ ${canon ? esc(canon) : nul}</span>`;
const NC = "non-categorise";
function bacteries(t){
  if(!t.polymicrobien) return norm(t.bacterie_text, t.bacterie);
  return '<span class="poly">polymicrobien</span> ' + t.bacteries.filter(b => b.espece !== NC).map(b => norm(b.text, b.espece)).join(" + ");
}
function triplet3(t, entete, okB, okS){
  return `<div class="t3"><div><span class="lbl">Bé</span><b>${esc(t.bacteriemie).slice(0,60)}</b> ${entete}</div>` +
         `<div><span class="lbl">B</span>${bacteries(t)}${okB ?? ""}</div>` +
         `<div><span class="lbl">S</span>${norm(t.site_text, t.site)}${okS ?? ""}</div></div>`;
}
function cellulePred(sys, p, paire){
  const okB = paire ? " " + v(paire.bacterie_ok) : "", okS = paire ? " " + v(paire.site_ok) : "";
  return `<div class="trip" onclick="surligner(['${sys}_${p.id}'])">${triplet3(p, `<span class="cat">${p.id}</span>`, okB, okS)}</div>`;
}
function afficher(i){
  courant = i; const d = DATA.docs[i]; liste(document.getElementById("filtre").value);
  document.getElementById("titre").textContent = d.report;
  document.getElementById("cr").innerHTML = d.html;
  const T = document.getElementById("detail");
  let h = "<tr><th>gold</th>" + DATA.systemes.map(s => `<th><span class="sys" style="background:${DATA.couleurs[s]}">${esc(s)}</span> <span class="cat">${d.systemes[s] ? d.systemes[s].statut : "absent"}</span></th>`).join("") + "</tr>";
  d.gold.forEach(g => {
    h += `<tr><td class="trip" onclick="surligner([${JSON.stringify([...(g.mention_ids||[]), g.bacterie_id, ...(g.bacterie_ids||[]), g.site_id]).slice(1,-1)}])">${triplet3(g, `<span class="cat">${g.id}</span>`)}</td>`;
    DATA.systemes.forEach(s => { const S = d.systemes[s];
      if(!S){ h += '<td class="nul">absent</td>'; return; }
      const paire = S.paires.find(p => p.gold === g.id);
      const p = paire && S.pred.find(x => x.id === paire.pred);
      h += "<td>" + (p ? cellulePred(s, p, paire) : '<span class="ko">FN</span>') + "</td>"; });
    h += "</tr>"; });
  const maxFP = Math.max(0, ...DATA.systemes.map(s => d.systemes[s] ? d.systemes[s].pred_non_apparies.length : 0));
  for(let k = 0; k < maxFP; k++){
    h += '<tr><td class="nul">—</td>' + DATA.systemes.map(s => { const S = d.systemes[s]; if(!S) return '<td class="nul">absent</td>';
      const id = S.pred_non_apparies[k]; const p = id && S.pred.find(x => x.id === id);
      return "<td>" + (p ? '<span class="ko">FP</span> ' + cellulePred(s, p, null) : "") + "</td>"; }).join("") + "</tr>";
  }
  T.innerHTML = h;
}
document.getElementById("filtre").oninput = e => liste(e.target.value);
document.querySelectorAll("input[name=variante]").forEach(r => r.onchange = () => { if(variante()!=="tous" && filtre) filtrer(filtre.sys, filtre.crit, filtre.type); bord(); });
document.getElementById("mode").textContent = DATA.docs_predits ? "(gold restreint aux documents traités)" : "";
bord();
if(DATA.docs.length) afficher(0); else document.getElementById("titre").textContent = "Aucun document : lancer l'evaluation d'abord";
</script></body></html>
"""


def construire_page(evaluation: dict[str, Any], textes: dict[str, dict[str, Any]]) -> str:
    donnees = construire_donnees(evaluation, textes)
    legende = "".join(f'<span style="background:{c}">{label}</span>' for label, c in COULEURS_GOLD.items())
    legende += "".join(
        f'<span style="border-bottom:3px solid {c}">{html.escape(s)}</span>' for s, c in donnees["couleurs"].items()
    )
    return (
        PAGE.replace("__SPLIT__", html.escape(donnees["split"]))
        .replace("__LEGENDE__", legende)
        .replace("__DATA__", json.dumps(donnees, ensure_ascii=False).replace("</", "<\\/"))
    )


def generer_page(split: str) -> Path:
    """Ecrit ``{split}_eval.html`` a partir de ``{split}_eval.json`` et renvoie son chemin."""
    chemin = config.SORTIES / f"{split}_eval.json"
    if not chemin.exists():
        raise FileNotFoundError(f"Fichier absent : {chemin} (lancer l'evaluation d'abord)")
    evaluation = json.loads(chemin.read_text(encoding="utf-8"))
    sortie = config.SORTIES / f"{split}_eval.html"
    sortie.write_text(construire_page(evaluation, corpus.charger_textes(split)), encoding="utf-8")
    logger.info("Page ecrite : {} ({} systemes)", sortie, len(evaluation["systemes"]))
    return sortie
