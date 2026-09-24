"""Generation du gold CU6 a partir des annotations du corpus.

Pour chaque document :
  1. un triplet par mention de bacteriemie ``Present``, avec les bacteries et les sites que les
     annotateurs lui ont relies (PARHAF) ou, sans relations annotees, ceux de sa phrase (BactHub) ;
     chaque site recoit une categorie anatomique ;
  2. fusion des mentions en episodes cliniques par LLM (un episode = ses bacteries + un site) ;
  3. CAS Inception avec les types TRIPLET et EPISODE : ajoutes a l'export
     ``data/inception-CU6/{SPLIT}/{report}.json`` quand il est present (PARHAF, facultatif), CAS
     cree depuis les mentions pour un corpus brat.

Sorties, sous ``data/gold/{corpus}/`` :
    {split}_triplets.jsonl
    {split}_episodes.jsonl       gold de l'evaluation
    cas/{SPLIT}/{report}.json    CAS de relecture
    dataset/{split}/*.parquet    tables du corpus + triplets + episodes
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger
from tqdm import tqdm

from cu6 import config
from cu6.corpus import charger_tables, ecrire_jsonl, filtrer
from cu6.gold.cas import ErreurMapping, creer, injecter
from cu6.gold.episodes import (
    Episode,
    FusionneurEpisodes,
    Triplet,
    construire_triplets,
    segmenteur_phrases,
    triplets_par_cooccurrence,
)
from cu6.normalisation.site import CategoriseurSite
from cu6.texte import contexte

if TYPE_CHECKING:
    import pandas as pd

COLONNES_TRIPLETS = [
    "report",
    "triplet_id",
    "begin",
    "end",
    "bacteriemie_text",
    "negation",
    "episode_id",
    "bacterie_ids",
    "bacterie_texts",
    "site_ids",
    "site_texts",
    "site_labels",
    "site_categories",
    "site_sources",
]
COLONNES_EPISODES = [
    "report",
    "episode_id",
    "mention_ids",
    "bacteriemie_text",
    "mention_texts",
    "bacterie_id",
    "bacterie_text",
    "bacterie_ids",
    "bacterie_texts",
    "bacterie_especes",
    "polymicrobien",
    "site_id",
    "site_text",
    "site_categorie",
    "justification",
    "source",
]


def categoriser_sites(categoriseur: CategoriseurSite, report: str, texte: str, triplets: list[Triplet]) -> None:
    """Remplit categorie, declencheur et source de chaque site des triplets."""
    sites = [s for t in triplets for s in t.sites]
    items = [(f"{report}#{s.id}", s.text, contexte(texte, s.begin, s.end)) for s in sites]
    for site, (categorie, declencheur, source) in zip(sites, categoriseur.categoriser_lot(items), strict=True):
        site.categorie, site.declencheur, site.source = categorie, declencheur, source


def exporter_dataset(
    dossier: Path,
    reports: list[str],
    docs: pd.DataFrame,
    spans: pd.DataFrame,
    relations: pd.DataFrame,
    triplets: list[Triplet],
    episodes: list[Episode],
    fusion: bool,
) -> None:
    """Dossier autonome : les 3 tables du corpus restreintes aux documents traites, plus
    ``triplets.parquet`` (et ``episodes.parquet`` si fusion). Jointures par ``report`` et span_id.
    """
    import pandas as pd

    dossier.mkdir(parents=True, exist_ok=True)
    retenus = set(reports)
    tables: dict[str, pd.DataFrame] = {
        "document_metadata": docs[docs["report"].isin(retenus)],
        "spans": spans[spans["report"].isin(retenus)],
        "relations": relations[relations["report"].isin(retenus)],
        "triplets": pd.DataFrame(
            [
                {
                    "report": t.report,
                    "triplet_id": t.bacteriemie_id,
                    "begin": t.begin,
                    "end": t.end,
                    "bacteriemie_text": t.bacteriemie_text,
                    "negation": t.negation,
                    "episode_id": t.episode_id,
                    "bacterie_ids": [b.id for b in t.bacteries],
                    "bacterie_texts": [b.text for b in t.bacteries],
                    "site_ids": [s.id for s in t.sites],
                    "site_texts": [s.text for s in t.sites],
                    "site_labels": [s.label for s in t.sites],
                    "site_categories": [s.categorie for s in t.sites],
                    "site_sources": [s.source for s in t.sites],
                }
                for t in triplets
            ],
            columns=COLONNES_TRIPLETS,
        ),
    }
    if fusion:
        ep = pd.DataFrame(
            [
                {
                    **e.to_dict(),
                    "bacterie_ids": [b["id"] for b in e.bacteries],
                    "bacterie_texts": [b["text"] for b in e.bacteries],
                    "bacterie_especes": [b["espece"] for b in e.bacteries],
                }
                for e in episodes
            ],
            columns=COLONNES_EPISODES,
        )
        ep["bacterie_id"] = ep["bacterie_id"].astype("Int64")
        ep["site_id"] = ep["site_id"].astype("Int64")
        tables["episodes"] = ep
    for nom, df in tables.items():
        df.to_parquet(dossier / f"{nom}.parquet", index=False)
        logger.info("  dataset {} : {} lignes", nom, len(df))


def _repartition(valeurs: list[int], quoi: str) -> str:
    aucun = sum(1 for v in valeurs if v == 0)
    un = sum(1 for v in valeurs if v == 1)
    return f"aucun(e) {quoi} : {aucun} triplets | 1 {quoi} : {un} | plusieurs : {len(valeurs) - aucun - un}"


def generer_gold(
    split: str,
    max_docs: int = 0,
    doc_ids: list[str] | None = None,
    llm_sites: bool = True,
    fusion: bool = True,
    overwrite: bool = False,
    overwrite_cache: bool = False,
    dataset: bool = True,
) -> str:
    """Construit triplets et episodes d'un split, ecrit CAS, JSONL et parquet. Renvoie le resume."""
    docs, spans, relations = charger_tables(split)
    reports = filtrer(list(docs["report"]), doc_ids or [], max_docs)
    logger.info("{} documents retenus", len(reports))

    textes = dict(zip(docs["report"], docs["full_text"], strict=True))
    categoriseur = CategoriseurSite(
        use_llm=llm_sites,
        cache=config.CACHE_SITES_GOLD / f"{split}.tsv",
        reference=config.CACHE_REF_SITES_GOLD / f"{split}.tsv",
    )
    fusionneur = FusionneurEpisodes(split, overwrite_cache) if fusion else None
    phrases = segmenteur_phrases() if config.CORPUS_ACTIF.format == "brat" else None
    cas_entree = config.CAS_DIR / split.upper()
    cas_sortie = config.CAS_GOLD / split.upper()

    tous_triplets: list[Triplet] = []
    tous_episodes: list[Episode] = []
    echecs: list[str] = []
    sans_cas = 0
    for report in tqdm(reports, desc=f"Documents {split}", unit="doc", file=sys.stderr, dynamic_ncols=True):
        texte = textes[report]
        if phrases is None:
            triplets, niees = construire_triplets(report, spans, relations)
        else:
            triplets, niees = triplets_par_cooccurrence(report, spans, phrases(texte))
        logger.info("{} : {} triplets, {} mentions niees ou indeterminees", report, len(triplets), len(niees))
        categoriser_sites(categoriseur, report, texte, triplets)
        episodes = fusionneur.fusionner(report, texte, triplets, niees) if fusionneur else []

        cas_path = cas_entree / f"{report}.json"
        out_path = cas_sortie / f"{report}.json"
        if out_path.exists() and not overwrite:
            logger.warning("{} : sortie existante conservee (--overwrite pour ecraser)", out_path)
        elif phrases is not None:
            creer(report, texte, spans, triplets, episodes, out_path, fusion)
        elif not cas_path.exists():
            sans_cas += 1
        else:
            try:
                injecter(cas_path, texte, triplets, episodes, out_path, fusion)
            except ErreurMapping as exc:
                logger.error("Echec de mapping : {}", exc)
                echecs.append(report)
                continue
        tous_triplets.extend(triplets)
        tous_episodes.extend(episodes)

    ecrire_jsonl(config.GOLD / f"{split}_triplets.jsonl", [t.to_dict() for t in tous_triplets])
    if fusion:
        ecrire_jsonl(config.GOLD / f"{split}_episodes.jsonl", [e.to_dict() for e in tous_episodes])
    if dataset:
        traites = [r for r in reports if r not in echecs]
        exporter_dataset(
            config.DATASET_DIR / split, traites, docs, spans, relations, tous_triplets, tous_episodes, fusion
        )

    lignes = [
        f"Documents traites   : {len(reports) - len(echecs)}/{len(reports)}",
        f"Triplets            : {len(tous_triplets)}",
        f"  bacteries reliees : {_repartition([len(t.bacteries) for t in tous_triplets], 'bacterie')}",
        f"  sites relies      : {_repartition([len(t.sites) for t in tous_triplets], 'site')}",
        f"Sites categorises   : {categoriseur.compteurs} | appels LLM : {categoriseur.appels_llm}",
    ]
    if fusionneur:
        lignes += [
            f"Episodes            : {len(tous_episodes)}",
            f"  appels LLM fusion / cache : {fusionneur.appels_llm} / {fusionneur.hits_cache}",
            f"  docs en repli     : {len(fusionneur.docs_fallback)} {fusionneur.docs_fallback[:10]}",
        ]
    if sans_cas:
        lignes.append(f"CAS Inception absents ({cas_entree}) : {sans_cas} CR, gold produit sans CAS enrichi")
    if echecs:
        lignes.append(f"ECHECS de mapping CAS / PARHAF : {echecs}")
    if categoriseur.non_categorises:
        lignes.append("Sites non categorises :")
        lignes += [f"  {n:3d}  {txt}" for txt, n in sorted(categoriseur.non_categorises.items(), key=lambda x: -x[1])]
    return "\n".join(lignes)
