# CU6 — triplets bactériémie / bactérie / site primaire

Ce dépôt extrait automatiquement, dans des comptes rendus d'hospitalisation (CR) en infectiologie,
un **triplet par épisode de bactériémie** :

| Élément | Exemple dans le texte |
|---------|-----------------------|
| la **bactériémie** (la mention qui l'atteste) | « hémocultures positives » |
| la ou les **bactéries** responsables (plusieurs si la bactériémie est polymicrobienne) | « E. coli » |
| le **site primaire** (porte d'entrée de l'infection) | « pyélonéphrite » |

Trois systèmes d'extraction lisent les mêmes CR, écrivent leurs résultats dans le même format et
sont évalués contre la même référence (le *gold*) :

| Système | Commande | Principe | Besoins |
|---------|----------|----------|---------|
| Règles | `cu6 regles` | moteur de règles ezannot (terminologies et règles dans des fichiers Excel) ; déterministe | aucun |
| NER | `cu6 ner` | modèle de reconnaissance d'entités EDS-NLP, puis liaison des entités d'une même phrase | un modèle, téléchargé automatiquement |
| LLM | `cu6 llm` | un appel par CR à un modèle servi localement par vLLM, réponse structurée | un serveur vLLM |

Cette branche est faite pour l'EDS : **aucun appel ne sort de la machine**. Le LLM est un serveur
vLLM local, et une adresse qui ne désigne pas la machine elle-même est refusée.

Deux corpus, choisis par `--corpus` :

| Corpus | Annotations | Splits | Source |
|--------|-------------|--------|--------|
| `bacthub` (défaut) | brat (`.txt` + `.ann`), sans relations | `train`, `test` (défaut) | dossier `data/dataset/{split}` de l'EDS ; **données patients** |
| `parhaf` | Inception, avec relations | `train` (défaut), `dev`, `test` | [PARHAF](https://huggingface.co/datasets/HealthDataHub/PARHAF-infectiology-annotated), public, téléchargé de Hugging Face |

Les deux suivent exactement la même chaîne : le format des annotations n'est connu que de
`src/cu6/corpus.py`, qui rend dans les deux cas les mêmes tables. Les règles d'annotation sont
celles du *Guide méthodologique d'annotation CU6* (PDF à la racine).

## Vocabulaire

| Terme | Sens |
|-------|------|
| CR | compte rendu d'hospitalisation, un document texte |
| split | partie d'un corpus (`train`, `dev`, `test`) |
| mention | passage du texte annoté : une bactériémie, une bactérie, un site |
| épisode | un épisode clinique de bactériémie ; plusieurs mentions d'un CR peuvent en décrire un seul |
| polymicrobien | épisode dû à plusieurs espèces de bactéries (« septicémie à Enterobacter aerogenes et Bacteroides fragilis ») ; l'épisode les garde toutes |
| gold | la référence : les épisodes attendus, tirés des annotations humaines |
| brat, Inception (CAS) | les deux logiciels d'annotation et leurs formats de fichier |
| vLLM | le serveur qui fait tourner le LLM sur la carte graphique de la machine |

## Installation

### Sur l'EDS (conda, Slurm)

Seul le code s'importe sur l'EDS. Depuis une machine qui a le dépôt :

```bash
make archive            # cu6-eds.zip : les fichiers suivis par git, quelques Mo, aucun modèle
```

Sur l'EDS, dans le dossier décompressé, avec l'environnement conda `annotate` existant :

```bash
conda activate annotate
make install            # pip install --no-deps -e . : installe la commande cu6 dans l'environnement
```

Les commandes `make` et les jobs Slurm prennent le `python` de l'environnement actif au moment de la
commande (voir `slurm/commun.sh`) : activer `annotate` avant chaque `make`, ou passer
`PYTHON=/chemin/vers/python`. Pour un environnement neuf, `pyproject.toml` liste les dépendances ; deux
ne sont pas sur PyPI :

```bash
pip install "promptify @ git+https://github.com/promptslab/Promptify.git"
pip install https://github.com/explosion/spacy-models/releases/download/fr_core_news_sm-3.8.0/fr_core_news_sm-3.8.0-py3-none-any.whl
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"
```

Rien de lourd ne voyage avec le code : le corpus PARHAF, les modèles NER
(`Stef500/ner-bacthub-cu6@v1`, `Stef500/ner-parhaf-cu6@v1`, environ 450 Mo chacun) et le LLM sont
téléchargés de Hugging Face au premier usage, dans le cache Hugging Face de l'EDS (`HF_HOME` pour le
déplacer, `HF_TOKEN` pour un dépôt privé). BactHub est déjà sur l'EDS, dans `data/dataset/`.

### En local (uv)

```bash
uv sync
uv run python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"
cp .env.example .env
```

Les commandes se lancent alors par `uv run cu6 ...`. Les systèmes Règles et NER, le gold PARHAF de
`train` et `dev` (fusions versionnées dans `caches/`) et l'évaluation tournent sans LLM.

## Démarrage rapide sur l'EDS

```bash
make pipeline MAX_DOCS=5          # valider la chaîne de bout en bout sur 5 CR de BactHub
make logs                         # suivre le job
make pipeline                     # les CR du split test de BactHub
make pipeline CORPUS=parhaf SPLIT=dev
```

Un seul job Slurm (`slurm/pipeline.sh`), une seule carte : vLLM démarre en arrière-plan, le gold est
fabriqué s'il manque, puis `cu6 pipeline` lance les trois extractions (NER sur CPU, la carte étant à
vLLM), l'évaluation et la page HTML. Le résultat se lit dans `output/{corpus}/{split}_eval.html`.

| Cible | Rôle |
|-------|------|
| `make pipeline` | vLLM + gold s'il manque + extractions, évaluation, page HTML |
| `make gold` | vLLM + régénération du gold |
| `make train` | entraînement du NER (`slurm/entrainement.sh`) |
| `make queue`, `make logs`, `make cancel` | jobs en cours, suivi du dernier journal, arrêt des jobs cu6 |
| `make install`, `make archive` | voir l'installation |

| Variable | Défaut | Rôle |
|----------|--------|------|
| `CORPUS` | `bacthub` | corpus |
| `SPLIT`, `MAX_DOCS`, `DOC_IDS` | | sélection des CR, comme les options de `cu6` |
| `MODEL_ID` | `Qwen/Qwen3-8B` | modèle servi par vLLM ; en changer suffit : `make pipeline MODEL_ID=Qwen/Qwen2.5-7B-Instruct` |
| `FUSIONNER` | | `make train` : labels à fusionner, ex. `Infection=Site` |
| `OPTIONS` | | options transmises à `cu6 pipeline` ou `cu6 entrainer`, ex. `OPTIONS="--systemes regles,ner"` |

Réglages de vLLM, lus dans l'environnement par `slurm/pipeline.sh` : `PORT` (8000), `GPU_MEM_UTIL`
(0.85), `MAX_MODEL_LEN` (16384), `MAX_NUM_SEQS` (2), `QUANTIZATION` (`bitsandbytes` ; vide pour un
modèle déjà quantifié), `VLLM_EXTRA_ARGS` (vide si la version de vLLM refuse le prefill par
morceaux), `ATTENTE_MAX_S` (900). Journaux : `logs/pipeline_<job>.out`, `logs/vllm_<job>.log`.

Référence PARHAF, obtenue en local avec gpt-5 sur les 10 premiers CR de `dev` (F1 `triplet_strict`,
variante `tous`) : Règles 0,762, NER 0,857, LLM 1,000. Règles et NER doivent donner les mêmes
scores ici ; le score LLM dépend du modèle local.

## Les commandes

`cu6 -h` liste les commandes, `cu6 <commande> -h` détaille une commande. `--corpus` se place avant
le nom de la commande : `cu6 --corpus parhaf pipeline --split dev`.

Options de sélection des CR, communes à `pipeline`, `regles`, `ner` et `llm` :

| Option | Défaut | Rôle |
|--------|--------|------|
| `--split` | `test` (bacthub), `train` (parhaf) | partie du corpus |
| `--max-docs N` | `0` | ne traiter que les N premiers CR ; `0` = tous |
| `--doc-ids a,b` | vide | ne traiter que les CR dont l'identifiant contient l'un de ces fragments ; prioritaire sur `--max-docs` |
| `--seulement-gold` / `--tous-les-cr` | `--seulement-gold` | par défaut, seuls les CR présents dans le gold du split sont traités, les autres ne pouvant pas être évalués |

### cu6 pipeline

Enchaîne extraction par chaque système, évaluation et page HTML.

```bash
cu6 pipeline --max-docs 10
cu6 pipeline --systemes regles,ner
cu6 pipeline --sans-extraction      # réévaluer des prédictions déjà produites
```

| Option | Défaut | Rôle |
|--------|--------|------|
| `--systemes` | `regles,ner,llm` | systèmes à lancer, séparés par des virgules |
| `--model-path` | modèle du corpus | modèle NER (voir plus bas) |
| `--overwrite-cache` | non | système LLM : refaire les appels même si la réponse est en cache |
| `--llm` / `--no-llm` | `--no-llm` | évaluation : autoriser un appel LLM pour une bactérie ou un site inconnus des lexiques |
| `--sans-extraction` | non | évaluer les prédictions déjà présentes |
| `--sans-viz` | non | ne pas générer la page HTML |

Avec `--max-docs` ou `--doc-ids`, l'évaluation se restreint d'elle-même aux CR traités.

### cu6 regles, cu6 ner, cu6 llm

Chaque système seul, avec les options de sélection des CR. Sortie :
`output/{corpus}/{split}_predictions_{regles|ner|llm}.jsonl`.

| Option | Commande | Rôle |
|--------|----------|------|
| `--model-path` | `ner` | dossier d'un modèle EDS-NLP, ou dépôt Hugging Face `proprietaire/nom@revision` |
| `--overwrite-cache` | `llm` | rappeler le modèle même si la réponse du CR est déjà en cache |

Modèle NER par défaut : `artifacts/{corpus}/model-last` s'il existe (modèle entraîné ici par
`cu6 entrainer`), sinon le dépôt Hugging Face du corpus, téléchargé une fois. Un modèle s'applique à
l'autre corpus par `--model-path` : les labels `Site` (PARHAF) et `Site_primaire` (BactHub) sont
reliés de la même façon, `Site_secondaire` n'est jamais un site primaire.

Les trois systèmes produisent des **épisodes** : Règles et NER regroupent leurs mentions par
catégorie de site, à défaut par espèce (`extraction/fusion.py`) ; le LLM reçoit la consigne de rendre
un triplet par épisode.

### cu6 gold

Construit la référence à partir des annotations humaines. À lancer une fois par split, avant toute
évaluation (`make pipeline` le fait si le gold manque).

1. Un triplet par mention de bactériémie confirmée. PARHAF : avec les bactéries et les sites que les
   annotateurs y ont reliés. BactHub, annoté sans relations : avec les bactéries et les sites
   (`Site_primaire`, `Infection`) de la même phrase ; un site `Indirect` d'une phrase sans
   bactériémie rejoint les triplets dont une bactérie est de la même espèce qu'une bactérie de sa
   phrase ; `Site_secondaire` est exclu.
2. Chaque site reçoit une catégorie anatomique.
3. Un LLM regroupe les mentions qui décrivent le même épisode clinique. Si le CR dépasse la fenêtre
   du modèle, il est réduit aux paragraphes annotés ; si la réponse reste invalide, chaque mention
   forme son propre épisode (`docs en repli` dans le résumé).
   L'épisode reçoit toutes les bactéries reliées à ses mentions, une par espèce : la liste vient des
   annotations, pas de la réponse du LLM, et ne dépend donc pas de l'âge du cache.
4. Un fichier Inception par CR, pour la relecture : export PARHAF enrichi s'il est présent, fichier
   créé depuis les mentions pour BactHub. Il porte le format de la plateforme d'annotation :
   - sur chaque mention (`CONCEPT`) : `ELEMENT_EPISODE` (numéro d'épisode, 0 hors épisode),
     `ELEMENT_TRIPLET` (numéro du triplet dans l'épisode) et `PRINCIPALE = Retenue_pour_triplet` sur
     l'ancre, les bactéries et le site retenus ;
   - un calque `EPISODE_n` par épisode (un triplet par entrée) et un calque `EPISODE_n_GOLD`
     (`triplet_gold`, `bacteries_espece`, `site_categorie`, `polymicrobien`, `justification`).

   Une mention ne porte qu'un numéro de triplet : une bactérie ou un site relié à deux triplets est
   copié (mêmes positions, `COPIE_DE` = id d'origine) et la relation du second triplet pointe vers la
   copie. Ces copies n'existent pas dans l'annotation humaine : `corpus.tables_depuis_cas` les écarte
   et ramène leurs relations à la mention d'origine, si bien que des tables tirées des CAS enrichis
   restent identiques à celles des exports d'origine.

Après relecture dans Inception, le gold corrigé se relit depuis les CAS :

```bash
uv run python -m cu6.gold.depuis_cas data/gold/parhaf/cas/DEV data/gold/parhaf/dev_episodes_cas.jsonl
uv run cu6 --corpus parhaf evaluer --split dev --gold data/gold/parhaf/dev_episodes_cas.jsonl
```

Pour PARHAF, les regroupements de `train` et `dev` faits par gpt-5 sont versionnés dans `caches/` et
servent de référence quel que soit le modèle local : le gold PARHAF reste celui des scores publiés.

| Option | Défaut | Rôle |
|--------|--------|------|
| `--split`, `--max-docs`, `--doc-ids` | | comme plus haut ; avec un échantillon, le gold du split est réécrit avec ces seuls CR |
| `--si-absent` | non | ne rien faire si le gold du split existe déjà |
| `--llm-sites` / `--no-llm-sites` | oui | appeler le LLM pour un site que ni le lexique ni les tables ne savent classer |
| `--fusion` / `--no-fusion` | oui | regrouper les mentions en épisodes ; sans fusion, pas de fichier `_episodes.jsonl` |
| `--overwrite` / `--no-overwrite` | non | réécrire les fichiers Inception de sortie déjà présents |
| `--overwrite-cache` | non | refaire les appels LLM de fusion |
| `--dataset` / `--no-dataset` | oui | écrire aussi le jeu de données parquet |

**Le split `test` de PARHAF** n'est pas publié sur Hugging Face : il se demande aux mainteneurs de
PARHAF. Selon ce que vous obtenez :

- un accès au split sur Hugging Face : renseignez `HF_TOKEN`, rien d'autre ;
- trois fichiers parquet : déposez-les dans `data/parhaf/test/` sous les noms
  `document_metadata.parquet`, `spans.parquet`, `relations.parquet` ;
- les exports Inception (archive `inception-CU6.zip`) : décompressez-la dans `data/` ; le code en tire
  les tables parquet au premier usage.

### cu6 evaluer, cu6 visualiser

`evaluer` compare les prédictions au gold et écrit `output/{corpus}/{split}_eval.json` et un rapport
`{split}_eval_{systeme}.md` par système. `visualiser` en tire la page `{split}_eval.html` : scores,
puis, CR par CR, le texte surligné et l'appariement gold / prédictions.

| Option de `evaluer` | Défaut | Rôle |
|---------------------|--------|------|
| `--split` | split par défaut du corpus | split évalué |
| `--llm` / `--no-llm` | `--no-llm` | autoriser un appel LLM pour les valeurs inconnues des lexiques |
| `--docs-predits` | non | ne garder du gold que les CR traités par chaque système ; à utiliser après une extraction partielle |
| `--gold CHEMIN` | `data/gold/{corpus}/{split}_episodes.jsonl` | autre fichier gold |
| `--pred CHEMIN` | tous les `output/{corpus}/{split}_predictions_*.jsonl` | fichier de prédictions ; option répétable |

### cu6 entrainer

Entraîne le modèle NER sur le corpus, à part de la chaîne d'extraction (`src/cu6/entrainement.py`).
Sur l'EDS : `make train`, `make train CORPUS=parhaf`, `make train FUSIONNER=Infection=Site`.

1. Les annotations de `train` et du split de validation (`dev` pour PARHAF, `test` pour BactHub qui
   n'a pas de `dev`) sont exportées en brat dans `data/entrainement/{corpus}/`. Labels : `Bacteriemie`,
   `Bacteriemie_niee` (mention absente ou indéterminée), `Bacterie`, `Infection`, et `Site` ou
   `Site_primaire` / `Site_secondaire` selon le corpus.
2. `edsnlp.train` est lancé sur `src/cu6/ressources/entrainement.yml` (CamemBERT, CNN, CRF).
3. Le modèle est écrit dans `artifacts/{corpus}/model-last`, que `cu6 ner` et `cu6 pipeline` prennent
   ensuite par défaut pour ce corpus.

| Option | Défaut | Rôle |
|--------|--------|------|
| `--fusionner LABEL=CIBLE` | | renommer un label avant l'entraînement ; répétable. `Infection=Site` donne un modèle qui ne distingue plus l'infection du site, `Site_primaire=Site` aligne BactHub sur PARHAF |
| `--max-steps` | `1000` | nombre de pas |
| `--seed` | `42` | graine |

Pour BactHub, le split de validation est aussi celui de l'évaluation : les scores de validation de
l'entraînement sont donc optimistes. Le modèle enregistré est celui du dernier pas, pas le meilleur
sur la validation, ce qui limite l'effet sans l'annuler.

### Journal

Chaque commande écrit son déroulement complet (niveau DEBUG : consignes envoyées au LLM, réponses,
décisions par CR) dans `output/logs/cu6.log`, avec rotation. La console reste au niveau `INFO` ;
pour le changer : `cu6 --log-level DEBUG regles`. Format et rotation se règlent dans
`src/cu6/config.py`.

## Données patients

BactHub contient des données patients. Ce qui en dérive reste sur l'EDS et n'entre jamais dans git
(`.gitignore`) : `data/`, `output/` (la page HTML et le journal contiennent le texte des CR),
`caches/local/`, `artifacts/`, `logs/`. `make archive` n'emporte que les fichiers suivis par git.

## Dossiers et fichiers

```
src/cu6/
  cli.py              commande cu6 et ses sous-commandes
  config.py           corpus, tous les chemins du projet, lecture du .env, journalisation
  corpus.py           lecture des corpus (brat, PARHAF) sous une forme commune, sélection des CR, JSONL
  texte.py            utilitaires de texte
  llm_client.py       unique point d'appel au LLM (serveur vLLM local)
  entrainement.py     entraînement du NER : export brat, edsnlp.train
  extraction/
    regles.py         système Règles : chargement du moteur ezannot, extraction
    regles_custom.py  règles écrites en Python, communes aux systèmes Règles et NER
    ner.py            système NER : chargement du modèle, liaison des entités, extraction
    llm.py            système LLM : consigne, schéma de réponse, cache par CR
    fusion.py         commun Règles / NER : regroupe les mentions en épisodes, écrit les prédictions
  normalisation/
    bacterie.py       ramène une mention de bactérie à son espèce (« E. coli » -> « escherichia coli »), découpe « X et Y »
    site.py           ramène un site à l'une des 16 catégories anatomiques
  gold/               episodes.py, cas.py (fichiers Inception), depuis_cas.py (gold relu dans Inception), generer.py (commande cu6 gold)
  evaluation/         metriques.py (appariement, P/R/F1, rapports), rapport_html.py
  ressources/         données lues par le code
  vendor/ezannot/     moteur de règles ezannot, bibliothèque tierce copiée telle quelle
slurm/                commun.sh (interpréteur conda), pipeline.sh, entrainement.sh
Makefile              commandes Slurm
caches/               réponses LLM de référence (PARHAF, gpt-5), versionnées, jamais modifiées ici
tests/
```

`src/cu6/ressources/` — pour faire évoluer les règles, remplacez un fichier en gardant son nom :

| Fichier | Contenu |
|---------|---------|
| `schema.xlsx` | types d'entités et de relations connus du moteur de règles |
| `terminologie.xlsx`, `terminologie_negation.xlsx` | expressions à repérer dans le texte ; expressions de négation |
| `regles.xlsx` | règles qui ajoutent, retirent ou relient des entités |
| `sections.pickle` | titres de section des CR |
| `terminologie.md` | espèces bactériennes, source de la normalisation des bactéries |
| `categories_sites.tsv`, `categories_infections.tsv` | expression -> catégorie anatomique, pour ce que le lexique ne reconnaît pas |
| `entrainement.yml` | configuration de l'entraînement du NER |

**Caches LLM.** `caches/` est la référence versionnée, produite par gpt-5 sur PARHAF : elle est lue,
jamais modifiée. Tout ce qu'un run écrit va dans `caches/local/{corpus}/`, ignoré par git.

| Élément | Lecture | Écriture |
|---------|---------|----------|
| `extraction_llm/{split}/{CR}.json`, réponse du système LLM pour un CR | cache local, si le modèle est le même | local |
| `fusion_episodes/{split}/{CR}.json`, regroupement en épisodes d'un CR (gold) | cache local du même modèle, sinon la référence quel que soit son modèle | local |
| `bacteries_llm.tsv`, `sites_gold_llm/{split}.tsv`, `sites_predictions_llm.tsv` | référence puis local | local |

Le système LLM est le système évalué : il ne relit donc jamais les réponses de gpt-5. Changer de
modèle local invalide les `.json` locaux, qui sont redemandés. Les `.tsv` se corrigent à la main.

Non versionnés, créés sur la machine (emplacements déclarés dans `src/cu6/config.py`) :

| Chemin | Contenu | Origine |
|--------|---------|---------|
| `data/dataset/{split}/` | BactHub : un `.txt` et un `.ann` par CR (`BACTHUB_DIR` pour un autre dossier de `data/`) | EDS |
| `data/parhaf/{split}/` | PARHAF : `document_metadata.parquet`, `spans.parquet`, `relations.parquet` | téléchargé de Hugging Face au premier usage |
| `data/inception-CU6/{TRAIN,DEV,TEST}/` | exports Inception de PARHAF, facultatifs | mainteneurs de PARHAF |
| `data/gold/{corpus}/` | `{split}_episodes.jsonl` (lu par l'évaluation), `{split}_triplets.jsonl`, `cas/` (fichiers Inception de relecture), `dataset/` (parquet) | `cu6 gold` |
| `data/entrainement/{corpus}/` | brat d'entraînement | `cu6 entrainer` |
| `output/{corpus}/` | prédictions, évaluations, page HTML ; `output/logs/cu6.log` | les autres commandes |
| `artifacts/{corpus}/model-last/` | modèle NER entraîné ici, facultatif | `cu6 entrainer` |

## Formats

Les `.jsonl` contiennent un objet JSON par ligne.

**Prédictions** — `output/{corpus}/{split}_predictions_{systeme}.jsonl`, une ligne par triplet :

```json
{"report": "MALADIES-INFECTIEUSES-00563_CRH", "index": 0, "bacteriemie": "Hémocultures",
 "bacterie_text": "Streptococcus pneumoniae", "bacteries_text": ["Streptococcus pneumoniae"],
 "site_text": "pneumopathie",
 "evidence": "- Hémocultures prélevées aux urgences : 2 séries sur 2 positives à Streptococcus pneumoniae.",
 "begin": 3041, "end": 3053, "model": "regles"}
```

`bacteries_text` liste toutes les bactéries de l'épisode (plusieurs si polymicrobien, liste vide si
aucune) et `bacterie_text` répète la première ; `site_text` vaut `null` si rien n'a été trouvé ; `evidence` est la phrase
source ; `begin` et `end` situent la mention dans le texte (absents pour le système LLM). Un CR
traité sans triplet donne `{"report": "...", "vide": true}` ; les CR en échec sont listés dans
`..._erreurs.jsonl`.

**Gold** — `data/gold/{corpus}/{split}_episodes.jsonl`, une ligne par épisode : `report`,
`episode_id`, `mention_ids` et `mention_texts` (mentions regroupées), `bacteries` (une entrée `id`,
`text`, `espece` par espèce de l'épisode), `polymicrobien` (au moins deux espèces), `bacterie_text` et
`bacterie_id` (la première de la liste), `site_text`, `site_categorie`, `justification` (phrase du
LLM), `source` (`llm`, ou `fallback` si le regroupement
a échoué : chaque mention forme alors son propre épisode).

## Comment l'évaluation compare

Les textes ne sont pas comparés tels quels : « E. coli » et « Escherichia coli » désignent la même
bactérie. Gold et prédictions sont normalisés de la même façon :

- **bactérie** -> espèce (`escherichia coli`). Un genre seul, un groupe (BGN, SCN) ou un marqueur
  de résistance ne désigne pas une espèce : il vaut `non-categorise` ;
  un épisode polymicrobien vaut l'ensemble de ses espèces
  (`bacteroides fragilis + enterobacter aerogenes`), qui doit être retrouvé en entier : ni une espèce
  de moins, ni une de plus. Une mention « X et Y » est découpée, un groupe (BGN) s'efface devant une
  espèce du même épisode, et `salmonella enterica` devant un de ses sérovars ;
- **site** -> une des 15 catégories : urinaire, digestif, respiratoire, osteo-articulaire,
  neuro-meninge, orl-stomato, peau-parties-molles, cardiaque, vasculaire, dispositif, genital,
  systemique, oculaire, obstetrical-neonatal, autre.

L'ordre est : lexique, puis tables, puis cache LLM, puis appel LLM si `--llm`. Deux valeurs absentes
sont égales (le système n'a rien inventé) ; une valeur absente n'égale pas une valeur présente ;
`non-categorise` n'égale rien, pas même lui-même.

Dans chaque CR, épisodes gold et épisodes prédits sont appariés au mieux (2 points si la bactérie
est égale, 1 point si le site l'est). Précision, rappel et F1 sont mesurés sur trois critères,
`triplet_strict` (bactérie et site égaux sur la même paire), `bacterie`, `site`, et pour deux
variantes : `tous` les épisodes gold, ou les seuls `complets` (avec bactérie et site). Le triplet
étant l'intersection des deux autres critères, son score ne peut dépasser le plus faible des deux.

## Le LLM local

`src/cu6/llm_client.py` est le seul point d'appel. Un modèle de 7-8B suit moins bien une consigne
qu'un grand modèle ; chaque appel :

- demande une sortie guidée par le schéma JSON ; si le serveur la refuse, le schéma est écrit dans
  la consigne, et ce refus est retenu pour la suite ;
- mesure son budget de sortie : vLLM refuse un appel dont consigne et réponse dépassent la fenêtre
  du modèle, le budget est donc borné par la place que la consigne laisse ;
- valide la réponse et, si elle est invalide, relance une fois en donnant les erreurs ; une réponse
  tronquée n'est pas relancée, le message dit quel réglage augmenter ;
- retire le raisonnement `<think>` d'un modèle à raisonnement. Par défaut la réflexion est coupée
  (`LLM_REFLEXION=0`) : les réponses sont courtes et ne sont pas tronquées.

## Configuration (.env ou environnement)

| Variable | Défaut | Rôle |
|----------|--------|------|
| `CORPUS` | `bacthub` | corpus |
| `BACTHUB_DIR` | `dataset` | dossier brat de BactHub, sous `data/` |
| `VLLM_URL` | `http://127.0.0.1:8000/v1` | serveur vLLM ; fixé par le job Slurm |
| `MODEL_NAME` | `Qwen/Qwen3-8B` | modèle servi ; fixé par le job Slurm depuis `MODEL_ID` |
| `VLLM_MAX_TOKENS` | `4000` | plafond de sortie d'un appel |
| `LLM_REFLEXION` | `0` | `1` : laisser un modèle à raisonnement réfléchir (prévoir `VLLM_EXTRA_ARGS="--reasoning-parser qwen3"` et un plafond de sortie plus haut) |
| `VLLM_HOTES_AUTORISES` | | hôtes acceptés en plus de la machine elle-même, si vLLM tourne sur un autre nœud de l'EDS |
| `NER_MODEL_PATH` | modèle du corpus | modèle NER |
| `HF_TOKEN`, `HF_HOME` | | jeton et cache Hugging Face |

Les options `--split`, `--max-docs`, `--doc-ids`, `--seulement-gold` et `--overwrite-cache` ont
aussi une variable (`HF_SPLIT`, `MAX_DOCS`, `DOC_IDS`, `SEULEMENT_GOLD`, `OVERWRITE_CACHE`) ;
l'option passée en ligne de commande l'emporte.

## Développement

uv n'existe pas sur l'EDS : le développement et les tests se font en local.

```bash
uv run pytest                                        # ni réseau, ni données, ni modèle requis
uv run pytest --cov=cu6 --cov-report=term-missing    # couverture
uv run ruff check --fix src tests && uv run ruff format src tests
uv run pre-commit install                            # une fois : ces contrôles à chaque commit
```

Conventions : identifiants et docstrings en français, annotations de type partout, journalisation
par loguru, corpus et chemins centralisés dans `config.py`. Les tests interdisent tout appel LLM ou
réseau réel et n'écrivent que dans leur dossier temporaire (voir `tests/conftest.py`).

## Problèmes fréquents

| Message ou symptôme | Cause et solution |
|---------------------|-------------------|
| `Gold episodes absent`, ou `Fichier absent : ..._episodes.jsonl` | le gold du split n'existe pas : `cu6 gold`, ou `make gold` |
| `Dossier brat absent` | BactHub n'est pas dans `data/dataset/{split}` : déplacer les données ou régler `BACTHUB_DIR` |
| `le corpus bacthub a les splits train, test` | `--split dev` n'existe que pour PARHAF : ajouter `--corpus parhaf` |
| `VLLM_URL=... : hote ... refuse` | l'adresse du LLM ne désigne pas la machine : seul un serveur local est permis (`VLLM_HOTES_AUTORISES` pour un autre nœud de l'EDS) |
| `vLLM indisponible` dans le journal du job | lire `logs/vllm_<job>.log` : mémoire insuffisante (baisser `MAX_MODEL_LEN`), option refusée (`VLLM_EXTRA_ARGS=""`), modèle non téléchargeable (`HF_TOKEN`) |
| `Reponse tronquee` | augmenter `VLLM_MAX_TOKENS`, ou `MAX_MODEL_LEN` si la fenêtre est pleine |
| `docs en repli` non vide dans le résumé de `cu6 gold` | le regroupement LLM de ces CR a échoué : ils ont un épisode par mention ; le journal donne la raison |
| `Modele introuvable` | le chemin passé à `--model-path` n'existe pas |
| `Depot Hugging Face ... introuvable ou prive` | dépôt inexistant, ou privé sans jeton : renseigner `HF_TOKEN`, ou passer un dossier local |
| `Aucun CAS dans ... : split ni publie sur le Hub ni exporte d'Inception` | le split `test` de PARHAF n'est pas public : voir [cu6 gold](#cu6-gold) |
| `Resource punkt not found` | relancer la ligne `nltk.download` de l'installation |
| scores très bas après un essai avec `--max-docs` | évaluation lancée sans `--docs-predits` : le reste du gold compte comme oublié |

## Licence

Ce dépôt est publié sous licence [CC-BY-4.0](LICENSE), comme le corpus
[PARHAF](https://huggingface.co/datasets/HealthDataHub/PARHAF-infectiology-annotated) dont il
dérive. Le code d'ezannot copié dans `src/cu6/vendor/ezannot/` garde sa propre licence
(Apache-2.0, voir [son fichier LICENSE](src/cu6/vendor/ezannot/LICENSE)).
