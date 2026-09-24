# Commandes Slurm de l'EDS. Sans cible : l'aide.
#   make pipeline MAX_DOCS=5
#   make pipeline CORPUS=parhaf SPLIT=dev OPTIONS="--systemes regles,ner"
#   make train FUSIONNER=Infection=Site

CORPUS ?= bacthub
SPLIT ?=
MAX_DOCS ?=
DOC_IDS ?=
MODEL_ID ?=
FUSIONNER ?=
OPTIONS ?=

HF_SPLIT := $(SPLIT)
export CORPUS HF_SPLIT MAX_DOCS DOC_IDS MODEL_ID

.DEFAULT_GOAL := help
.PHONY: help install archive pipeline gold train queue logs cancel

help:
	@echo "make install    installer le paquet cu6 dans l'environnement conda (une fois, puis apres chaque mise a jour)"
	@echo "make pipeline   vLLM + gold s'il manque + extraction, evaluation et page HTML"
	@echo "make gold       vLLM + regeneration du gold"
	@echo "make train      entrainement du NER"
	@echo "make queue      jobs en cours        make logs   suivre le dernier journal        make cancel   arreter les jobs cu6"
	@echo "make archive    cu6-eds.zip : les fichiers suivis par git, a importer sur l'EDS"
	@echo "Variables : CORPUS=bacthub|parhaf SPLIT= MAX_DOCS= DOC_IDS= MODEL_ID= FUSIONNER=Infection=Site OPTIONS=\"...\""

install:
	. slurm/commun.sh && "$$PYTHON" -m pip install --no-deps -e .

archive:
	git archive --format=zip -o cu6-eds.zip HEAD

pipeline:
	sbatch slurm/pipeline.sh $(OPTIONS)

gold:
	GOLD_SEUL=1 sbatch slurm/pipeline.sh

train:
	sbatch slurm/entrainement.sh $(if $(FUSIONNER),--fusionner $(FUSIONNER)) $(OPTIONS)

queue:
	squeue -u $$USER

logs:
	tail -f "$$(ls -t logs/*.out | head -n 1)"

cancel:
	scancel -u $$USER -n cu6-pipeline,cu6-entrainement
