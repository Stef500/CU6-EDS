#!/bin/bash
#SBATCH --job-name=cu6-entrainement
#SBATCH --output=logs/entrainement_%j.out
#SBATCH --error=logs/entrainement_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --partition=gpuT4
#SBATCH --gres=gpu:t4:1

# Entrainement du NER sur le corpus (CORPUS, defaut bacthub) ; modele dans artifacts/{corpus}/model-last.
#   make train FUSIONNER=Infection=Site
#   sbatch slurm/entrainement.sh --max-steps 2000
# Les arguments sont transmis a ``cu6 entrainer``.

set -u
source "${SLURM_SUBMIT_DIR:-.}/slurm/commun.sh"

entete "options : $*"
"$CU6" entrainer "$@"
CODE=$?
echo "Fin : $(date) | code $CODE"
exit $CODE
