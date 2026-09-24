# Commun aux jobs Slurm : interpreteur de l'environnement conda et en-tete du journal.
# L'interpreteur est celui de l'environnement actif (Slurm transmet l'environnement de la
# soumission) ; PYTHON=... le remplace.

PYTHON="${PYTHON:-$(command -v python)}"
[ -n "$PYTHON" ] || { echo "python introuvable : activer l'environnement conda ou passer PYTHON=..." >&2; exit 1; }
CU6="$(dirname "$PYTHON")/cu6"

mkdir -p logs

entete() {
    echo "Job ${SLURM_JOB_ID:-local} | ${SLURM_NODELIST:-$(hostname)} | $(date)"
    echo "Corpus : ${CORPUS:-bacthub} | $*"
    nvidia-smi
}
