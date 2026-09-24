#!/bin/bash
#SBATCH --job-name=cu6-pipeline
#SBATCH --output=logs/pipeline_%j.out
#SBATCH --error=logs/pipeline_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --partition=gpuT4
#SBATCH --gres=gpu:t4:1

# Chaine CU6 sur l'EDS, dans un seul job et sur une seule carte : vLLM sert le LLM en arriere-plan,
# puis le gold est fabrique s'il manque et ``cu6 pipeline`` tourne (NER sur CPU, la carte est a vLLM).
# Le code de sortie est celui de la chaine.
#
# A lancer depuis la racine du depot, de preference par le Makefile :
#   make pipeline MAX_DOCS=5
#   sbatch slurm/pipeline.sh --systemes regles,ner
# Les arguments sont transmis a ``cu6 pipeline``. CORPUS, HF_SPLIT, MAX_DOCS et DOC_IDS sont lus
# dans l'environnement par ``cu6``. GOLD_SEUL=1 : regenerer le gold et s'arreter.
#
# vLLM : MODEL_ID, PORT, GPU_MEM_UTIL, MAX_MODEL_LEN, MAX_NUM_SEQS, QUANTIZATION (vide pour un
# modele deja quantifie), VLLM_EXTRA_ARGS (vide si la version de vLLM refuse ces options),
# ATTENTE_MAX_S. HF_TOKEN et HF_HOME sont ceux de l'environnement.

set -u
source "${SLURM_SUBMIT_DIR:-.}/slurm/commun.sh"

MODEL_ID="${MODEL_ID:-Qwen/Qwen3-8B}"
PORT="${PORT:-8000}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-2}"
QUANTIZATION="${QUANTIZATION-bitsandbytes}"
VLLM_EXTRA_ARGS="${VLLM_EXTRA_ARGS---enable-chunked-prefill --max-num-batched-tokens 2048}"
ATTENTE_MAX_S="${ATTENTE_MAX_S:-900}"
VLLM_LOG="logs/vllm_${SLURM_JOB_ID:-local}.log"

entete "LLM : $MODEL_ID (fenetre $MAX_MODEL_LEN) | options : $*"

export VLLM_LOG_LEVEL=WARNING
unset VLLM_ATTENTION_BACKEND
# shellcheck disable=SC2086
"$PYTHON" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_ID" --host 127.0.0.1 --port "$PORT" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS" \
    ${QUANTIZATION:+--quantization $QUANTIZATION} \
    --attention-backend TRITON_ATTN --enforce-eager \
    $VLLM_EXTRA_ARGS > "$VLLM_LOG" 2>&1 &
VLLM_PID=$!

arreter_vllm() {
    if kill -0 "$VLLM_PID" 2>/dev/null; then
        kill "$VLLM_PID" 2>/dev/null
        wait "$VLLM_PID" 2>/dev/null
    fi
}
trap arreter_vllm EXIT

echo "Attente de vLLM sur le port $PORT (max ${ATTENTE_MAX_S}s, journal : $VLLM_LOG)"
DEBUT=$(date +%s)
until curl -sf "http://127.0.0.1:${PORT}/v1/models" > /dev/null; do
    if ! kill -0 "$VLLM_PID" 2>/dev/null || [ $(($(date +%s) - DEBUT)) -ge "$ATTENTE_MAX_S" ]; then
        echo "vLLM indisponible :"
        tail -n 40 "$VLLM_LOG"
        exit 1
    fi
    sleep 10
done
echo "vLLM pret en $(($(date +%s) - DEBUT))s"

export VLLM_URL="http://127.0.0.1:${PORT}/v1"
export MODEL_NAME="$MODEL_ID"
export CUDA_VISIBLE_DEVICES=""

if [ "${GOLD_SEUL:-0}" = "1" ]; then
    "$CU6" gold
else
    "$CU6" gold --si-absent && "$CU6" pipeline "$@"
fi
CODE=$?
echo "Fin : $(date) | code $CODE"
exit $CODE
