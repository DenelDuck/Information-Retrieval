#!/bin/bash
#SBATCH --job-name=qwen_gen
#SBATCH --partition=csedu
#SBATCH --account=csedui00041
#SBATCH --qos=csedu-large
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/qwen_%j.out

set -euo pipefail
cd "$HOME/data/total-recall-qa"

DATASET="${1:-wiki1}"
METHOD="${2:-single_retrieval}"   # single_retrieval | deep_research
TAG="${3:-$(date +%m%d-%H%M)}"

export HF_HOME="$HOME/data/hf_cache"
export HF_DATASETS_CACHE="$HOME/data/hf_cache/datasets"
export UV_CACHE_DIR="$HOME/data/uv_cache"
export XDG_CACHE_HOME="$HOME/data/.cache"
export TMPDIR="$HOME/data/tmp"
export OPENAI_API_KEY="${OPENAI_API_KEY:-dummy}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs "$TMPDIR"

VPY="$HOME/data/total-recall-qa/venv/bin/python"

nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu \
           --format=csv -l 10 > "logs/gpu_${SLURM_JOB_ID}.csv" 2>&1 &
GPU_MON_PID=$!
trap 'kill $GPU_MON_PID 2>/dev/null || true' EXIT


case "$DATASET" in
  wiki1)
    DS=wikidata
    CORPUS="$HOME/shared/trqa/data/shared/corpus_wikipedia_en-20251001_rewritten_partial.jsonl"
    INDEX="$HOME/shared/trqa_experiments/indices/wiki_partial/e5_partial"
    QFILE="dataset/TRQA/Wiki1/test/queries_wiki1_test.jsonl"
    RELFILE="dataset/TRQA/Wiki1/test/trec_qrels_wiki1_test.txt"
    ;;
  ecommerce)
    DS=synthetic_ecommerce
    CORPUS="$HOME/shared/trqa/data/ecommerce/corpus_ecommerce_rewritten.jsonl"
    INDEX="$HOME/data/trqa_experiments/indices/ecommerce/e5"
    QFILE="dataset/TRQA/E-Commerce/test/queries_ecommerce_test.jsonl"
    RELFILE="dataset/TRQA/E-Commerce/test/trec_qrels_ecommerce_test.txt"
    ;;
  *) echo "usage: sbatch run_generation.sh {wiki1|ecommerce} [single_retrieval|deep_research]"; exit 1 ;;
esac

echo "=== dataset: $DATASET | method: $METHOD ==="
"$VPY" -V

"$VPY" c5_task_evaluation/run_evalution.py \
  --pipeline generation \
  --dataset "$DS" \
  --subset test \
  --retriever e5 \
  --retrieval_topk 10 \
  --generation_method "$METHOD" \
  --model Qwen/Qwen2.5-7B-Instruct \
  --index_dir "$INDEX" \
  --corpus_path "$CORPUS" \
  --dataset_file "$QFILE" \
  --qrel_file "$RELFILE" \
  --devices 0 \
  --run "phase1_gen_${METHOD}_${DATASET}_${TAG}"
