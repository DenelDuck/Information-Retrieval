#!/bin/bash
#SBATCH --job-name=e5_retrieval
#SBATCH --partition=csedu
#SBATCH --account=csedui00041
#SBATCH --qos=csedu-large
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/e5_%j.out

# Usage:
#   sbatch run_e5.sh wiki1
#   sbatch run_e5.sh ecommerce
#
# Results:
#   run_output/phase1_e5_wiki1/wikidata_test/retrieval_e5/
#   run_output/phase1_e5_ecommerce/synthetic_ecommerce_test/retrieval_e5/

set -euo pipefail
cd "$HOME/data/total-recall-qa"

DATASET="${1:-wiki1}"

# --- caches on /vol (home quota is too small) ---
export HF_HOME="$HOME/data/hf_cache"
export HF_DATASETS_CACHE="$HOME/data/hf_cache/datasets"
export UV_CACHE_DIR="$HOME/data/uv_cache"
export XDG_CACHE_HOME="$HOME/data/.cache"
export TMPDIR="$HOME/data/tmp"

# pyserini builds an OpenAI client at import time and needs a key to exist
export OPENAI_API_KEY="${OPENAI_API_KEY:-dummy}"

mkdir -p logs "$HF_DATASETS_CACHE" "$TMPDIR"

VPY="$HOME/data/total-recall-qa/venv/bin/python"

case "$DATASET" in
  wiki1)
    DS=wikidata
    CORPUS="$HOME/shared/trqa/data/shared/corpus_wikipedia_en-20251001_rewritten_partial.jsonl"
    INDEX="$HOME/shared/trqa_experiments/indices/wiki_partial/e5_partial"
    QFILE="dataset/TRQA/Wiki1/test/queries_wiki1_test.jsonl"
    RELFILE="dataset/TRQA/Wiki1/test/trec_qrels_wiki1_test.txt"
    RUN=phase1_e5_wiki1
    ;;
  ecommerce)
    DS=synthetic_ecommerce
    CORPUS="$HOME/shared/trqa/data/ecommerce/corpus_ecommerce_rewritten.jsonl"
    INDEX="$HOME/data/trqa_experiments/indices/ecommerce/e5"
    QFILE="dataset/TRQA/E-Commerce/test/queries_ecommerce_test.jsonl"
    RELFILE="dataset/TRQA/E-Commerce/test/trec_qrels_ecommerce_test.txt"
    RUN=phase1_e5_ecommerce
    ;;
  *)
    echo "usage: sbatch run_e5.sh {wiki1|ecommerce}"
    exit 1
    ;;
esac

echo "=== dataset: $DATASET ==="
echo "=== index:   $INDEX ==="
echo "=== corpus:  $CORPUS ==="
"$VPY" -V

[[ -f "$INDEX/e5_Flat.index" ]] || { echo "ERROR: missing $INDEX/e5_Flat.index"; exit 1; }
[[ -f "$CORPUS" ]]             || { echo "ERROR: missing $CORPUS"; exit 1; }
[[ -f "$QFILE" ]]              || { echo "ERROR: missing $QFILE"; exit 1; }
[[ -f "$RELFILE" ]]            || { echo "ERROR: missing $RELFILE"; exit 1; }

"$VPY" c5_task_evaluation/run_evalution.py \
  --pipeline retrieval \
  --dataset "$DS" \
  --subset test \
  --retriever e5 \
  --retrieval_eval_ks 3 10 100 1000 \
  --index_dir "$INDEX" \
  --corpus_path "$CORPUS" \
  --dataset_file "$QFILE" \
  --qrel_file "$RELFILE" \
  --devices 0 \
  --run "$RUN"
