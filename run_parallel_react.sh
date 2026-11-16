#!/bin/bash
#SBATCH --job-name=parallel_react
#SBATCH --partition=csedu
#SBATCH --account=csedui00041
#SBATCH --qos=csedu-large
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=logs/parallel_react_%j.out

# Parallel ReAct (Phase 2): breadth-first retrieval.
#
# At each step the model may emit several independent Search[...] actions in
# one Action block, e.g.
#   Action 1: Search[A]; Search[B]; Search[C]
# All queries in the block are retrieved with one batch_search call (batched
# encoder forward pass + one FAISS search for dense retrievers), and all
# observations are returned in the same prompt turn.
#
# Usage:
#   sbatch run_parallel_react.sh wiki1
#   sbatch run_parallel_react.sh ecommerce
#   sbatch run_parallel_react.sh wiki1 1112-1200 4 10 20
#     arg 3 = max parallel queries per step (default 3)
#     arg 4 = max agent iterations (default 10)
#     arg 5 = optional query limit for a pilot run (default: all)
#
# Output:
#   run_output/phase2_parallel_react_<dataset>_<tag>/<subset_name>/generation_deep_research_parallel_react/
#
# Context note: each step inserts up to max_queries * retrieval_topk documents.
# With 3 queries x 3 docs x 10 steps this stays comfortably inside Qwen2.5's
# 32k context. Raise --parallel_max_queries carefully; observations accumulate.

set -euo pipefail
cd "$HOME/data/total-recall-qa"

DATASET="${1:-wiki1}"
TAG="${2:-$(date +%m%d-%H%M)}"
MAXQ="${3:-3}"
MAXITER="${4:-10}"
LIMIT="${5:-}"

export OPENAI_API_KEY=dummy
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="$HOME/data/hf_cache"
export HF_DATASETS_CACHE="$HOME/data/hf_cache/datasets"
export TMPDIR="$HOME/data/tmp"
mkdir -p logs "$TMPDIR"

VPY="$HOME/data/total-recall-qa/venv/bin/python"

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
  *)
    echo "usage: sbatch run_parallel_react.sh {wiki1|ecommerce} [tag] [max_parallel_queries] [max_iter]"
    exit 1
    ;;
esac

echo "=== Parallel ReAct | dataset: $DATASET | tag: $TAG | max_queries: $MAXQ | max_iter: $MAXITER | limit: ${LIMIT:-all} ==="
echo "=== index: $INDEX ==="
"$VPY" -V

[[ -f "$INDEX/e5_Flat.index" ]] || { echo "ERROR: missing $INDEX/e5_Flat.index"; exit 1; }
[[ -f "$CORPUS" ]]             || { echo "ERROR: missing $CORPUS"; exit 1; }
[[ -f "$QFILE" ]]              || { echo "ERROR: missing $QFILE"; exit 1; }
[[ -f "$RELFILE" ]]            || { echo "ERROR: missing $RELFILE"; exit 1; }

"$VPY" c5_task_evaluation/run_evalution.py \
  --pipeline generation \
  --dataset "$DS" \
  --subset test \
  --retriever e5 \
  --retrieval_topk 3 \
  --retrieval_eval_ks 3 10 100 1000 \
  --generation_method deep_research \
  --deep_research_model parallel_react \
  --parallel_max_queries "$MAXQ" \
  --max_iter "$MAXITER" \
  --model Qwen/Qwen2.5-7B-Instruct \
  --index_dir "$INDEX" \
  --corpus_path "$CORPUS" \
  --dataset_file "$QFILE" \
  --qrel_file "$RELFILE" \
  --devices 0 \
  ${LIMIT:+--limit "$LIMIT"} \
  --run "phase2_parallel_react_${DATASET}_${TAG}"
