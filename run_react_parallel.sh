#!/bin/bash
#SBATCH --job-name=react_par
#SBATCH --partition=csedu
#SBATCH --account=csedui00041
#SBATCH --qos=csedu-large
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=20G
#SBATCH --time=12:00:00
#SBATCH --output=logs/react_parallel_%j.out

# Phase 2: ReAct with parallel sub-queries (Search[q1 ## q2]) with E5 + Qwen2.5-7B-Instruct (4-bit).
# Same settings as run_react.sh (phase 1 baseline) except --deep_research_model react_parallel.
#
# Usage:
#   sbatch run_react_parallel.sh wiki1
#   sbatch run_react_parallel.sh ecommerce
#   sbatch run_react_parallel.sh wiki1 1112-1200      # explicit run tag (for resuming)
#   MAX_SUBQUERIES=4 sbatch run_react_parallel.sh wiki1   # cap sub-queries per Search (default 3; 0 = no cap)
#   EXAMPLES=original sbatch run_react_parallel.sh wiki1  # parallel instruction + original few-shot examples (ablation)
#   LIMIT=5 sbatch run_react_parallel.sh wiki1 smoke      # smoke test: only the first 5 queries
#
# Output:
#   run_output/phase2_react_parallel_<examples>ex_sq<max_subqueries>_<dataset>_<tag>/<dataset>_test/generation_deep_research_react_parallel/
#
# Notes:
#   - retrieval_topk=3 is what goes into the prompt each step. Do NOT raise it to 50:
#     ReAct appends every observation to the prompt, so 50 docs/step x 20 steps
#     exceeds Qwen2.5's 32k context.
#     Confirmed against the paper's released ReAct run: every search step carries
#     exactly 3 doc_ids, max 20 iterations, median 2 searches per query.
#   - retrieval_eval_ks controls how many docs are retrieved per step for the
#     intermediate-recall metric (max = 1000). This is the expensive part.
#   - Each query can issue up to max_iter=20 search steps.

set -euo pipefail
cd "$HOME/data/total-recall-qa"

DATASET="${1:-wiki1}"
TAG="${2:-$(date +%m%d-%H%M)}"
MAX_SUBQUERIES="${MAX_SUBQUERIES:-3}"
EXAMPLES="${EXAMPLES:-parallel}"   # parallel | original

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
    echo "usage: sbatch run_react_parallel.sh {wiki1|ecommerce} [tag]"
    exit 1
    ;;
esac

echo "=== ReAct-parallel | dataset: $DATASET | tag: $TAG | max_subqueries: $MAX_SUBQUERIES | examples: $EXAMPLES | limit: ${LIMIT:-all} ==="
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
  --deep_research_model react_parallel \
  --max_iter 20 \
  --max_subqueries "$MAX_SUBQUERIES" \
  --react_examples "$EXAMPLES" \
  --model Qwen/Qwen2.5-7B-Instruct \
  --index_dir "$INDEX" \
  --corpus_path "$CORPUS" \
  --dataset_file "$QFILE" \
  --qrel_file "$RELFILE" \
  --devices 0 \
  --run "phase2_react_parallel_${EXAMPLES}ex_sq${MAX_SUBQUERIES}_${DATASET}_${TAG}" \
  ${LIMIT:+--limit "$LIMIT"}
