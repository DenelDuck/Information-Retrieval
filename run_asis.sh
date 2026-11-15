#!/bin/bash
#SBATCH --job-name=qwen_asis
#SBATCH --partition=csedu
#SBATCH --account=csedui00041
#SBATCH --qos=csedu-large
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:2
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/asis_%j.out

set -euo pipefail
cd "$HOME/data/total-recall-qa"

LIMIT="${1:-}"                          # e.g. 5 for a test; empty = full run
RUN="asis_fp16_wiki1${LIMIT:+_lim$LIMIT}"

export OPENAI_API_KEY=dummy
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="$HOME/data/hf_cache"
export HF_DATASETS_CACHE="$HOME/data/hf_cache/datasets"
export TMPDIR="$HOME/data/tmp"
export QWEN_PRECISION=fp16
mkdir -p logs "$TMPDIR"

VPY="$HOME/data/total-recall-qa/venv/bin/python"

"$VPY" c5_task_evaluation/run_evalution.py \
  --pipeline generation \
  --dataset wikidata --subset test --retriever e5 \
  --retrieval_topk 50 \
  --generation_method single_retrieval \
  --model Qwen/Qwen2.5-7B-Instruct \
  --index_dir "$HOME/shared/trqa_experiments/indices/wiki_partial/e5_partial" \
  --corpus_path "$HOME/shared/trqa/data/shared/corpus_wikipedia_en-20251001_rewritten_partial.jsonl" \
  --dataset_file dataset/TRQA/Wiki1/test/queries_wiki1_test.jsonl \
  --qrel_file dataset/TRQA/Wiki1/test/trec_qrels_wiki1_test.txt \
  --devices 0 \
  ${LIMIT:+--limit $LIMIT} \
  --run "$RUN"
