# Important results

Final Phase-1 and Phase-2 runs. Each `<name>.json` is the aggregated metrics file; `<name>.jsonl` is the per-query file.

Retrieval runs use E5 only. Generation runs use E5 + Qwen2.5-7B-Instruct in 4-bit NF4 (fp16 compute) unless the filename says `fp16`; seed 42; sampling, temperature 0.7.

## Retrieval (Table 4 reproduction)

| file | dataset | n | R@3 | R@10 | R@100 | R@1000 |
|---|---|---|---|---|---|---|
| `retriever-reproducing-wiki1.*` | TRQA-Wiki1 test | 169 | 9.32 | 20.49 | 52.28 | 83.60 |
| `retriever-reproducing-ecommerce.*` | TRQA-Ecommerce test | 900 | 2.07 | 5.23 | 23.15 | 65.92 |

Paper Table 4, E5: Wiki1 9.32 / 20.49 / 52.28 / 83.60; Ecommerce 2.07 / 5.23 / 23.13 / 65.91.

## Generation (Table 8 / Table 5 reproduction and controls)

| file | dataset | n | unparseable | EM | SM10 | SM20 | SM50 | SM90 | EM given answered |
|---|---|---|---|---|---|---|---|---|---|
| `generation-single-step-wiki1-4bit.*` | Wiki1 test | 169 | 7 (4.1 %) | 11.83 | 19.53 | 26.63 | 42.60 | 60.36 | 12.35 % |
| `generation-single-step-ecommerce-4bit.*` | Ecommerce test | 900 | 123 (13.7 %) | 3.22 | 6.44 | 10.78 | 21.22 | 48.44 | 3.73 % |
| `generation-single-step-wiki1-fp16.*` | Wiki1 test | 169 | 37 (21.9 %) | 9.47 | 17.16 | 22.49 | 37.28 | 49.70 | 12.12 % |
| `generation-closed-book-wiki1-4bit.*` | Wiki1 test | 169 | 79 (46.7 %) | 4.14 | 7.10 | 8.28 | 17.16 | 27.22 | 7.78 % |
| `generation-react-wiki1-4bit.*` | Wiki1 test | 169 | 0 (0.0 %) | 7.69 | 14.79 | 18.93 | 28.99 | 40.24 | 7.69 % |
| `generation-react-ecommerce-4bit.*` | Ecommerce test | 900 | 0 (0.0 %) | 1.78 | 3.44 | 4.89 | 9.67 | 17.67 | 1.78 % |

ReAct also stores intermediate retrieval metrics: Wiki1 `entity_recall@1000` = 87.41; Ecommerce `entity_recall@1000` = 61.00.

`unparseable` = `prediction` null/empty (no `<answer>` tag). It scores 0 in EM and SM.

## Paper references

| row | EM | SM10 | SM20 | SM50 | SM90 |
|---|---|---|---|---|---|
| Table 4, E5, Wiki1 (R@3/10/100/1000) | 9.32 | 20.49 | 52.28 | 83.60 | — |
| Table 4, E5, Ecommerce (R@3/10/100/1000) | 2.07 | 5.23 | 23.13 | 65.91 | — |
| Table 8, single-step E5 & Qwen2.5-7b, Wiki1 | 3.55 | 9.46 | 11.83 | 17.75 | 28.40 |
| Table 5, single-step E5 & Qwen2.5-7b, Ecommerce | 1.56 | 2.33 | 4.78 | 9.22 | 21.33 |
| Table 8, ReAct, Wiki1 | 7.10 | 13.60 | 19.52 | 33.72 | 42.01 |
| Table 5, ReAct, Ecommerce | 0.88 | 2.44 | 3.88 | 8.00 | 17.22 |

## Source run directories (cluster `~/data/total-recall-qa/run_output/`)

| file | run directory |
|---|---|
| `retriever-reproducing-wiki1.*` | `phase1_e5_wiki1#!/bin/bash/wikidata_test/retrieval_e5/` |
| `retriever-reproducing-ecommerce.*` | `phase1_e5_ecommerce#!/bin/bash/synthetic_ecommerce_test/retrieval_e5/` |
| `generation-single-step-wiki1-4bit.*` | `phase1_gen_single_retrieval_wiki1/wikidata_test/generation_Qwen2.5-7B-Instruct_single_retrieval_e5/` |
| `generation-single-step-ecommerce-4bit.*` | `phase1_gen_single_retrieval_ecommerce/synthetic_ecommerce_test/generation_Qwen2.5-7B-Instruct_single_retrieval_e5/` |
| `generation-single-step-wiki1-fp16.*` | `asis_fp16_wiki1/wikidata_test/generation_Qwen2.5-7B-Instruct_single_retrieval_e5/` |
| `generation-closed-book-wiki1-4bit.*` | `phase1_gen_no_retrieval_wiki1/wikidata_test/generation_Qwen2.5-7B-Instruct_no_retrieval/` |
| `generation-react-wiki1-4bit.*` | `phase1_react_wiki1_1112-1643/wikidata_test/generation_deep_research_react/` |
| `generation-react-ecommerce-4bit.*` | `phase1_react_ecommerce_1112-1645/synthetic_ecommerce_test/generation_deep_research_react/` |

The `#!` characters in the retrieval run names are literal; they came from a malformed `--run` value in an early submission. Contents are valid (n = 169 / 900, matching Table 4).

## Excluded

- `run_output/smoke_e5_wiki1/` (5-query smoke test), `run_output/smoke_gen50_wiki1/` (1 query)
- `asis_bf16_wiki1_lim5/` (aborted, 0 per-query records)
- empty `run_output/phase1_e5_wiki1/`, `run_output/phase1_e5_ecommerce/`, `run_output/run_1/`

## Parallel ReAct (Phase 2)

All runs: E5 + Qwen2.5-7B-Instruct, 4-bit NF4, seed 42, `retrieval_topk=3`.
`q` = `max_parallel_queries`, `i` = `max_iter`.
`old` prompt = 2 examples (no Lookup); `new` prompt = 6 examples including Lookup.

| file | dataset | n | q | i | prompt | EM | SM50 | SM90 | ER@1000 |
|---|---|---|---|---|---|---|---|---|---|
| `parallel-react-wiki1-full.*` | Wiki1 | 169 | 3 | 10 | old | 9.47 | 30.77 | 44.97 | 85.41 |
| `parallel-react-wiki1-q3i10.*` | Wiki1 | 169 | 3 | 10 | new | 8.88 | 29.59 | 47.93 | 83.05 |
| `parallel-react-wiki1-q5i10.*` | Wiki1 | 169 | 5 | 10 | new | 10.65 | 31.36 | 47.34 | 82.87 |
| `parallel-react-wiki1-q3i5.*` | Wiki1 | 169 | 3 | 5 | new | 11.24 | 32.54 | 46.75 | 83.30 |
| `parallel-react-wiki1-q5i5.*` | Wiki1 | 169 | 5 | 5 | new | 10.06 | 34.91 | 52.07 | 84.71 |
| `parallel-react-wiki1-q10i5.*` | Wiki1 | 169 | 10 | 5 | new | 8.88 | 31.95 | 46.15 | 83.12 |
| `parallel-react-wiki1-q10i10-partial83.*` | Wiki1 | 83 | 10 | 10 | new | 9.64 | 36.14 | 45.78 | 81.41 |
| `parallel-react-ecommerce-full.*` | Ecommerce | 900 | 3 | 10 | old | 1.89 | 14.56 | 30.89 | 70.71 |
| `parallel-react-ecommerce-q3i10.*` | Ecommerce | 900 | 3 | 10 | new | 2.11 | 13.89 | 33.78 | 70.57 |
| `parallel-react-ecommerce-q3i5.*` | Ecommerce | 900 | 3 | 5 | new | 1.89 | 16.44 | 42.89 | 70.60 |
| `parallel-react-ecommerce-q5i5.*` | Ecommerce | 900 | 5 | 5 | new | 2.89 | 17.78 | 37.89 | 70.23 |
| `parallel-react-ecommerce-q5i10.*` | Ecommerce | 900 | 5 | 10 | new | 2.00 | 12.67 | 32.00 | 70.24 |

Source pattern: `run_output/phase2_parallel_react_<dataset>_<suffix>/<dataset>_test/generation_deep_research_parallel_react/`.
Suffixes: `full`, `q3i10`, `q5i10`, `q3i5`, `q5i5`, `q10i5`, `q10i10` (Wiki1); `e_q3i10`, `e_q3i5`, `e_q5i5`, `e_q5i10` (Ecommerce).

`parallel-react-wiki1-q10i10-partial83.*` is a partial run: 83/169 queries, terminated by CUDA OOM. The source run has no metrics file; its `.json` was recomputed from the per-query file.

Excluded from this set: `phase2_parallel_react_wiki1_pilot` (20 queries); `phase2_parallel_react_ecommerce_pilot_q10i5` (cancelled at 10/20).

## Significance (Phase 2)

`SIGNIFICANCE.md`: every Parallel ReAct run vs ReAct (`generation-react-<dataset>-4bit.*`) and ReAct+Lookup (`react-<dataset>.*`), paired by qid. EM/SM: exact McNemar; ER@1000: paired t-test. Regenerate from the repo root with `python c5_task_evaluation/significance_mcnemar.py --output important_results/SIGNIFICANCE.md`.
