# Important results

Final Phase-1 runs. Each `<name>.json` is the aggregated metrics file; `<name>.jsonl` is the per-query file.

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
