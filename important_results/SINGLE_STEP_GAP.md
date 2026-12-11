# Single-step E5 + Qwen2.5-7B: gap vs Table 8

## Result gap

TRQA-Wiki1, E5 + Qwen2.5-7B-Instruct, 50 documents/query, n=169.

|                |    EM |  SM10 |  SM20 |  SM50 |  SM90 |
|----------------|------:|------:|------:|------:|------:|
| Paper, Table 8 |  3.55 |  9.46 | 11.83 | 17.75 | 28.40 |
| Ours, 4-bit    | 11.83 | 19.53 | 26.63 | 42.60 | 60.36 |

## Cause: predictions without an answer

`prediction` null/empty means no `<answer>` tag in the generated text.
It scores 0 in EM and SM.

| Run                    |   n | No prediction |     EM | EM given answered |
|------------------------|----:|---------------|-------:|-------------------|
| Paper, Wiki1           | 169 | 88 (52.1%)    |   3.55 | 7.41 (6/81)       |
| Ours, Wiki1, 4-bit     | 169 | 7 (4.1%)      |  11.83 | 12.35 (20/162)    |
| Paper, Ecommerce       | 900 | 531 (59.0%)   |   1.56 | 3.79 (14/369)     |
| Ours, Ecommerce, 4-bit | 900 | 123 (13.7%)   |   3.22 | 3.73 (29/777)     |


## Precision trend, Wiki1, same 169 queries

| Load         | No prediction |     EM | EM given answered |
|--------------|---------------|-------:|-------------------|
| 4-bit NF4    | 4.1%          |  11.83 | 12.35 (20/162)    |
| fp16, 2 GPUs | 21.9%         |   9.47 | 12.12 (16/132)    |
| bf16 (paper) | 52.1%         |   3.55 | 7.41 (6/81)       |


## DRA comparison: ReAct vs parallel_react

TRQA-Wiki1, n=169.

| Method                    |   EM |  SM10 |  SM20 |  SM50 |  SM90 | ER@1000 |
|---------------------------|-----:|------:|------:|------:|------:|--------:|
| Paper ReAct (Table 8)     | 7.10 | 13.60 | 19.52 | 33.72 | 42.01 |       - |
| Ours ReAct 4-bit          | 7.69 | 14.79 | 18.93 | 28.99 | 40.24 |   87.41 |
| Ours parallel_react 4-bit | 9.47 | 17.16 | 22.49 | 30.77 | 44.97 |   85.41 |

TRQA-Ecommerce, n=900.

| Method                    |   EM | SM10 | SM20 |  SM50 |  SM90 | ER@1000 |
|---------------------------|-----:|-----:|-----:|------:|------:|--------:|
| Paper ReAct (Table 5)     | 0.88 | 2.44 | 3.88 |  8.00 | 17.22 |   59.06 |
| Ours ReAct 4-bit          | 1.78 | 3.44 | 4.89 |  9.67 | 17.67 |   61.00 |
| Ours parallel_react 4-bit | 1.89 | 4.22 | 6.56 | 14.56 | 30.89 |   70.71 |

- Budget: parallel_react `max_parallel_queries=3`, `retrieval_topk=3`
  (up to 9 docs/step), `max_iter=10`; ReAct `retrieval_topk=3`, `max_iter=20`.

## Ruled out

- Retrieval: R@3 = 9.32, R@10 = 20.49, identical to Table 4.
  Top-50 doc sets vs the paper's released run: mean Jaccard 0.998.
- Data: query text and gold answer identical for 169/169 qids.
- Leakage: `DenseRetriever._search` ignores `qid`; only `OracleRetriever`
  reads qrels; gold answer never enters the prompt.
- Token budget: with `max_new_tokens=256`, 20/20 queries answered in
  <=164 tokens; 1/20 unparseable.

## Paper numbers taken from

- `mahtaa/trqa_experiments`, `experiment_results/experiment_results.zip`
- `wiki1_test/generation_qwen-2.5-7b-instruct_single_retrieval_e5/evaluation_results_per_query_metrics.jsonl`
- `ecommerce_test/generation_qwen-2.5-7b-instruct_single_retrieval_e5/evaluation_results_per_query_metrics.jsonl`
