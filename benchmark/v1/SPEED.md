Times depend on the hardware. Compare them only within one table.

## mistral-7b

Hardware: NVIDIA L4 24 GB. Server: vllm 0.35.0.

| parallel_requests | answers | answers_per_minute | p50_ms | p95_ms | gpu_memory_mb |
| --- | --- | --- | --- | --- | --- |
| 1 | 48 | 8.4 | 6657.59 | 11462.1 | 20968 |
| 4 | 48 | 22.2 | 9638.44 | 17709.77 | 20968 |
| 16 | 48 | 33.7 | 25687.13 | 36630.25 | 20968 |

## qwen3-32b-awq

Hardware: NVIDIA A100-SXM4-40GB 40 GB. Server: vllm 0.35.0.

| parallel_requests | answers | answers_per_minute | p50_ms | p95_ms | gpu_memory_mb |
| --- | --- | --- | --- | --- | --- |
| 1 | 48 | 21.4 | 2270.25 | 5046.65 | 36968 |
| 4 | 48 | 39.0 | 5930.64 | 9918.71 | 36968 |
| 16 | 48 | 46.7 | 20260.89 | 33533.63 | 36968 |

## qwen3-8b

Hardware: NVIDIA L4 24 GB. Server: vllm 0.35.0.

| parallel_requests | answers | answers_per_minute | p50_ms | p95_ms | gpu_memory_mb |
| --- | --- | --- | --- | --- | --- |
| 1 | 48 | 7.8 | 7069.55 | 12355.29 | 21176 |
| 4 | 48 | 20.8 | 10818.77 | 17018.56 | 21176 |
| 16 | 48 | 30.5 | 28755.3 | 39564.34 | 21176 |

## retrieval

Hardware: Apple M3, 16 GB RAM. Server: none.

Exploratory: do not read these rows as the effect of corpus size. They were measured with v1.0.0, where the 25% and 50% samples held every FinQA page, part of MuSiQue and no PubMedQA abstract. `setup_s` is the first search, which builds the index or loads the model; `hybrid` reuses what `bm25` and `dense` built. `peak_memory_mb` is the highest value of the process so far, so it includes the rows above.

| retriever | documents | setup_s | p50_ms | p95_ms | peak_memory_mb |
| --- | --- | --- | --- | --- | --- |
| bm25 | 2397 | 0.28 | 5.11 | 12.3 | 146.9 |
| dense | 2397 | 194.99 | 8.77 | 34.55 | 1025.3 |
| hybrid | 2397 | 0.01 | 16.89 | 31.56 | 1025.3 |
| hybrid_rerank | 2397 | 12.95 | 1926.19 | 2441.49 | 1025.3 |
| bm25 | 4794 | 0.56 | 8.83 | 19.54 | 1025.3 |
| dense | 4794 | 230.9 | 9.91 | 12.19 | 1050.5 |
| hybrid | 4794 | 0.01 | 21.99 | 32.39 | 1050.5 |
| hybrid_rerank | 4794 | 2.08 | 2623.67 | 4565.23 | 1051.1 |
| bm25 | 9588 | 0.45 | 14.05 | 28.2 | 1051.1 |
| dense | 9588 | 442.81 | 11.91 | 14.05 | 1051.1 |
| hybrid | 9588 | 0.02 | 33.95 | 58.82 | 1051.1 |
| hybrid_rerank | 9588 | 1.52 | 915.63 | 3910.13 | 1051.1 |
