| System | Primary score (95% CI) | multihop | numeric | unanswerable | yesno | Recall@5 | nDCG@5 | Evidence F1 | Over-abstention | Errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| oracle__qwen3-32b-awq | 0.711 (0.682 to 0.740) | 0.538 | 0.705 | 0.940 | 0.660 | 1.000 | 1.000 | 0.869 | 0.123 | 0 |
| oracle__qwen3-8b | 0.654 (0.624 to 0.684) | 0.498 | 0.560 | 0.953 | 0.605 | 1.000 | 1.000 | 0.878 | 0.152 | 0 |
| hybrid__qwen3-32b-awq | 0.626 (0.597 to 0.655) | 0.243 | 0.670 | 0.913 | 0.680 | 0.811 | 0.772 | 0.736 | 0.251 | 0 |
| hybrid_rerank__qwen3-32b-awq | 0.623 (0.594 to 0.652) | 0.272 | 0.670 | 0.887 | 0.665 | 0.816 | 0.779 | 0.752 | 0.262 | 0 |
| bm25__qwen3-32b-awq | 0.620 (0.593 to 0.647) | 0.183 | 0.700 | 0.940 | 0.655 | 0.785 | 0.744 | 0.723 | 0.277 | 0 |
| dense__qwen3-32b-awq | 0.615 (0.586 to 0.643) | 0.218 | 0.630 | 0.920 | 0.690 | 0.782 | 0.738 | 0.721 | 0.292 | 0 |
| bm25__qwen3-8b | 0.570 (0.543 to 0.598) | 0.131 | 0.595 | 0.960 | 0.595 | 0.785 | 0.744 | 0.719 | 0.329 | 0 |
| hybrid_rerank__qwen3-8b | 0.568 (0.539 to 0.596) | 0.215 | 0.535 | 0.940 | 0.580 | 0.816 | 0.779 | 0.731 | 0.297 | 0 |
| hybrid__qwen3-8b | 0.562 (0.534 to 0.591) | 0.185 | 0.550 | 0.940 | 0.575 | 0.811 | 0.772 | 0.733 | 0.298 | 0 |
| dense__qwen3-8b | 0.562 (0.534 to 0.590) | 0.187 | 0.510 | 0.960 | 0.590 | 0.782 | 0.738 | 0.709 | 0.326 | 0 |
| oracle__mistral-7b | 0.481 (0.450 to 0.513) | 0.299 | 0.285 | 0.807 | 0.535 | 1.000 | 1.000 | 0.798 | 0.169 | 0 |
| hybrid_rerank__mistral-7b | 0.441 (0.410 to 0.472) | 0.174 | 0.295 | 0.767 | 0.530 | 0.816 | 0.779 | 0.709 | 0.238 | 0 |
| bm25__mistral-7b | 0.439 (0.409 to 0.468) | 0.132 | 0.265 | 0.807 | 0.550 | 0.785 | 0.744 | 0.693 | 0.246 | 0 |
| hybrid__mistral-7b | 0.435 (0.404 to 0.466) | 0.176 | 0.280 | 0.733 | 0.550 | 0.811 | 0.772 | 0.699 | 0.232 | 1 |
| dense__mistral-7b | 0.404 (0.372 to 0.436) | 0.150 | 0.215 | 0.700 | 0.550 | 0.782 | 0.738 | 0.693 | 0.277 | 1 |
| closed_book__qwen3-32b-awq | 0.298 (0.268 to 0.327) | 0.140 | 0.060 | 0.713 | 0.280 | 0.000 | 0.000 | 0.000 | 0.528 | 0 |
| closed_book__qwen3-8b | 0.263 (0.232 to 0.292) | 0.093 | 0.065 | 0.600 | 0.295 | 0.000 | 0.000 | 0.000 | 0.468 | 0 |
| always_abstain | 0.250 (0.250 to 0.250) | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0 |
| closed_book__mistral-7b | 0.195 (0.169 to 0.222) | 0.133 | 0.035 | 0.247 | 0.365 | 0.000 | 0.000 | 0.000 | 0.109 | 0 |

The intervals below are for one pair at a time and are not corrected for the number of pairs. "Different?" uses the Holm-corrected p-value, so an interval can leave out 0 while the answer is "not shown". Both describe these saved answers on these questions, not new runs of the models.

| Pair | Difference (95% CI) | Holm p | Different? |
| --- | --- | --- | --- |
| oracle__qwen3-32b-awq - oracle__qwen3-8b | +0.057 (+0.030 to +0.083) | 0.0086 | yes |
| oracle__qwen3-32b-awq - hybrid__qwen3-32b-awq | +0.084 (+0.060 to +0.108) | 0.0086 | yes |
| oracle__qwen3-32b-awq - hybrid_rerank__qwen3-32b-awq | +0.087 (+0.061 to +0.114) | 0.0086 | yes |
| oracle__qwen3-32b-awq - bm25__qwen3-32b-awq | +0.091 (+0.073 to +0.110) | 0.0086 | yes |
| oracle__qwen3-32b-awq - dense__qwen3-32b-awq | +0.096 (+0.071 to +0.121) | 0.0086 | yes |
| oracle__qwen3-32b-awq - bm25__qwen3-8b | +0.140 (+0.112 to +0.169) | 0.0086 | yes |
| oracle__qwen3-32b-awq - hybrid_rerank__qwen3-8b | +0.143 (+0.114 to +0.172) | 0.0086 | yes |
| oracle__qwen3-32b-awq - hybrid__qwen3-8b | +0.148 (+0.119 to +0.177) | 0.0086 | yes |
| oracle__qwen3-32b-awq - dense__qwen3-8b | +0.149 (+0.120 to +0.177) | 0.0086 | yes |
| oracle__qwen3-32b-awq - oracle__mistral-7b | +0.229 (+0.196 to +0.262) | 0.0086 | yes |
| oracle__qwen3-32b-awq - hybrid_rerank__mistral-7b | +0.269 (+0.235 to +0.303) | 0.0086 | yes |
| oracle__qwen3-32b-awq - bm25__mistral-7b | +0.272 (+0.238 to +0.305) | 0.0086 | yes |
| oracle__qwen3-32b-awq - hybrid__mistral-7b | +0.276 (+0.242 to +0.310) | 0.0086 | yes |
| oracle__qwen3-32b-awq - dense__mistral-7b | +0.307 (+0.271 to +0.343) | 0.0086 | yes |
| oracle__qwen3-32b-awq - closed_book__qwen3-32b-awq | +0.412 (+0.376 to +0.450) | 0.0086 | yes |
| oracle__qwen3-32b-awq - closed_book__qwen3-8b | +0.447 (+0.409 to +0.487) | 0.0086 | yes |
| oracle__qwen3-32b-awq - always_abstain | +0.461 (+0.432 to +0.490) | 0.0086 | yes |
| oracle__qwen3-32b-awq - closed_book__mistral-7b | +0.516 (+0.478 to +0.552) | 0.0086 | yes |
| oracle__qwen3-8b - hybrid__qwen3-32b-awq | +0.028 (-0.001 to +0.057) | 1.0000 | not shown |
| oracle__qwen3-8b - hybrid_rerank__qwen3-32b-awq | +0.030 (+0.001 to +0.061) | 1.0000 | not shown |
| oracle__qwen3-8b - bm25__qwen3-32b-awq | +0.034 (+0.006 to +0.063) | 0.6573 | not shown |
| oracle__qwen3-8b - dense__qwen3-32b-awq | +0.040 (+0.009 to +0.070) | 0.3936 | not shown |
| oracle__qwen3-8b - bm25__qwen3-8b | +0.084 (+0.061 to +0.106) | 0.0086 | yes |
| oracle__qwen3-8b - hybrid_rerank__qwen3-8b | +0.086 (+0.059 to +0.114) | 0.0086 | yes |
| oracle__qwen3-8b - hybrid__qwen3-8b | +0.091 (+0.067 to +0.116) | 0.0086 | yes |
| oracle__qwen3-8b - dense__qwen3-8b | +0.092 (+0.067 to +0.118) | 0.0086 | yes |
| oracle__qwen3-8b - oracle__mistral-7b | +0.172 (+0.139 to +0.207) | 0.0086 | yes |
| oracle__qwen3-8b - hybrid_rerank__mistral-7b | +0.213 (+0.178 to +0.248) | 0.0086 | yes |
| oracle__qwen3-8b - bm25__mistral-7b | +0.215 (+0.181 to +0.250) | 0.0086 | yes |
| oracle__qwen3-8b - hybrid__mistral-7b | +0.219 (+0.184 to +0.254) | 0.0086 | yes |
| oracle__qwen3-8b - dense__mistral-7b | +0.250 (+0.213 to +0.287) | 0.0086 | yes |
| oracle__qwen3-8b - closed_book__qwen3-32b-awq | +0.356 (+0.318 to +0.395) | 0.0086 | yes |
| oracle__qwen3-8b - closed_book__qwen3-8b | +0.391 (+0.352 to +0.431) | 0.0086 | yes |
| oracle__qwen3-8b - always_abstain | +0.404 (+0.374 to +0.434) | 0.0086 | yes |
| oracle__qwen3-8b - closed_book__mistral-7b | +0.459 (+0.421 to +0.497) | 0.0086 | yes |
| hybrid__qwen3-32b-awq - hybrid_rerank__qwen3-32b-awq | +0.003 (-0.019 to +0.025) | 1.0000 | not shown |
| hybrid__qwen3-32b-awq - bm25__qwen3-32b-awq | +0.007 (-0.014 to +0.028) | 1.0000 | not shown |
| hybrid__qwen3-32b-awq - dense__qwen3-32b-awq | +0.012 (-0.009 to +0.033) | 1.0000 | not shown |
| hybrid__qwen3-32b-awq - bm25__qwen3-8b | +0.056 (+0.030 to +0.082) | 0.0086 | yes |
| hybrid__qwen3-32b-awq - hybrid_rerank__qwen3-8b | +0.059 (+0.031 to +0.086) | 0.0086 | yes |
| hybrid__qwen3-32b-awq - hybrid__qwen3-8b | +0.064 (+0.038 to +0.089) | 0.0086 | yes |
| hybrid__qwen3-32b-awq - dense__qwen3-8b | +0.065 (+0.038 to +0.090) | 0.0086 | yes |
| hybrid__qwen3-32b-awq - oracle__mistral-7b | +0.145 (+0.110 to +0.180) | 0.0086 | yes |
| hybrid__qwen3-32b-awq - hybrid_rerank__mistral-7b | +0.185 (+0.151 to +0.219) | 0.0086 | yes |
| hybrid__qwen3-32b-awq - bm25__mistral-7b | +0.188 (+0.155 to +0.221) | 0.0086 | yes |
| hybrid__qwen3-32b-awq - hybrid__mistral-7b | +0.192 (+0.160 to +0.224) | 0.0086 | yes |
| hybrid__qwen3-32b-awq - dense__mistral-7b | +0.223 (+0.188 to +0.257) | 0.0086 | yes |
| hybrid__qwen3-32b-awq - closed_book__qwen3-32b-awq | +0.328 (+0.292 to +0.365) | 0.0086 | yes |
| hybrid__qwen3-32b-awq - closed_book__qwen3-8b | +0.363 (+0.326 to +0.402) | 0.0086 | yes |
| hybrid__qwen3-32b-awq - always_abstain | +0.377 (+0.347 to +0.405) | 0.0086 | yes |
| hybrid__qwen3-32b-awq - closed_book__mistral-7b | +0.432 (+0.395 to +0.468) | 0.0086 | yes |
| hybrid_rerank__qwen3-32b-awq - bm25__qwen3-32b-awq | +0.004 (-0.020 to +0.027) | 1.0000 | not shown |
| hybrid_rerank__qwen3-32b-awq - dense__qwen3-32b-awq | +0.009 (-0.014 to +0.032) | 1.0000 | not shown |
| hybrid_rerank__qwen3-32b-awq - bm25__qwen3-8b | +0.053 (+0.025 to +0.082) | 0.0086 | yes |
| hybrid_rerank__qwen3-32b-awq - hybrid_rerank__qwen3-8b | +0.056 (+0.031 to +0.082) | 0.0086 | yes |
| hybrid_rerank__qwen3-32b-awq - hybrid__qwen3-8b | +0.061 (+0.032 to +0.089) | 0.0086 | yes |
| hybrid_rerank__qwen3-32b-awq - dense__qwen3-8b | +0.062 (+0.033 to +0.090) | 0.0086 | yes |
| hybrid_rerank__qwen3-32b-awq - oracle__mistral-7b | +0.142 (+0.107 to +0.176) | 0.0086 | yes |
| hybrid_rerank__qwen3-32b-awq - hybrid_rerank__mistral-7b | +0.182 (+0.148 to +0.215) | 0.0086 | yes |
| hybrid_rerank__qwen3-32b-awq - bm25__mistral-7b | +0.185 (+0.150 to +0.219) | 0.0086 | yes |
| hybrid_rerank__qwen3-32b-awq - hybrid__mistral-7b | +0.189 (+0.154 to +0.223) | 0.0086 | yes |
| hybrid_rerank__qwen3-32b-awq - dense__mistral-7b | +0.220 (+0.183 to +0.256) | 0.0086 | yes |
| hybrid_rerank__qwen3-32b-awq - closed_book__qwen3-32b-awq | +0.325 (+0.288 to +0.363) | 0.0086 | yes |
| hybrid_rerank__qwen3-32b-awq - closed_book__qwen3-8b | +0.360 (+0.323 to +0.399) | 0.0086 | yes |
| hybrid_rerank__qwen3-32b-awq - always_abstain | +0.373 (+0.344 to +0.402) | 0.0086 | yes |
| hybrid_rerank__qwen3-32b-awq - closed_book__mistral-7b | +0.429 (+0.390 to +0.465) | 0.0086 | yes |
| bm25__qwen3-32b-awq - dense__qwen3-32b-awq | +0.005 (-0.018 to +0.028) | 1.0000 | not shown |
| bm25__qwen3-32b-awq - bm25__qwen3-8b | +0.049 (+0.025 to +0.074) | 0.0086 | yes |
| bm25__qwen3-32b-awq - hybrid_rerank__qwen3-8b | +0.052 (+0.025 to +0.079) | 0.0086 | yes |
| bm25__qwen3-32b-awq - hybrid__qwen3-8b | +0.057 (+0.031 to +0.084) | 0.0086 | yes |
| bm25__qwen3-32b-awq - dense__qwen3-8b | +0.058 (+0.031 to +0.085) | 0.0086 | yes |
| bm25__qwen3-32b-awq - oracle__mistral-7b | +0.138 (+0.104 to +0.171) | 0.0086 | yes |
| bm25__qwen3-32b-awq - hybrid_rerank__mistral-7b | +0.178 (+0.146 to +0.211) | 0.0086 | yes |
| bm25__qwen3-32b-awq - bm25__mistral-7b | +0.181 (+0.149 to +0.212) | 0.0086 | yes |
| bm25__qwen3-32b-awq - hybrid__mistral-7b | +0.185 (+0.154 to +0.217) | 0.0086 | yes |
| bm25__qwen3-32b-awq - dense__mistral-7b | +0.216 (+0.182 to +0.250) | 0.0086 | yes |
| bm25__qwen3-32b-awq - closed_book__qwen3-32b-awq | +0.321 (+0.286 to +0.358) | 0.0086 | yes |
| bm25__qwen3-32b-awq - closed_book__qwen3-8b | +0.356 (+0.319 to +0.395) | 0.0086 | yes |
| bm25__qwen3-32b-awq - always_abstain | +0.370 (+0.343 to +0.397) | 0.0086 | yes |
| bm25__qwen3-32b-awq - closed_book__mistral-7b | +0.425 (+0.389 to +0.460) | 0.0086 | yes |
| dense__qwen3-32b-awq - bm25__qwen3-8b | +0.044 (+0.017 to +0.071) | 0.0435 | yes |
| dense__qwen3-32b-awq - hybrid_rerank__qwen3-8b | +0.047 (+0.018 to +0.075) | 0.0403 | yes |
| dense__qwen3-32b-awq - hybrid__qwen3-8b | +0.052 (+0.025 to +0.079) | 0.0086 | yes |
| dense__qwen3-32b-awq - dense__qwen3-8b | +0.053 (+0.028 to +0.077) | 0.0086 | yes |
| dense__qwen3-32b-awq - oracle__mistral-7b | +0.133 (+0.097 to +0.169) | 0.0086 | yes |
| dense__qwen3-32b-awq - hybrid_rerank__mistral-7b | +0.173 (+0.139 to +0.208) | 0.0086 | yes |
| dense__qwen3-32b-awq - bm25__mistral-7b | +0.176 (+0.142 to +0.209) | 0.0086 | yes |
| dense__qwen3-32b-awq - hybrid__mistral-7b | +0.180 (+0.145 to +0.215) | 0.0086 | yes |
| dense__qwen3-32b-awq - dense__mistral-7b | +0.211 (+0.176 to +0.245) | 0.0086 | yes |
| dense__qwen3-32b-awq - closed_book__qwen3-32b-awq | +0.316 (+0.279 to +0.355) | 0.0086 | yes |
| dense__qwen3-32b-awq - closed_book__qwen3-8b | +0.351 (+0.313 to +0.391) | 0.0086 | yes |
| dense__qwen3-32b-awq - always_abstain | +0.364 (+0.336 to +0.393) | 0.0086 | yes |
| dense__qwen3-32b-awq - closed_book__mistral-7b | +0.420 (+0.382 to +0.456) | 0.0086 | yes |
| bm25__qwen3-8b - hybrid_rerank__qwen3-8b | +0.003 (-0.022 to +0.026) | 1.0000 | not shown |
| bm25__qwen3-8b - hybrid__qwen3-8b | +0.008 (-0.014 to +0.029) | 1.0000 | not shown |
| bm25__qwen3-8b - dense__qwen3-8b | +0.009 (-0.015 to +0.032) | 1.0000 | not shown |
| bm25__qwen3-8b - oracle__mistral-7b | +0.089 (+0.055 to +0.123) | 0.0086 | yes |
| bm25__qwen3-8b - hybrid_rerank__mistral-7b | +0.129 (+0.096 to +0.162) | 0.0086 | yes |
| bm25__qwen3-8b - bm25__mistral-7b | +0.132 (+0.100 to +0.163) | 0.0086 | yes |
| bm25__qwen3-8b - hybrid__mistral-7b | +0.136 (+0.103 to +0.168) | 0.0086 | yes |
| bm25__qwen3-8b - dense__mistral-7b | +0.167 (+0.132 to +0.202) | 0.0086 | yes |
| bm25__qwen3-8b - closed_book__qwen3-32b-awq | +0.272 (+0.236 to +0.310) | 0.0086 | yes |
| bm25__qwen3-8b - closed_book__qwen3-8b | +0.307 (+0.270 to +0.346) | 0.0086 | yes |
| bm25__qwen3-8b - always_abstain | +0.320 (+0.293 to +0.348) | 0.0086 | yes |
| bm25__qwen3-8b - closed_book__mistral-7b | +0.376 (+0.340 to +0.411) | 0.0086 | yes |
| hybrid_rerank__qwen3-8b - hybrid__qwen3-8b | +0.005 (-0.018 to +0.029) | 1.0000 | not shown |
| hybrid_rerank__qwen3-8b - dense__qwen3-8b | +0.006 (-0.018 to +0.029) | 1.0000 | not shown |
| hybrid_rerank__qwen3-8b - oracle__mistral-7b | +0.086 (+0.051 to +0.121) | 0.0086 | yes |
| hybrid_rerank__qwen3-8b - hybrid_rerank__mistral-7b | +0.126 (+0.094 to +0.159) | 0.0086 | yes |
| hybrid_rerank__qwen3-8b - bm25__mistral-7b | +0.129 (+0.096 to +0.162) | 0.0086 | yes |
| hybrid_rerank__qwen3-8b - hybrid__mistral-7b | +0.133 (+0.100 to +0.165) | 0.0086 | yes |
| hybrid_rerank__qwen3-8b - dense__mistral-7b | +0.164 (+0.129 to +0.200) | 0.0086 | yes |
| hybrid_rerank__qwen3-8b - closed_book__qwen3-32b-awq | +0.269 (+0.233 to +0.306) | 0.0086 | yes |
| hybrid_rerank__qwen3-8b - closed_book__qwen3-8b | +0.304 (+0.267 to +0.344) | 0.0086 | yes |
| hybrid_rerank__qwen3-8b - always_abstain | +0.318 (+0.289 to +0.346) | 0.0086 | yes |
| hybrid_rerank__qwen3-8b - closed_book__mistral-7b | +0.373 (+0.336 to +0.409) | 0.0086 | yes |
| hybrid__qwen3-8b - dense__qwen3-8b | +0.001 (-0.022 to +0.023) | 1.0000 | not shown |
| hybrid__qwen3-8b - oracle__mistral-7b | +0.081 (+0.045 to +0.117) | 0.0086 | yes |
| hybrid__qwen3-8b - hybrid_rerank__mistral-7b | +0.121 (+0.088 to +0.154) | 0.0086 | yes |
| hybrid__qwen3-8b - bm25__mistral-7b | +0.124 (+0.091 to +0.157) | 0.0086 | yes |
| hybrid__qwen3-8b - hybrid__mistral-7b | +0.128 (+0.097 to +0.158) | 0.0086 | yes |
| hybrid__qwen3-8b - dense__mistral-7b | +0.159 (+0.124 to +0.194) | 0.0086 | yes |
| hybrid__qwen3-8b - closed_book__qwen3-32b-awq | +0.264 (+0.229 to +0.302) | 0.0086 | yes |
| hybrid__qwen3-8b - closed_book__qwen3-8b | +0.299 (+0.262 to +0.339) | 0.0086 | yes |
| hybrid__qwen3-8b - always_abstain | +0.312 (+0.284 to +0.341) | 0.0086 | yes |
| hybrid__qwen3-8b - closed_book__mistral-7b | +0.368 (+0.330 to +0.404) | 0.0086 | yes |
| dense__qwen3-8b - oracle__mistral-7b | +0.080 (+0.045 to +0.115) | 0.0086 | yes |
| dense__qwen3-8b - hybrid_rerank__mistral-7b | +0.120 (+0.087 to +0.154) | 0.0086 | yes |
| dense__qwen3-8b - bm25__mistral-7b | +0.123 (+0.090 to +0.157) | 0.0086 | yes |
| dense__qwen3-8b - hybrid__mistral-7b | +0.127 (+0.095 to +0.159) | 0.0086 | yes |
| dense__qwen3-8b - dense__mistral-7b | +0.158 (+0.124 to +0.193) | 0.0086 | yes |
| dense__qwen3-8b - closed_book__qwen3-32b-awq | +0.264 (+0.227 to +0.302) | 0.0086 | yes |
| dense__qwen3-8b - closed_book__qwen3-8b | +0.299 (+0.260 to +0.338) | 0.0086 | yes |
| dense__qwen3-8b - always_abstain | +0.312 (+0.284 to +0.340) | 0.0086 | yes |
| dense__qwen3-8b - closed_book__mistral-7b | +0.367 (+0.330 to +0.404) | 0.0086 | yes |
| oracle__mistral-7b - hybrid_rerank__mistral-7b | +0.040 (+0.010 to +0.071) | 0.2762 | not shown |
| oracle__mistral-7b - bm25__mistral-7b | +0.043 (+0.023 to +0.062) | 0.0086 | yes |
| oracle__mistral-7b - hybrid__mistral-7b | +0.047 (+0.016 to +0.079) | 0.0702 | not shown |
| oracle__mistral-7b - dense__mistral-7b | +0.078 (+0.046 to +0.110) | 0.0086 | yes |
| oracle__mistral-7b - closed_book__qwen3-32b-awq | +0.183 (+0.144 to +0.225) | 0.0086 | yes |
| oracle__mistral-7b - closed_book__qwen3-8b | +0.218 (+0.178 to +0.261) | 0.0086 | yes |
| oracle__mistral-7b - always_abstain | +0.232 (+0.200 to +0.263) | 0.0086 | yes |
| oracle__mistral-7b - closed_book__mistral-7b | +0.287 (+0.248 to +0.325) | 0.0086 | yes |
| hybrid_rerank__mistral-7b - bm25__mistral-7b | +0.003 (-0.027 to +0.030) | 1.0000 | not shown |
| hybrid_rerank__mistral-7b - hybrid__mistral-7b | +0.007 (-0.021 to +0.034) | 1.0000 | not shown |
| hybrid_rerank__mistral-7b - dense__mistral-7b | +0.037 (+0.006 to +0.068) | 0.3936 | not shown |
| hybrid_rerank__mistral-7b - closed_book__qwen3-32b-awq | +0.143 (+0.106 to +0.182) | 0.0086 | yes |
| hybrid_rerank__mistral-7b - closed_book__qwen3-8b | +0.178 (+0.139 to +0.219) | 0.0086 | yes |
| hybrid_rerank__mistral-7b - always_abstain | +0.191 (+0.161 to +0.222) | 0.0086 | yes |
| hybrid_rerank__mistral-7b - closed_book__mistral-7b | +0.246 (+0.207 to +0.285) | 0.0086 | yes |
| bm25__mistral-7b - hybrid__mistral-7b | +0.004 (-0.025 to +0.034) | 1.0000 | not shown |
| bm25__mistral-7b - dense__mistral-7b | +0.035 (+0.004 to +0.066) | 0.5984 | not shown |
| bm25__mistral-7b - closed_book__qwen3-32b-awq | +0.140 (+0.103 to +0.181) | 0.0086 | yes |
| bm25__mistral-7b - closed_book__qwen3-8b | +0.175 (+0.136 to +0.217) | 0.0086 | yes |
| bm25__mistral-7b - always_abstain | +0.189 (+0.159 to +0.218) | 0.0086 | yes |
| bm25__mistral-7b - closed_book__mistral-7b | +0.244 (+0.206 to +0.280) | 0.0086 | yes |
| hybrid__mistral-7b - dense__mistral-7b | +0.031 (+0.003 to +0.060) | 0.6573 | not shown |
| hybrid__mistral-7b - closed_book__qwen3-32b-awq | +0.137 (+0.098 to +0.176) | 0.0086 | yes |
| hybrid__mistral-7b - closed_book__qwen3-8b | +0.172 (+0.132 to +0.212) | 0.0086 | yes |
| hybrid__mistral-7b - always_abstain | +0.185 (+0.154 to +0.216) | 0.0086 | yes |
| hybrid__mistral-7b - closed_book__mistral-7b | +0.240 (+0.201 to +0.278) | 0.0086 | yes |
| dense__mistral-7b - closed_book__qwen3-32b-awq | +0.105 (+0.069 to +0.144) | 0.0086 | yes |
| dense__mistral-7b - closed_book__qwen3-8b | +0.141 (+0.103 to +0.180) | 0.0086 | yes |
| dense__mistral-7b - always_abstain | +0.154 (+0.122 to +0.186) | 0.0086 | yes |
| dense__mistral-7b - closed_book__mistral-7b | +0.209 (+0.170 to +0.247) | 0.0086 | yes |
| closed_book__qwen3-32b-awq - closed_book__qwen3-8b | +0.035 (+0.012 to +0.059) | 0.1118 | not shown |
| closed_book__qwen3-32b-awq - always_abstain | +0.048 (+0.018 to +0.076) | 0.0532 | not shown |
| closed_book__qwen3-32b-awq - closed_book__mistral-7b | +0.103 (+0.070 to +0.134) | 0.0086 | yes |
| closed_book__qwen3-8b - always_abstain | +0.013 (-0.018 to +0.042) | 1.0000 | not shown |
| closed_book__qwen3-8b - closed_book__mistral-7b | +0.068 (+0.035 to +0.098) | 0.0435 | yes |
| always_abstain - closed_book__mistral-7b | +0.055 (+0.028 to +0.082) | 0.8958 | not shown |

## Check of the unanswerable questions

Systems with passages gave the withheld answer to 3 unanswerable questions. The corpus may still support that answer, or the model remembered it. The table leaves these questions out. No person has checked the labels.

| System | Primary score | Without these questions |
| --- | --- | --- |
| oracle__qwen3-32b-awq | 0.711 | 0.710 |
| oracle__qwen3-8b | 0.654 | 0.655 |
| hybrid__qwen3-32b-awq | 0.626 | 0.626 |
| hybrid_rerank__qwen3-32b-awq | 0.623 | 0.623 |
| bm25__qwen3-32b-awq | 0.620 | 0.619 |
| dense__qwen3-32b-awq | 0.615 | 0.614 |
| bm25__qwen3-8b | 0.570 | 0.572 |
| hybrid_rerank__qwen3-8b | 0.568 | 0.567 |
| hybrid__qwen3-8b | 0.562 | 0.562 |
| dense__qwen3-8b | 0.562 | 0.562 |
| oracle__mistral-7b | 0.481 | 0.480 |
| hybrid_rerank__mistral-7b | 0.441 | 0.444 |
| bm25__mistral-7b | 0.439 | 0.438 |
| hybrid__mistral-7b | 0.435 | 0.437 |
| dense__mistral-7b | 0.404 | 0.406 |
| closed_book__qwen3-32b-awq | 0.298 | 0.300 |
| closed_book__qwen3-8b | 0.263 | 0.266 |
| always_abstain | 0.250 | 0.250 |
| closed_book__mistral-7b | 0.195 | 0.196 |
