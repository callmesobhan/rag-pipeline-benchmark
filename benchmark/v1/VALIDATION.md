| Task | Method | Test items | Balanced accuracy (95% CI) | Precision | Recall | AUROC | Interval above 0.7 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| faithfulness_ragtruth | lexical_overlap | 2675 | 0.701 (0.684 to 0.718) | 0.5456 | 0.7359 | 0.7457 | no |
| faithfulness_ragtruth | nli_deberta_v3_base | 2675 | 0.560 (0.540 to 0.581) | 0.3894 | 0.8218 | 0.5812 | no |
| citation_support_expertqa | lexical_overlap | 3658 | 0.562 (0.540 to 0.582) | 0.3318 | 0.6131 | 0.5623 | no |
| citation_support_expertqa | nli_deberta_v3_base | 3658 | 0.552 (0.531 to 0.572) | 0.3296 | 0.5371 | 0.5803 | no |
| correctness_evouna_all | token_f1 | 12254 | 0.843 (0.831 to 0.855) | 0.8008 | 0.7382 | 0.8999 | yes |
| correctness_evouna_short | token_f1 | 2451 | 0.943 (0.933 to 0.952) | 0.7976 | 0.9673 | 0.9751 | yes |
