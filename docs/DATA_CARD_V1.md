# Data card: RAG Pipeline Benchmark v1

## Purpose

Compare complete RAG systems on finding evidence, answering, citing and refusing. Not for medical or financial advice, and not for training.

## Sources

| Source | Used for | Licence stated by the source | Pinned revision |
| --- | --- | --- | --- |
| [MuSiQue](https://github.com/StonyBrookNLP/musique), copy `dgslibisey/MuSiQue` | multihop, unanswerable | CC-BY-4.0 | `c8f4f8c9465fb69d31a8eae894c3fd509c4ca321` |
| [PubMedQA](https://github.com/pubmedqa/pubmedqa), `qiaojin/PubMedQA` | yesno | MIT | `9001f2853fb87cab8d220904e0de81ac6973b318` |
| [T2-RAGBench](https://huggingface.co/datasets/G4KMU/t2-ragbench), FinQA part | numeric, unanswerable | CC-BY-4.0 | `adf7fe1541ac37351ce1142544d8e3b43010ed92` |

The MuSiQue copy on Hugging Face states no licence itself. The licence comes from the original repository. Abstracts and company reports may carry further rights of their owners, so this repository stores only IDs, hashes and system outputs. The build script downloads the text from the sources.

## Selection

Fixed seed 20261222. Questions are chosen without looking at any system's results. Questions with shared evidence never appear in both dev and test. Numeric questions are left out when the two published answers disagree, or when a percentage question has a gold answer without a percent sign. MuSiQue questions need at least two evidence passages.

## Unanswerable questions

MuSiQue: the evidence is removed together with every passage that contains the answer text. A question is skipped when more than 3 other passages contain it. FinQA: all pages of the company are removed, because later reports repeat earlier figures. At most 4 questions come from one withheld company, and they form one cluster.

## Labels

Answers and evidence come from the source datasets. This project added no human labels and changed none. T2-RAGBench reworded the FinQA questions automatically, so errors from that step can remain.

## Personal data

Wikipedia passages name public people. No personal data were collected for this project.

## Maintenance

Version 1 is frozen by the hashes in `benchmark/v1/manifest.json`. A change to questions, corpus or scoring needs a new version number. Report errors as GitHub issues. Confirmed errors are listed there and fixed in the next version.
