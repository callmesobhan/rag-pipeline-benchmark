# RAG Pipeline Benchmark v1

## What it measures

A system gets 800 test questions and one shared corpus. It must find the evidence, give a short answer, cite passages, and refuse when the corpus has no answer.

| Stratum | Test | Dev | Source | Question score |
| --- | --- | --- | --- | --- |
| multihop | 250 | 50 | MuSiQue | Best token F1 against the accepted answers |
| yesno | 200 | 40 | PubMedQA | 1 for the right yes, no or maybe |
| numeric | 200 | 40 | FinQA, reworded in T2-RAGBench | 1 for a bare number (no unit words) with the right sign, within 1% of the exact value or equal to the published rounding |
| unanswerable | 150 | 30 | MuSiQue and FinQA with the evidence removed | 1 for a refusal |

## Primary score

The mean of the four stratum means. Refusing an answerable question scores 0. A crash or an invalid reply scores 0 in every stratum. A system that always refuses gets 0.25, so 0.25 is the floor and not 0.

Secondary scores: Recall@5, nDCG@5, and precision, recall and F1 of the cited passages against the annotated evidence. They need no AI judge.

## Statistics

- 95% intervals: 10,000 bootstrap resamples of question clusters. Questions that share evidence, a sub-question or a withheld company are one cluster.
- Tests: paired sign flips of clusters, 20,000 draws, on the primary score only.
- One Holm correction over all system pairs on the leaderboard. Adding a system changes the family, so compare against the archived predictions.
- "Not shown" means that this test found no difference. It does not mean that two systems are equal.

## Submit a system

1. Run `python -m rageval.bench build`. It fails if the data differ from the frozen hashes.
2. Give your system only `benchmark/data/questions_test.jsonl` and `benchmark/data/corpus.jsonl`. Tune only on the dev files. `test.jsonl` holds the answers and is for the scorer: a system that reads it, or that uses the source datasets to look up answers, is not a valid entry.
3. Write `benchmark/v1/results/<system>/predictions.jsonl`, one line per question:
   `{"case_id": "...", "answer": "...", "answerable": true, "retrieved": ["doc_id", "..."], "cited": ["doc_id"], "error": null}`
   A refusal has `"answerable": false` and an empty `answer`. An invalid row is rejected.
   `retrieved` is ranked, best first. A system with its own chunks reports the `doc_id` of the passage each chunk came from.
4. Write `system.json` next to it with the models, revisions, prompt hash and hardware. The reference systems ran on one NVIDIA L4, or on one larger GPU if a model did not fit; `system.json` names it. Other systems may use any hardware.
5. Run `python -m rageval.bench score`.

## Automatic quality checks

`VALIDATION.md` compares the word-overlap check, a language-model support check and token F1 with labels made by people in RAGTruth, ExpertQA and QA-Eval. Thresholds come from separate development data. None of these checks enters the primary score. A check below the gate stays experimental.

## Reference models

Qwen3-8B and Mistral-7B are always included. Qwen3-32B, compressed to 4 bits, shows how a stronger model scores. It was added before any test answer existed and is optional, because it needs a GPU with more memory than an L4. Its difference from Qwen3-8B mixes model size and compression.

## Speed

`SPEED.md` gives search time for 25%, 50% and 100% of the corpus, and answers per minute with 1, 4 and 16 parallel requests, with memory use. Speed never enters the score, and times from different hardware are not comparable.

## Limits

- The score trusts the submitter. The answers are public, so cheating cannot be ruled out by the scorer. Entries should publish the code that made them.
- No person has checked that the unanswerable questions have no answer in the corpus. The builder removes every MuSiQue passage with an accepted answer, and every FinQA page of the company, but other wording could remain. `LEADERBOARD.md` counts the questions where a system still gave the withheld answer, and shows all scores without them.
- A number is scored without its unit, because the source data do not store it.

- The test answers are public. Models may have seen the source datasets in training. The closed-book baselines show how much can be answered without retrieval.
- Evidence labels are incomplete: an unlabelled passage may also support an answer. Retrieval and citation scores are therefore lower bounds.
- Refusal questions were made by removing evidence and every passage that contains the answer text. A few could still be answerable through a paraphrase.
- English only. Passages are given as text, so PDF reading and chunk quality are not tested.
- Short answers only. Long-form writing quality is not measured.
- A correct answer is not proof that the system used the evidence. Read it together with the citation scores.
