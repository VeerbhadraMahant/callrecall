# Phase 2 results: how speech errors and follow-up questions hurt retrieval

All data is synthetic (fabricated plans, drugs and patients), so absolute numbers are higher
than they would be on real clinic data. Measured on 2026-12-05 on one laptop (RTX 4060 8 GB,
Windows 11, Postgres 17 + pgvector in Docker). Reproduce with `scripts/phase2_matrix.ps1`.

## Setup

- **Eval set.** 50 scripted calls, 254 turns, one gold fact each, generated from
  `data/corpus/facts.jsonl` (`data/eval/scenarios.jsonl`, seed 7). No fact is reused, and 178
  different gold sections appear. Every turn is stored two ways:
  - `question`: as a caller says it. Follow-ups use "it", "that plan" and the like.
  - `standalone`: fully specified, naming the plan, drug or patient.
  - When a fact is stated in two documents, both sections count as relevant (25 turns).
- **Metrics.** recall@k is whether a gold section is in the top k chunks; MRR is cut at 10.
  Answers come from qwen2.5:7b via Ollama, fed the top 5 chunks. They are scored for
  correctness against the gold (order-free fact matching), valid citations, whether the cited
  chunk is a gold one, and whether the model declined exactly when the gold was not
  retrieved.
- **Real speech errors.** Each question was synthesised to audio and transcribed with
  faster-whisper `small.en` on the GPU.
  - **Spoken questions** (`data/eval/asr/question_mixed.jsonl`): 31 turns used ElevenLabs
    (free-tier quota) and 223 used Piper. Word error rate is 6.4% overall: 4.7% on
    ElevenLabs, 6.9% on Piper.
  - **Full sentences** (`standalone_piper.jsonl`): Piper only, 10.7% WER. They are longer
    and name more drugs and plans.
- **Injected errors.** `callrecall.noise.inject` at 5-30% WER, seed 1. It uses a phonetic
  neighbour model plus the confusion table learned from the real transcripts
  (`data/noise/confusions.json`).

## Retrieval

| Condition | Mode | recall@1 | recall@5 | recall@10 | MRR@10 |
|---|---|---|---|---|---|
| Full sentence, clean | keyword | 0.343 | 0.669 | 0.807 | 0.491 |
| Full sentence, clean | dense | 0.791 | 0.976 | 1.000 | 0.873 |
| Full sentence, clean | hybrid | 0.795 | 0.945 | 0.965 | 0.859 |
| Full sentence, clean | hybrid + rerank | 0.878 | 0.965 | 0.965 | 0.921 |
| Full sentence, Whisper (10.7% WER) | hybrid | 0.630 | 0.894 | 0.925 | 0.737 |
| Full sentence, injected 5% | hybrid | 0.724 | 0.929 | 0.953 | 0.810 |
| Full sentence, injected 10% | hybrid | 0.728 | 0.945 | 0.957 | 0.815 |
| Full sentence, injected 20% | hybrid | 0.630 | 0.854 | 0.917 | 0.727 |
| Full sentence, injected 30% | hybrid | 0.520 | 0.835 | 0.882 | 0.655 |
| As spoken, clean | keyword | 0.142 | 0.425 | 0.528 | 0.263 |
| As spoken, clean | dense | 0.260 | 0.469 | 0.587 | 0.358 |
| As spoken, clean | hybrid | 0.268 | 0.512 | 0.614 | 0.371 |
| As spoken, clean | hybrid + rerank | 0.268 | 0.520 | 0.630 | 0.371 |
| As spoken, Whisper (6.4% WER) | hybrid | 0.240 | 0.461 | 0.555 | 0.338 |
| As spoken, Whisper | hybrid + rerank | 0.252 | 0.457 | 0.614 | 0.348 |

Look-alike drug turns (32 turns about hydroxyzine/hydralazine, Celebrex/Celexa,
prednisone/prednisolone and atorvastatin/rosuvastatin):

| Condition (hybrid) | recall@1 | recall@5 |
|---|---|---|
| Full sentence, clean | 0.875 | 1.000 |
| Full sentence, clean, + rerank | 0.969 | 1.000 |
| Full sentence, injected 10% | 0.719 | 1.000 |
| Full sentence, Whisper | 0.375 | 0.781 |
| As spoken, clean | 0.219 | 0.313 |
| As spoken, Whisper | 0.156 | 0.188 |

## Cited answers (qwen2.5:7b, hybrid top 5)

| Condition | answered | declined | correct (of answered) | correct (of all) | cites a gold chunk | declined when it should |
|---|---|---|---|---|---|---|
| Full sentence, clean | 241 | 13 | 0.975 | 0.925 | 0.905 | 0.957 |
| As spoken, Whisper | 115 | 139 | 0.722 | 0.327 | 0.496 | 0.717 |

Answer latency: about 1 s median per turn on the laptop GPU.

## What we learned

1. **Follow-up questions are the biggest failure.** Without the plan or drug name, recall@1
   drops to 0.15 on follow-up turns. With it, the same turns reach 0.81. Speech errors matter
   less than this. Phase 3 should rewrite follow-ups using the call's earlier turns or patient
   memory.
2. **Real ASR errors land on the words that matter.**
   - At a similar word error rate, real Whisper errors cost far more than random injected
     ones. recall@1 was 0.630 on real transcripts at 10.7% WER versus 0.728 injected at 10%.
     On look-alike drugs the gap is 0.375 versus 0.719.
   - Whisper mangles drug, plan and insurer names: hydroxyzine to "hydroxazine", Cedarline to
     "setterline", Harborview to "hardware view", copay to "copy". The common words survive.
   - A uniform injector understates the damage. The confusion table should drive
     injection for anything we report.
3. **Dense alone beat hybrid on clean full sentences** (recall@5 0.976 vs 0.945). The keyword
   stage adds noise there. On the spoken questions hybrid was slightly ahead. The rerank
   stage gave the best recall@1 (0.878) at about 100 ms median extra.
4. **The model declines too often when retrieval is poor, but it rarely invents an answer.**
   - On clean full sentences, 97.5% of its answers were correct.
   - All 6 wrong answers are real model or retrieval errors: 4 portal questions where it
     improvised instead of declining, 1 wrong procedure (gold at rank 7), and 1 misread
     section.
   - On Whisper transcripts it declined 139 of 254 times, which follows the retrieval loss.

## What failed or is not trustworthy yet

- **ElevenLabs.** The account had about 1,770 characters of free quota left, so only 31 of
  254 turns used it. The default voice IDs we first shipped were wrong for the free tier: one
  library voice returns 402, one ID did not exist. They were replaced with premade voices the
  account can use. Most real-ASR numbers therefore come from one synthetic voice (Piper
  lessac), which is cleaner than phone audio.
- **WER on spoken questions is inflated.** "ok" vs "okay" alone accounts for 49 of the
  word substitutions.
- **The answer scorer is fact-based but has known blind spots.** A reviewer read all 235
  answers marked correct and found no false positives in this set. It did show that probes
  like these are wrongly scored correct:
  - gold "PPO" against "an HMO plan, not a PPO"
  - gold "250 mg once daily" against "250 mg twice daily"
  - gold "Tier 2" against "Tier 3, previously Tier 2"
  - gold list "a, b, c" against "a and b but not c"

  A weaker or hedging model could be over-credited. Tightening the negation and number
  rules is a Phase 3 item.
- **Query embedding latency varied 5x between runs** (median 7.6 ms vs 35 ms per query with
  the same code). The slow runs happened while Ollama still held qwen2.5:7b in GPU memory.
  This is unconfirmed, and latency numbers here are not load-test numbers.
- **Retrieval is chunk-level.** Several chunks from one section can fill the top k.
- **Regression gate.** `data/eval/baseline.json` gates the clean full-sentence hybrid run
  (`callrecall eval check`). The gate refuses to compare runs with a different mode, field or
  noise setting.
