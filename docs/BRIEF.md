# Customer brief: P6 Baselines and Training Discipline (Speakscore)

Written 22 Dec 2026. The customer problem was picked from a research vault of real-world problems; this brief aims the build at it.

**Scope:** Small add-on

**Customer:** TOEFL and IELTS test-prep schools

**The problem, as the customer would put it** (a paraphrase from research notes, not a quote from a real person): "My students can't tell whether their IELTS speaking answer is a 6 or a 7 until a teacher has time."

**Evidence:** Unsourced (model-written) · has estimates. Research vault entry `niches/language-schools/test-prep-schools/build.md`.

## What changes in the build

- Part A's classical bake-off gets a third task: predict a speaking-fluency score from audio features (speaking rate, pause ratio, pitch spread, MFCC stats).
- Data: a public scored L2 English set such as speechocean762 (non-native read speech with expert fluency and prosody scores; check its size and licence).
- Leave-one-speaker-out splits, already in the spec, are the headline here.
- A partial `p06_baselines` from 9 Nov exists, unreviewed. Whether to reuse it is your call.

## The demo you show

Play an answer and get a predicted fluency score, plus the nearest scored examples from training.

## The number that answers the pain

Correlation with the expert scores and accuracy within one point, under a speaker-held-out split against a random split.

## Interview line

> Random splits flatter a speaking-score model because the same student lands in train and test, so I report speaker-held-out numbers and show the gap.

## Limits and guardrails

- This is not an IELTS band predictor: the data is read speech and its scores are not bands. Claim no band accuracy.
- The claim of 3-5x more practice is an estimate.
