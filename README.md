# Speakscore

Gives a language student instant speaking-fluency feedback, scored without leaking the student into the test set.

P6 of a 20-build voice AI portfolio: **Baselines and Training Discipline**. Written with Claude Code; `CLAUDE.md` holds the rules the agent follows.

**Customer:** TOEFL and IELTS test-prep schools.

**The problem, in their words** (paraphrased from research notes): "My students can't tell whether their IELTS speaking answer is a 6 or a 7 until a teacher has time."

**Status:** Built. It ranks new readers much as the experts do. It cannot yet tell a student which of two tries was better.

## Results

Fluency from 0 to 10, against the median of five experts. 128 adults, 2560 read sentences.

| | Same speakers in training and test | **New speakers** |
|---|---|---|
| Correlation, boosting | 0.891 | **0.834** (95% interval 0.80 to 0.86) |
| Within one point, boosting | 93.9% | **87.3%** |
| Within one point, always answering 8 | 62.2% | 62.2% |
| Correlation, the speaker's average and no audio | **0.920** | none |

The last row is the lesson. On a random split, a model that never listens beats all the real ones. Inside one speaker's own answers the correlation is only 0.350.

| Other marks | Measured | Goal |
|---|---|---|
| Spoken digits, official split | 99.0% | at least 95% |
| Spoken digits, new speaker | 71.8% | reported beside it |
| ESC-50, 50 everyday sounds | 57.8% | at least 44.3% |
| 12 spoken commands, small network | 83.6% | above the best classical model, 74.4% |

**This is not an IELTS or TOEFL band predictor.** The clips are read sentences, all speakers have Mandarin as first language, and the scores are not bands. No school or student took part. The dataset also has speakers under 18. They were left out, and their audio was never saved. `REPORT.md` has every table and its limits.

## Run it

From this folder:

```
./vl -m p06_baselines download                # 521 MB archive, keeps 353 MB of adult clips
./vl -m p06_baselines cache                   # once: compute the feature tables
./vl -m p06_baselines reproduce               # every number in REPORT.md, compared bit for bit
./vl -m p06_baselines demo                    # hear an answer, its score, and why
./vl -m p06_baselines predict my.wav          # your own voice, one English sentence
./vl -m pytest p06_baselines -q
```

`reproduce --only STAGE` runs one stage, `reproduce --from-scratch` also trains the networks again, and `--jobs N` sets how many processes run side by side. The numbers do not depend on `--jobs`. `./vl -m p06_baselines --help` lists all commands.

`./vl` runs the shared environment of the study-track workspace on 8 of the 16 cores at low priority. Outside that workspace, use Python 3.12 with numpy, scipy, pandas, matplotlib, PyYAML, scikit-learn 1.9.1, librosa, threadpoolctl, torch (CPU) and pytest. Put P1's package `p01_phoneline` (toneline repo), P2's `p02_features` (burnprint repo) and P4's `p04_gradlab` (coldhum repo) on the path.

## Where things are

| Files in `p06_baselines/` | What they hold |
|---|---|
| `fluency.py`, `features.py`, `tables.py` | pauses, speed, pitch, averaged MFCC |
| `splits.py`, `metrics.py`, `bakeoff.py`, `zoo.py` | splits by speaker, intervals, tuning inside the training folds, the models |
| `neighbours.py`, `demo.py` | the score and the nearest scored examples |
| `ninja.py`, `makemore.py` | gradients by hand, the letter model |
| `mlp.py`, `trainer.py`, `ablate.py` | the network, the training loop, the run list |
| `reproduce.py`, `pool.py` | one command, same bits |

## Read more

- `REPORT.md`: every result, what it means, and three errors explained.
- `PLAN.md`: the plan, and what changed.
- `docs/BRIEF.md` and `docs/SPEC.md`: the customer brief and the project spec.
- Deck: `../../study-track/tours/p06.html` in the study-track workspace.

## Licence

Code and docs: MIT (see `LICENSE`). Third-party data and anything derived from it keep their own licences, listed in `NOTICE.md`.

## Contributing

Commits and pull requests follow `~/Desktop/code/GITHUB-WORKFLOW.md`. Read it before any git or GitHub command.
