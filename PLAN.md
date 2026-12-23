# Plan: P6 Baselines and Training Discipline (Speakscore)

Status: waiting for approval. No build code is written, no package is installed and no audio is downloaded.
"Checked" means read or run on 22 Dec 2026. "Estimate" means not measured. "Probe" means timed once with a throwaway script, 1 thread, on a busy machine (load average about 20).

## a. Scope

**Customer add-on, the headline**

Predict an expert fluency score (0 to 10) from the sound of one read sentence. Data: speechocean762, 5,000 sentences by 250 speakers, 20 each (checked). Report correlation and accuracy within one point, for a random split and for speakers held out, and show the gap.

**Part A, the classical bake-off**

1. One feature function for every task: P2's MFCC and delta statistics, plus log-mel statistics, zero-crossing rate and spectral centroid.
2. Models: dummy, k-NN, logistic regression, linear and RBF SVM, decision tree, random forest, gradient boosting, and P4's NumPy softmax (question 3).
3. FSDD: the official split, and leave one speaker out.
4. ESC-50: the 5 official folds only. Numbers only, no sound and no pictures of clips.
5. Confusion matrices, ROC and PR curves for "nine against the rest", a learning curve, a `C` curve, PCA by digit and by speaker, k-means ARI.
6. `predict` on a WAV: label and probabilities.

**Part B, training discipline**

7. makemore MLP and BatchNorm on `names.txt`, then on words from LibriSpeech dev-clean transcripts.
8. Manual gradients through a 2-layer MLP with BatchNorm, checked against autograd in float64.
9. A trainer driven by a config: seeds, checkpoint and resume, early stopping, schedules, clipping, run log.
10. An MLP on 12-class Speech Commands log-mel, sanity checks, at least 8 ablation runs, LR range test, histograms.
11. A bug diary: missing `zero_grad()`, BatchNorm left in train mode, shuffled labels.

**Stretch, cheap and on topic:** speaker ID on FSDD with the same features. It shows that the features carry identity, which is why the leak works.
**Not in scope:** the other stretch goals.

The brief wins over the spec: fluency leads the demo, the deck and the README. The code in `learning/voicelab/p06_baselines` stays unread and untouched, as the owner decided.

### How fluency is measured

Fixed before any model is trained.

| Protocol | Train and test | Question |
|---|---|---|
| Random 5-fold | 4,000 and 1,000 clips, speakers shared | What a careless report says |
| **Speaker-held-out 5-fold (headline)** | 4,000 and 1,000 clips, no shared speaker | What a new student gets |
| Leave one speaker out, 250 folds | 4,980 and 20 clips | The brief's strictest form, for ridge and for the best model if time allows |
| Official split | 2,500 and 2,500 clips, 125 new speakers | Comparison with published work |

- **The first two differ only in who is in training.** Same clips scored, same training size, same models, same tuning budget. So the gap is the leak.
- Settings are tuned inside the training folds only. The inner split is random for the random protocol and by speaker for the others.
- **Truth** is the median of five experts, as published in `scores.json` (checked).
- **Within one point** means the prediction, rounded to a whole score, is at most 1 away. Correlation is Pearson on the unrounded prediction.
- **Intervals** resample whole speakers, not clips. The gap gets its own interval.
- Models: dummy mean, constant 8, ridge, k-NN, SVR, random forest, gradient boosting.
- Two feature sets: sound only (headline), and sound plus the known prompt text, which allows words per second.
- Fluency features: speaking and articulation rate from energy peaks, pause ratio, count and mean length of pauses, pitch spread, energy spread, and the MFCC statistics.

**What the labels already show** (checked, from the score files alone):

| Fact | Value | Consequence |
|---|---|---|
| Always answering 8, official test split | 78.5% within one point, 33.3% exact | "Within one" looks good for free. The dummy sits beside every result, plus a figure averaged over score bands |
| Share of score variance that lies between speakers | 77% | Knowing the speaker nearly gives the score |
| Predicting a clip from the same speaker's other 19 scores, no audio | r = 0.86, 95.9% within one | This is the leak at its largest. It becomes a row in the table |
| One expert against the mean of the other four | r = 0.77 to 0.81 | A held-out model far above this would be suspicious |
| Speakers in both official splits | 0 | The official split is speaker-held-out |
| Sentences in both official splits | 52 texts, 2.1% of test clips | Small. Disclosed |

Published fluency correlations on the official split, cited and not reproduced here: 0.753 (GOPT, 2022, uses a speech recognizer) and 0.835 (pre-trained BLSTM, 2023). My estimate for hand-made features is 0.55 to 0.70. I found no published within-one figure.

**What will not be claimed:** no IELTS or TOEFL band, nothing about free speech, nothing about first languages other than Mandarin.

## b. Files and modules

```
p06_baselines/
  __init__.py      constants: rates, labels, seeds
  __main__.py      argparse CLI
  configs/         fsdd, esc50, fluency, commands, mlp (YAML)
  data/            fsdd.py, esc50.py, commands.py, speechocean.py: lists, labels, speakers
  features.py      wav to vector, on P2's code, cached
  fluency.py       rate, pauses, pitch spread
  splits.py        official, leave one speaker out, random, by speaker
  zoo.py           models and search spaces, scaler always inside the pipeline
  bakeoff.py       fit, tune inside folds, score
  metrics.py       accuracy, F1, correlation, within one, speaker bootstrap
  curves.py        learning, C, ROC, PR
  unsupervised.py  PCA, k-means, ARI
  neighbours.py    nearest scored training examples
  makemore.py      MLP and BatchNorm versions
  ninja.py         manual gradients against autograd
  trainer.py       the reusable loop
  mlp.py           the 12-class network, inits, norms
  ablate.py        run list, LR range test, histograms
  runlog.py        one JSON line per run: config, seed, versions, metrics
  reproduce.py     rerun all, compare with the stored numbers
  faults.py        every --inject fault
  plots.py, console.py, demo.py, deck_data.py
  tests/, outputs/
REPORT.md          the spec's results.md and "what I learned"
```

P2 is imported from `../p02-burnprint` on `build/p02` and not edited.

## c. CLI

`./vl -m p06_baselines <subcommand>`

| Subcommand | Flags |
|---|---|
| `demo` | `--clip N --neighbours 3 --no-play --no-pause` |
| `cache` | `--task fsdd,esc50,fluency,commands --jobs` |
| `train` | `--config configs/fsdd.yaml --protocol --model --seed --inject` |
| `fluency` | `--protocol random,speaker,loso,official --features sound,sound+text,mfcc,timing --model --neighbours --inject` |
| `curves`, `unsup`, `speaker-id` | `--task --model` |
| `predict WAV` | `--task fsdd,fluency --neighbours 3` |
| `makemore` | `--corpus names,words --stage original,softmax,tanh,kaiming,batchnorm --steps --samples 10` |
| `ninja` | `--dtype float64,float32 --batch 32` |
| `sanity` | `--check init-loss,overfit,zero-input` |
| `mlp` | `--optimizer sgd,momentum,adamw --lr --schedule none,cosine,warmup-cosine --init kaiming,bad --norm none,batch,layer --dropout --weight-decay --clip --epochs --resume --seed --inject` |
| `ablate` | `--only PREFIX --jobs` |
| `lr-range` | `--optimizer --low --high` |
| `runs` | `--show ID --rerun ID` |
| `reproduce` | `--only STAGE --from-scratch` |

| Fault (`--inject`) | What it shows |
|---|---|
| `leak-speaker` | speakers shared between training and test |
| `leak-select` | features picked on all data before the split |
| `leak-scaler` | scaler fitted on all data; may change almost nothing, and the deck says so if it does |
| `no-zero-grad`, `bn-train-mode`, `shuffled-labels` | the bug diary |
| `bad-init` | first loss far above ln(12) |
| `wrong-rate` | 8 kHz features for a 16 kHz file |

## d. Data and downloads

| Set | Used for | Licence | State |
|---|---|---|---|
| speechocean762 | fluency | CC BY 4.0 on OpenSLR 101 | **to download, 521 MB** |
| FSDD, 3,000 clips, 6 speakers | digits | CC BY-SA 4.0 | in `./data` |
| ESC-50, 2,000 clips | sounds | CC BY-NC 3.0 | in `./data` |
| Speech Commands v0.02 and its 12-class test set | MLP | CC BY 4.0 | in `./data` |
| LibriSpeech dev-clean transcripts | words for makemore | CC BY 4.0 | in `./data` |
| `names.txt` | makemore parity | from makemore (MIT) | in `./data` |

- A Hugging Face mirror of speechocean762 says Apache 2.0. The plan follows OpenSLR, and credits the authors either way.
- For this plan I read the score, age and speaker lists (about 30 MB) from the authors' GitHub repo into my scratch folder. No audio.
- **Children.** 104 of the 250 speakers are 12 or younger and 122 are under 18 (checked). No audio, speaker number, clip number, age or gender of a person is committed or shown. Group results use only "adult" and "under 18".
- **ESC-50's own folds are not perfectly clean.** Four source recordings have clips in two folds, 9 clips in all (checked). The official folds are used as they are, and the report says so.
- Feature caches go to `data/p06_baselines/`, under 1 GB (estimate).

## e. Packages to install

None. scikit-learn 1.9.1, pandas 3.1.1, PyYAML 6.0.3, librosa 1.0.0 and torch 2.15.0+cpu are installed (checked).

- MLflow and W&B are not installed. The plan uses `runlog.py`, one JSON line per run (question 4).
- Gradient boosting is scikit-learn's `HistGradientBoosting`, so LightGBM is not needed.

## f. Tests

| Acceptance criterion | Test | Could be xfail? |
|---|---|---|
| Dummy baseline for every dataset and protocol | `test_results.py` | No |
| FSDD official split, best model at least 95% | `test_results.py` | Unlikely. P4 reached 98.0% on these features |
| Leave-one-speaker-out reported beside it | `test_results.py` | No |
| ESC-50 5-fold mean at least 44.3% | `test_results.py` | Possibly |
| One command regenerates every number bit for bit | `test_reproduce.py` on small stages; the full run is saved as a log | No |
| makemore dev loss: 2.168 (MLP) and 2.105 (BatchNorm) from the lecture notebook, within 0.02 | `test_makemore.py` | Unlikely |
| Manual gradients match autograd, float64 | `test_ninja.py`, limit 1e-6 | No |
| First loss within 5% of ln(12); one batch of 32 below 0.01 | `test_sanity.py` | No |
| MLP beats the zero-input baseline and Part A's best on the 12-class test set | `test_results.py` | Yes, the second half |
| At least 8 logged runs, any run repeatable from its log | `test_runs.py` | No |

Fluency has no pass mark. It is reported as it comes out.

Added tests:

- `test_import.py`: `p06_baselines.__file__` is in this folder, not in voicelab.
- `test_splits.py`: no speaker crosses a held-out split; random and held-out folds have equal sizes; ESC-50 folds match the official file.
- `test_leakage.py`: changing a test clip never changes a fitted scaler or a chosen setting.
- `test_metrics.py`: correlation, within one and the bootstrap against hand-worked examples.
- `test_fluency.py`: a made-up signal with known pauses, rate and pitch gives them back.
- `test_neighbours.py`: a held-out speaker never appears among their own neighbours.
- `test_trainer.py`: stop and resume equals an uninterrupted run, bit for bit.
- `test_privacy.py`: saved outputs contain no speaker or clip number.
- `test_cli.py`: every subcommand parses and every fault changes the output.
- Tests that need data or trained models have a stub version that always runs, the lesson from P7.

## g. The demo, minute by minute

`./vl -m p06_baselines demo`, about 4 minutes with audio.

| Time | Step | See | Hear |
|---|---|---|---|
| 0:00 | 1. The student's problem | what a score is, and what it is not | |
| 0:20 | 2. One answer from a new speaker | sentence, rate, pauses, pitch spread | the clip |
| 0:50 | 3. The score | predicted fluency, then the experts' score | |
| 1:20 | 4. Why that score | the 3 nearest scored training clips | each clip |
| 2:10 | 5. A miss | the clip with a large error, and its features | the clip |
| 2:40 | 6. The flattering number | random split against new speakers | |
| 3:10 | 7. The cheat with no audio | the score guessed from who is speaking | |
| 3:40 | 8. The table | dummy, best model, one expert, published figures | |

Clips are held-out adult speakers. Step 2 uses the clip with the middle error, not the best one. Audio stays in `./data`.

## h. Deck outline

About 28 slides at `study-track/tours/p06.html`. (W) marks a live widget.

| Chapter | Slides |
|---|---|
| Start | 1 title and the two numbers; 2 watch it run; 3 where P6 sits |
| The score | 4 what five experts wrote; 5 always say 8 (W); 6 features of fluency (W: move the pauses); 7 random against new speakers (W: leak size); 8 the cheat with no audio; 9 results and groups |
| Bake-off | 10 one pipeline, scaler inside; 11 k-NN, SVM, trees in one picture (W: `C` and `gamma`); 12 digits, two protocols; 13 PCA by digit and by speaker (W); 14 sounds, five folds; 15 learning curve; 16 ROC against PR (W) |
| Training | 17 loss at the start, ln(12) (W); 18 manual backprop; 19 BatchNorm; 20 makemore samples; 21 optimizers and learning rate (W); 22 ablation table; 23 MLP against the best classical model |
| Own it | 24 bug diary (W: guess the bug from its curve); 25 break it; 26 code map and numbers; 27 defend it; 28 quiz and your day |

Deck sound: up to 4 fluency clips from adults, credited (question 2), plus FSDD digits, credited.

## i. Compute

| Probe, 1 thread, busy machine | Time |
|---|---|
| P2 feature vector, 1 s clip | 4.8 ms |
| P2 feature vector, 5 s clip | 27 ms |
| Pitch track (pYIN), 4 s clip | 127 ms |
| One makemore step, batch 32 | 0.34 ms |
| One MLP step, batch 256, 4,000 inputs, 2 x 256 hidden | 44 ms |

| Work | Estimate |
|---|---|
| Fluency features: 5,000 clips, 8 processes | 2 min |
| Speech Commands features: about 45,000 clips, 8 processes | 1 to 2 min |
| ESC-50 and FSDD features | under 1 min |
| FSDD and ESC-50 bake-offs, tuning included | 10 to 15 min |
| Fluency, four protocols | 15 to 20 min |
| 12-class classical models, RBF SVM on about 37,000 clips is the slow one | 10 to 20 min |
| makemore, 200,000 steps, five stages | 1 to 2 min each |
| MLP: 20 epochs is about 2 min on 1 thread; about 20 runs, 6 at a time | 10 to 15 min |

- **Quiet windows: 7 asked for, each 25 minutes or less.** Four for the first pass (bake-offs, fluency, 12-class classical, ablations), three for the full `reproduce` run.
- No timing result is claimed in this build, so nothing depends on an idle machine. The windows are for courtesy.
- **Bit for bit:** each fit runs in its own process with 1 thread, set inside the process. That removes thread order as a source of change. The promise covers this machine and these package versions, not other CPUs. `reproduce` compares exact values and exits with an error on any difference. Times are kept out of the compared file.
- `reproduce` checks the lock before each stage that starts several processes. It runs in stages, because the whole takes longer than 3 minutes.
- The 12-class test set is scored once per model, after the choice on validation data.

## j. Risks and open questions

**Risks**

1. **The model may barely beat "always say 8"** on within one point. Correlation and the band-averaged figure will then carry the story, and the deck will lead with that.
2. **The gap may be small.** Averaged features may not identify 250 speakers well. If so, that is the finding, and the no-audio cheat still shows the danger.
3. **Children sound different.** Age may stand in for skill. Results are split by adult and under 18.
4. **Recording conditions may give away the speaker** or the score. A run on timing features only shows how much is left without them.
5. **The MLP may lose to the RBF SVM** on 12 classes. The test is then marked xfail with both numbers.
6. **"Listen to 20 clips per dataset" and three error findings need ears.** The build plays and lists them. Findings are made from measured features, and the listening column stays open for the owner.

**Questions for the orchestrator**

1. **Children's recordings.** `CLAUDE.md` says "no real child data", and your assignment allows this set. May I train on all 250 speakers? I recommend yes, for numbers only, because the published split needs them. The alternative is the 128 adults, with no published comparison.
2. **Deck sound from speechocean762.** The licence allows it. May up to 4 credited clips from adults go in `study-track/assets/p06/`, and none in the public repo? The alternative is no clips, and charts only.
3. **P4's softmax.** The spec wants it in the bake-off, and the import list names only P2. May I import `p04_gradlab` read-only from its checkout? The alternative is to leave it out and quote P4's 96.7%.
4. **Run log.** Is a plain JSON-lines log fine in place of MLflow? MLflow brings many dependencies into an environment four agents share.
5. **Seven quiet windows**, and one 521 MB download. Is that fine?

## k. Build order

| Milestone | Done when |
|---|---|
| M1 Download, data lists, splits, import test | split tests pass |
| M2 Features and caches | made-up-signal tests pass |
| M3 Bake-off on FSDD and ESC-50 | tables with dummies saved |
| M4 Fluency, four protocols | headline, gap and intervals saved |
| M5 Curves, PCA, k-means, speaker ID | plots saved |
| M6 makemore and manual gradients | parity numbers saved |
| M7 Trainer and sanity checks | first loss, one batch and resume tests pass |
| M8 12-class classical models, MLP, ablations, bug diary | run log complete, test set scored once |
| M9 Demo, `predict`, faults | demo runs end to end |
| M10 Full `reproduce` | no difference found |
| M11 `REPORT.md`, README, `NOTICE.md`, deck | every number traced to `outputs/` |
| M12 Full tests, push, PR | finish report sent |

## l. What changed after approval

- **Adults only.** The owner's rule is "no real child data". So every fluency number uses the 128 adult speakers, 2,560 clips. The official split is cut down the same way and cannot be compared with published numbers. Points above that mention 250 speakers or an "under 18" group did not happen.
- **P4 import approved.** `p04_gradlab` is read from its own checkout and never edited.
- **Run log.** One JSON line per run, as planned. No MLflow.
- **Added while building:** two extra seeds of the base run, the within-speaker correlation, the wrong-sample-rate check and the `findings` command.
