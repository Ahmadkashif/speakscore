# Speakscore: results

Every number comes from `./vl -m p06_baselines reproduce`. The text of each run is in `p06_baselines/outputs/log_<stage>.txt`, the numbers in `results.json`. Seed 6.

**This is not an IELTS or TOEFL band predictor.** It predicts the 0 to 10 fluency score that five experts gave to short read sentences. No test-prep school, teacher or student took part.

## The short version

1. **The split decides the result.** The same model on the same clips scores 0.891 on a random split and 0.834 on speakers it has never met. k-NN is the best of the five real models on the random split and the worst on new speakers.
2. **A model with no audio wins the random split.** Answering with the speaker's average score from training gives 0.920. On new speakers it has nothing to say.
3. **Always answering 8 is right within one point 62.2% of the time.** On the full official test split, children's labels included, it is 78.5%. So "within one point" means nothing without that number beside it.
4. **It finds fluent people. It hardly finds a person's better try.** Correlation is 0.923 over speakers' averages and 0.350 inside one speaker's 20 clips.

## Acceptance

| Mark from the spec | Result | |
|---|---|---|
| Dummy baseline for every dataset and protocol | in every table | met |
| FSDD official split, at least 95% | 99.0% | met |
| Leave-one-speaker-out beside it, gap explained | 71.8%, section 3 | met |
| ESC-50, official 5 folds, at least 44.3% | 57.8% | met |
| One command regenerates every number bit for bit | all 17 stages identical on a second run, networks trained again | met |
| makemore dev loss near the lecture's | largest difference 0.007 (goal 0.02) | met |
| Manual gradients match autograd | worst 1.4e-17 in float64, 9.3e-09 in float32 | met |
| First loss within 5% of ln(12) = 2.485 | 2.488 | met |
| Overfit one batch, loss under 0.01 | 0.0019, under 0.01 at step 96 | met |
| Network beats the empty input and the best classical model | 83.6% against 8.6% and 74.4% | met |
| At least 8 logged runs, each reproducible | 23 runs in `runs.jsonl`; all trained twice, equal bits | met |

## 1. Data, and who is not in it

speechocean762 (OpenSLR 101, CC BY 4.0) holds 5,000 read English sentences by 250 people whose first language is Mandarin. Five experts scored each for fluency. The truth is the median.

**Adults only.** 128 of the 250 speakers are 18 or older. This build uses their 2560 clips. Audio of the others was never written to disk. So "official split" below means its adult part, and it cannot be compared with published numbers.

| Before any model | Within one point | Same, four score levels count equally |
|---|---|---|
| Always 8 | 62.2% | 35.1% |
| One expert, against the median of the other four | 57.0% | |

- One expert's correlation with the other four is 0.829. The experts agree on the order and use the scale differently.
- 86.4% of the variance in scores lies between speakers. That is why a leaked speaker is worth so much.

## 2. Fluency

| Model | Random split, r | New speakers, r | Gap | Official split, adults, r | New speakers, within one | Same, levels equal |
|---|---|---|---|---|---|---|
| always 8 | none | none |  | none | 62.2% | 35.1% |
| k-NN | 0.903 | 0.779 | +0.124 | 0.738 | 84.6% | 63.0% |
| ridge | 0.863 | 0.811 | +0.051 | 0.798 | 85.5% | 70.1% |
| SVR | 0.897 | 0.819 | +0.078 | 0.799 | 86.0% | 66.7% |
| random forest | 0.886 | 0.833 | +0.053 | 0.814 | 88.6% | 66.7% |
| **boosting** | 0.891 | 0.834 | +0.057 | 0.814 | 87.3% | 67.0% |
| speaker lookup | 0.920 | none |  | none | 57.5% | 34.0% |

- **Correlation (r)** says how well the model orders clips the way the experts do. For the chosen model on new speakers it is 0.834, with a 95% interval of 0.80 to 0.86 from redrawing whole speakers.
- **Within one point** says how often a student would see a score the experts would accept. It is 87.3% on new speakers and 93.9% on the random split.
- **Levels equal** gives weak and strong readers the same say. It falls to 67.0%, because weak readers are rare and scored badly.
- **Gap** is what sharing speakers adds. All five intervals stay above zero.
- Boosting is the headline because it had the best score inside the training speakers. The random forest is equal within luck.
- Leave-one-speaker-out, all 128 speakers in turn: ridge r 0.824, 86.6% within one, SVR r 0.832, 87.5% within one. That agrees with the 5-fold numbers.
- Published on the full official split, children included, not reproduced here: GOPT 0.753, a BLSTM with pretraining 0.835.

What does the work (random forest):

| Features | Random split | New speakers |
|---|---|---|
| clip length only | 0.731 | 0.726 |
| timing and melody, 14 numbers | 0.805 | 0.765 |
| voice only, 162 averages | 0.847 | 0.728 |
| both (the headline set) | 0.886 | 0.833 |
| both, and the sentence is known | 0.896 | 0.853 |

A stopwatch gets 0.726 with the forest and 0.756 with an SVR, so 0.834 is not far above it. Voice averages lose most when the speaker is new.

Leaks switched on one at a time (ridge, new speakers, honest r 0.811): shared speakers 0.860; features picked with test clips in view 0.804 against 0.798 done right; scaler fitted on all clips 0.811, no visible change.

The same features name the speaker 92.0% of the time out of 128. Averaged MFCCs are not anonymous.

## 3. Digits (FSDD)

| Model | Official split % | New speaker % | Worst to best speaker % |
|---|---|---|---|
| P4 softmax | 97.7 | 68.5 | 45.6 to 76.6 |
| RBF SVM | 99.0 | 71.8 | 63.4 to 78.0 |
| boosting | 98.0 | 61.2 | 51.8 to 72.2 |
| dummy | 10.0 | 10.0 | 10.0 to 10.0 |
| k-NN | 92.7 | 51.5 | 40.6 to 67.4 |
| linear SVM | 98.3 | 68.4 | 55.8 to 76.4 |
| logistic L1 | 97.7 | 68.1 | 43.2 to 77.0 |
| logistic L2 | 98.0 | 69.0 | 46.6 to 78.4 |
| random forest | 98.0 | 61.2 | 51.2 to 72.8 |
| tree | 80.0 | 37.5 | 22.8 to 51.6 |

- **Why the gap.** The official split has all six speakers on both sides. Leaving one out trains on five voices, and five are too few to learn what stays the same between people.
- **Accuracy** is the share of clips labelled right. **Macro F1** averages the classes; with 300 clips per digit it says the same thing here.
- **Unsupervised.** k-means finds speakers (adjusted Rand index 0.75), not digits (0.06).
- **Nine against the rest.** ROC-AUC 0.990 looks finished. Average precision 0.948 shows that some alarms are still wrong.
- **C of the RBF SVM.** New speakers stop gaining at about C = 10, and do not get worse after it.
- **Wrong rate.** Files saved at 16 kHz and read as 8 kHz drop a 98% model to 10%, with no error message.

## 4. Everyday sounds (ESC-50)

| Model | Five folds % | Lowest to highest fold % | Published % |
|---|---|---|---|
| P4 softmax | 56.0 | 53.0 to 59.5 |  |
| RBF SVM | 57.4 | 53.2 to 61.0 | 39.6 (SVM) |
| boosting | 52.9 | 47.8 to 59.8 |  |
| dummy | 2.0 | 2.0 to 2.0 |  |
| k-NN | 39.2 | 36.2 to 41.5 | 32.2 |
| linear SVM | 55.6 | 49.5 to 58.0 |  |
| logistic L2 | 57.8 | 54.0 to 61.0 |  |
| random forest | 52.2 | 49.8 to 56.0 | 44.3 |
| tree | 26.5 | 22.0 to 29.8 |  |

- **Mean over the official folds** is the only number that can be compared with the published table. The best model beats its random forest by 13.5 points. The table also lists an early CNN at 64.5% and people at 81.3%.
- Four source recordings have cuts in two official folds, 9 clips in all. That is 0.5% of the set, and it was left as published.
- ESC-50 is CC BY-NC. Only numbers are shown: no audio and no picture of a clip.

## 5. Three errors, traced to measured features

1. **Quick weak readers score too high.** Of the 168 clips the experts gave 4 or less, 73 were scored more than 1.5 points too high. They last a median 5.6 s, against 8.4 s for the rest, with fewer pauses. The model takes short for fluent. Knowing the sentence helps (r 0.853).
2. **Digits: the voice is louder than the word.** In standard units a clip lies 11.5 from the center of its own digit, while two digits' centers are 7.3 apart. "Zero" is heard as "three" 54 times, and they are the second nearest of 45 pairs.
3. **Sounds: the mix-ups are neighbors.** Wind heard as helicopter is the nearest of 1,225 pairs, chainsaw and sea waves the third, engine and washing machine the sixth. Averages over time cannot separate them. Two of the six commonest mix-ups are not near, so this is not the whole story.

## 6. The network

An MLP with two hidden layers of 256 on 40 by 101 log-mel pictures, 12 classes, 15 epochs.

| Official test set, 4,890 clips | Accuracy | Macro F1 |
|---|---|---|
| Network (lr 0.003) | 83.6% | 83.5% |
| RBF SVM | 74.4% | 74.3% |
| logistic L2 | 71.7% | 71.4% |
| P4 softmax | 71.0% | 70.6% |
| boosting | 67.5% | 67.2% |
| random forest | 66.0% | 65.4% |
| k-NN | 51.1% | 50.5% |
| tree | 46.3% | 45.7% |
| dummy | 8.6% | 1.3% |
| Network, empty pictures | 8.6% | 1.3% |

- **Accuracy here** was read once, after the validation clips had chosen the run. The network sees the order of sounds, and the classical models see only averages.
- P7's small CNN reached 94.23% on the same clips with 23,180 weights.

| Run | Validation accuracy | Against base |
|---|---|---|
| base | 84.0% |  |
| optimizer sgd | 79.0% | -5.0 |
| optimizer momentum | 83.2% | -0.8 |
| lr 0.0001 | 77.1% | -6.9 |
| lr 0.0003 | 81.5% | -2.5 |
| lr 0.003 | 85.2% | +1.2 |
| lr 0.01 | 85.0% | +1.0 |
| init bad | 64.4% | -19.6 |
| norm none | 84.7% | +0.7 |
| norm none, init bad | 25.6% | -58.4 |
| norm layer | 82.7% | -1.3 |
| dropout 0 | 84.9% | +0.9 |
| dropout 0.5 | 78.3% | -5.7 |
| weight decay 0 | 84.1% | +0.1 |
| weight decay 0.1 | 83.6% | -0.4 |
| schedule none | 83.9% | -0.1 |
| schedule warmup | 84.0% | -0.0 |
| seed 7 | 83.8% | -0.2 |
| seed 8 | 83.4% | -0.6 |
| zero input | 8.9% | -75.1 |
| bug: no zero_grad | 83.1% | -0.9 |
| bug: BatchNorm in train mode | 22.6% | -61.4 |
| bug: shuffled labels | 9.0% | -75.0 |

- **Seeds.** Two other seeds moved the base run by at most 0.6 points, so smaller gaps mean nothing.
- **Three bugs planted on purpose.** Shuffled labels keep the loss at ln(12). BatchNorm left in training mode ruins validation from epoch 1. A missing `zero_grad()` costs about one point and would pass unnoticed.

makemore, 200,000 steps each:

| Version | Dev loss | Lecture |
|---|---|---|
| original | 2.1751 | 2.1682 |
| softmax | 2.1311 | 2.13 |
| tanh | 2.1027 | 2.1027 |
| kaiming | 2.1070 | 2.1070 |
| batchnorm | 2.1057 | 2.1048 |

On words from LibriSpeech transcripts the dev loss is 2.076.

## 7. Same bits, twice

Done here on 22 and 23 December: every stage was run again and compared, with all 23 network runs and the letter models trained from nothing. All 17 were identical. With 7 processes that took 33 minutes, in two sittings. The promise holds for this machine and these versions (scikit-learn 1.9.1, torch 2.15.0+cpu).

One bug was found on the way. The cap of one thread per job ran before scikit-learn had loaded its threading library, so boosting ignored it, and one fit was not done after 8 minutes. With a real cap a fit took 9 seconds. The affected stages were rerun.

## 8. Limits

- Read sentences by adults with one first language. Free speech, other accents and other microphones were not tested.
- Six speakers in FSDD. The new-speaker numbers there swing by 15 points from one person to the next.
- Few weak readers: 42 clips scored 0 to 3, and only 9.5% of them are scored within one point.
- The owner's own voice was not scored.
