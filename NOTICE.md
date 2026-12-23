# Third-party material

The code and docs in this repo are MIT-licensed (see `LICENSE`). **No audio is in this repo.** The files below were made from other people's datasets and keep the licence of their source.

| Files in `p06_baselines/outputs/` | Made from | Licence of the source |
|---|---|---|
| `log_demo.txt` (five sentences from the transcripts, with scores), `log_fluency*.txt`, `log_labels.txt`, `log_faults.txt` | speechocean762 | CC BY 4.0 |
| `confusion_fsdd.png`, `pca.png`, `nine_roc_pr.png`, `log_digits*.txt` | Free Spoken Digit Dataset | CC BY-SA 4.0 |
| `bug_diary.png`, `lr_range.png`, `runs.jsonl`, `log_commands.txt`, `log_ablate.txt`, `log_sanity.txt`, `log_mlp_test.txt` | Speech Commands v0.02 | CC BY 4.0 |
| `log_sounds.txt`, and the ESC-50 numbers in `log_findings.txt` and `results.json` | ESC-50. Numbers only: no sound, and no picture of a clip. | CC BY-NC 3.0 |
| `log_makemore.txt` | names.txt; words counted in LibriSpeech dev-clean transcripts | MIT (makemore repo); CC BY 4.0 |

## Sources

- **speechocean762**: Junbo Zhang and others, "speechocean762: An Open-Source Non-native English Speech Corpus for Pronunciation Assessment", 2021. https://www.openslr.org/101. Only speakers aged 18 or older are used. No speaker number, clip number, age or gender is in this repo. The study-track deck plays four adult clips, with their volume evened out, under the same licence.
- **Free Spoken Digit Dataset**: Zohar Jackson and others. https://github.com/Jakobovski/free-spoken-digit-dataset
- **Speech Commands v0.02**: Pete Warden, Google, 2018. https://arxiv.org/abs/1804.03209
- **ESC-50**: Karol J. Piczak, "ESC: Dataset for Environmental Sound Classification", 2015. https://github.com/karolpiczak/ESC-50. Its licence does not allow commercial use.
- **LibriSpeech**: Vassil Panayotov, Guoguo Chen, Daniel Povey, Sanjeev Khudanpur. https://www.openslr.org/12
- **makemore and names.txt**: Andrej Karpathy. https://github.com/karpathy/makemore. `makemore.py` and `ninja.py` follow the lectures "Building makemore" parts 3 and 4 and are written anew.

## Code from earlier builds

Three packages of the same portfolio are imported, not copied: `p01_phoneline` (toneline: audio files, resampling, STFT), `p02_features` (burnprint: log-mel, MFCC, averaged features) and `p04_gradlab` (coldhum: softmax regression in NumPy). All three are MIT-licensed.

Licences: https://creativecommons.org/licenses/by/4.0/, https://creativecommons.org/licenses/by-sa/4.0/, https://creativecommons.org/licenses/by-nc/3.0/

The datasets and the trained models live in `./data` and are never committed.

## Telemetry in onnxruntime

The shared environment has onnxruntime 1.31.1, which includes a client for Microsoft's telemetry collector and keeps a device ID and an event queue in `~/.cache/Microsoft/DeveloperTools/.onnxruntime/`. `./vl` sets `ORT_DISABLE_TELEMETRY=1`, so any run here that loads onnxruntime, directly or through another library, leaves it off. In a test with a fresh cache folder, that setting stopped it writing either file. Runs made before 24 December 2026 did not have it set.
