# Speakscore

Gives a language student instant speaking-fluency feedback, scored without leaking the student into the test set.

P6 of a 20-build voice AI portfolio: **Baselines and Training Discipline**. Written with Claude Code; `CLAUDE.md` holds the rules the agent follows.

**Customer:** TOEFL and IELTS test-prep schools.

**The problem, in their words** (paraphrased from research notes): "My students can't tell whether their IELTS speaking answer is a 6 or a 7 until a teacher has time."

**Status:** Not started here. An unreviewed partial build from 9 Nov sits in `learning/voicelab/p06_baselines`; ask the owner before reusing, moving or deleting it.

## Run it

From this folder, once it is built:

```
./vl -m p06_baselines demo
./vl -m pytest p06_baselines -q
```

`./vl` runs the shared environment of the study-track workspace on 8 of the 16 cores at low priority. Outside that workspace, use any Python 3.12 environment with numpy, scipy, torch (CPU) and the packages in `requirements-extra.txt`.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p06.html`
- `CLAUDE.md`: the rules the building agent follows.

## Licence

Code and docs: MIT (see `LICENSE`). Third-party data and anything derived from it keep their own licences, listed in `NOTICE.md`.
