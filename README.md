# Speakscore

Gives a language student instant speaking-fluency feedback, scored without leaking the student into the test set.

P6 of the voice AI study track: **Baselines and Training Discipline**. Private repo.

**Customer:** TOEFL and IELTS test-prep schools.

**Their pain:** "My students can't tell whether their IELTS speaking answer is a 6 or a 7 until a teacher has time."

**Status:** Not started here. An unreviewed partial build from 9 Nov sits in `learning/voicelab/p06_baselines`; ask the user before reusing, moving or deleting it.

## Run it

From this folder, once it is built:

```
./vl -m p06_baselines demo
./vl -m pytest p06_baselines -q
```

`./vl` runs the shared voicelab environment on 8 of the 16 cores at low priority.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p06.html`
- `CLAUDE.md`: the rules the building agent follows.
