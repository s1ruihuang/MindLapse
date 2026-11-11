# MHSM@ICDM'26 — Life-Event-Driven Longitudinal CMH Simulation

Data pipeline (Day 1) for: *simulating persona-conditioned, life-event-driven
psychological state trajectories* using `nvidia/Nemotron-Personas-Singapore`
as the population seed, to be narrated into longitudinal synthetic
social-media posts on Day 2 (LLM generation) and evaluated on Day 3.

## Status

This has been run end-to-end on a **20-row demo sample** (hand-extracted
from the HF dataset viewer) because this sandbox cannot reach
`huggingface.co` directly. The pipeline is otherwise ready for the full
148k-row dataset — see "Running with the full dataset" below.

## Folder structure

```
mhsm_project/
├── data/
│   ├── raw/
│   │   ├── personas_sample20.csv     # 20-row demo sample (for testing only)
│   │   └── personas_full.csv         # <- put full HF download here (not present)
│   └── processed/
│       ├── sampled_personas.csv      # output of 01_stratified_sample.py
│       ├── life_event_library.json   # output of 02_life_event_library.py
│       ├── persona_timelines.csv     # output of 03_assign_timelines.py (long format)
│       └── persona_timelines.json    # output of 03_assign_timelines.py (nested)
├── scripts/
│   ├── 00_download_dataset.py        # run OUTSIDE this sandbox (needs HF access)
│   ├── 01_stratified_sample.py       # stratified sampling by age x marital x occupation
│   ├── 02_life_event_library.py      # life-event definitions (Holmes-Rahe-inspired)
│   └── 03_assign_timelines.py        # assigns timelines + simulates latent state
└── notes/
```

## Pipeline

1. **`00_download_dataset.py`** *(run locally / Colab, not in this sandbox)*
   Pulls the full dataset via `datasets.load_dataset(...)` and saves
   `data/raw/personas_full.csv`.

2. **`01_stratified_sample.py`**
   Stratifies personas by `age_bucket x marital_status x occupation` so
   the cohort covers different life stages (young adult / adult / midlife /
   senior) rather than being randomly skewed. Falls back to the 20-row
   demo sample if the full dataset isn't present.
   ```
   python 01_stratified_sample.py --n 150 --seed 42
   ```

3. **`02_life_event_library.py`**
   Defines ~14 life events across career / relationship / family / health /
   life-transition categories, each with a signed stress-impact score
   (loosely calibrated against the Holmes-Rahe Social Readjustment Rating
   Scale) and eligibility rules (age range, marital status, occupation).
   This is the auditable, swappable "assumptions" artifact for the paper's
   methodology section.

4. **`03_assign_timelines.py`**
   For each sampled persona: filters the event library down to what's
   plausible for that persona, samples 3-5 events, and simulates a simple
   decaying latent psychological state trajectory:
   `state[t] = state[t-1] * (1 - decay_rate) + impact[t]`.
   This numeric trajectory is the target that Day 2's LLM generation step
   will narrate into actual social-media-style posts, and that Day 3's
   validation step will try to recover via change-point detection /
   sentiment scoring on the generated text.

## Running with the full dataset

```bash
pip install datasets huggingface_hub pandas numpy
python scripts/00_download_dataset.py        # produces data/raw/personas_full.csv
python scripts/01_stratified_sample.py --n 150 --seed 42
python scripts/02_life_event_library.py
python scripts/03_assign_timelines.py
```

## Next steps (Day 2 — not yet implemented)

- For each `(persona, timeline)` pair, prompt an LLM to narrate each
  timeline step into 3-5 social-media-style posts, conditioned on:
  persona background text + current event + latent_state value.
  Half the cohort can be run through a "control" variant (flat/neutral
  latent state) to serve as negative examples.
- Log `persona_id, t, event_id, latent_state, post_text, timestamp`.

## Known limitations to state in the paper

- Life-event eligibility rules and impact scores are researcher-defined
  approximations, not derived from clinical data — flag this explicitly
  as a limitation, and consider a sensitivity analysis (Day 3, if time
  allows) showing results hold across plausible variations of the impact
  scores.
- The 20-row demo sample used in this sandbox has some free-text fields
  manually shortened from the original (truncated in the HF dataset
  viewer); it is for pipeline testing only — re-run everything on the
  full download before generating anything intended for the actual paper.
