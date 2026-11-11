"""
03_assign_timelines.py

For each sampled persona:
  1. Filter the life-event library down to events that are plausible given
     the persona's age / marital_status / occupation.
  2. Sample a timeline of 3-5 events (with at least one destabilizing and
     the possibility of a recovery/stabilizing event later on), spaced
     across time steps t0..t(k).
  3. Simulate a simple latent psychological state trajectory:
        state[t] = state[t-1] * decay_rate(t) + event_impact[t]
     decayed back toward 0 between events, so downstream post-generation
     (Day 2, LLM-based) has a numeric target to condition on and later
     validate against (e.g. change-point detection on generated posts).

This script does NOT call any LLM -- it only builds the structured
timeline + latent-state skeleton that Day 2's generation step will
narrate into actual social-media-style text.

Input : data/processed/sampled_personas.csv
        data/processed/life_event_library.json
Output: data/processed/persona_timelines.csv   (long format, one row per event/step)
        data/processed/persona_timelines.json  (nested, one entry per persona)
"""

import json
import os

import numpy as np
import pandas as pd

PROC_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")


def load_inputs():
    personas_path = os.path.join(PROC_DIR, "sampled_personas.csv")
    events_path = os.path.join(PROC_DIR, "life_event_library.json")

    personas = pd.read_csv(personas_path)
    with open(events_path) as f:
        events = json.load(f)
    return personas, events


def eligible_events(persona: pd.Series, events: list) -> list:
    age = persona["age"]
    marital = persona.get("marital_status", None)
    occupation = persona.get("occupation", None)

    out = []
    for e in events:
        if not (e["min_age"] <= age <= e["max_age"]):
            continue
        if e["eligible_marital"] is not None and marital not in e["eligible_marital"]:
            continue
        if e["eligible_occupation"] is not None and occupation not in e["eligible_occupation"]:
            continue
        out.append(e)
    return out


def build_timeline(persona: pd.Series, events: list, rng: np.random.Generator,
                    n_events: int = 4, baseline_decay: float = 0.5):
    """Returns a list of step dicts: t, event_id, event_label, category,
    impact, latent_state (post-event), is_baseline."""

    candidates = eligible_events(persona, events)
    if not candidates:
        candidates = events  # fallback: no persona-specific constraints matched

    # Ensure diversity: don't pick the exact same event twice unless the
    # pool is smaller than n_events.
    n_pick = min(n_events, len(candidates))
    chosen_idx = rng.choice(len(candidates), size=n_pick, replace=False)
    chosen = [candidates[i] for i in chosen_idx]

    # Sort chosen events with a mild narrative heuristic: destabilizing
    # events first, a chance of a recovery/stabilizing event later.
    chosen.sort(key=lambda e: e["impact"])  # most negative first

    timeline = []
    state = 0.0
    t = 0

    # t0 baseline (pre-event) row
    timeline.append({
        "t": t, "event_id": "baseline", "event_label": "Baseline (no event)",
        "category": "baseline", "impact": 0, "latent_state": round(state, 2),
    })

    for e in chosen:
        t += 1
        decay_rate = baseline_decay * e["decay_modifier"]
        state = state * (1 - decay_rate) + e["impact"]
        state = float(np.clip(state, -10, 10))
        timeline.append({
            "t": t, "event_id": e["event_id"], "event_label": e["label"],
            "category": e["category"], "impact": e["impact"],
            "latent_state": round(state, 2),
        })

    # One follow-up "quiet" step at the end to show partial recovery/decay
    t += 1
    state = state * (1 - baseline_decay)
    timeline.append({
        "t": t, "event_id": "followup", "event_label": "Follow-up (no new event)",
        "category": "followup", "impact": 0, "latent_state": round(state, 2),
    })

    return timeline


def main(seed: int = 42, n_events: int = 4):
    personas, events = load_inputs()
    rng = np.random.default_rng(seed)

    long_rows = []
    nested = []

    for _, persona in personas.iterrows():
        pid = persona["uuid"]
        timeline = build_timeline(persona, events, rng, n_events=n_events)

        for step in timeline:
            row = {"persona_id": pid, **step}
            long_rows.append(row)

        nested.append({
            "persona_id": pid,
            "age": int(persona["age"]),
            "sex": persona.get("sex"),
            "marital_status": persona.get("marital_status"),
            "occupation": persona.get("occupation"),
            "planning_area": persona.get("planning_area"),
            "timeline": timeline,
        })

    long_df = pd.DataFrame(long_rows)
    long_path = os.path.join(PROC_DIR, "persona_timelines.csv")
    long_df.to_csv(long_path, index=False)

    json_path = os.path.join(PROC_DIR, "persona_timelines.json")
    with open(json_path, "w") as f:
        json.dump(nested, f, indent=2)

    print(f"Built timelines for {len(nested)} personas")
    print(f"  long format -> {long_path}  ({len(long_df)} rows)")
    print(f"  nested json -> {json_path}")

    print("\nSample timeline (first persona):")
    print(json.dumps(nested[0], indent=2))

    print("\nEvent category frequency across cohort:")
    event_only = long_df[~long_df["category"].isin(["baseline", "followup"])]
    print(event_only["category"].value_counts())


if __name__ == "__main__":
    main()
