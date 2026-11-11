"""
02_life_event_library.py

Defines the life-event library used to build each persona's timeline.

Each event has:
  - category        : career / relationship / health / family / life_transition
  - impact           : signed stress impact on latent psychological state,
                        loosely calibrated against the Holmes-Rahe Social
                        Readjustment Rating Scale (1967), rescaled to
                        [-10, +10] (negative = destabilizing, positive = stabilizing)
  - min_age/max_age   : plausible age range
  - eligible_marital  : which marital_status values make this event plausible
                        (None = no restriction)
  - eligible_occupation: which occupation values make this event plausible
                        (None = no restriction)
  - decay_modifier    : multiplier applied to the persona's baseline
                        emotional-recovery rate after this event (some
                        events - e.g. bereavement - suppress recovery for
                        longer than others)

This is a design artifact, not a data file with real user data -- it
encodes assumptions researchers should be able to inspect, critique, and
swap out (that inspectability is itself part of the paper's methodology
section).

Output: data/processed/life_event_library.json
"""

import json
import os

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
os.makedirs(OUT_DIR, exist_ok=True)

LIFE_EVENT_LIBRARY = [
    # --- career ---
    {
        "event_id": "job_loss",
        "category": "career",
        "label": "Sudden job loss / retrenchment",
        "impact": -8,
        "min_age": 20, "max_age": 65,
        "eligible_marital": None,
        "eligible_occupation": None,
        "decay_modifier": 0.6,
    },
    {
        "event_id": "job_search_rejection",
        "category": "career",
        "label": "Repeated rejection in job search",
        "impact": -5,
        "min_age": 18, "max_age": 40,
        "eligible_marital": None,
        "eligible_occupation": ["Unemployed"],
        "decay_modifier": 0.8,
    },
    {
        "event_id": "promotion",
        "category": "career",
        "label": "Promotion / career advancement",
        "impact": 5,
        "min_age": 22, "max_age": 60,
        "eligible_marital": None,
        "eligible_occupation": None,
        "decay_modifier": 1.0,
    },
    {
        "event_id": "career_goal_setback",
        "category": "career",
        "label": "Missed a stated career/certification goal",
        "impact": -4,
        "min_age": 20, "max_age": 55,
        "eligible_marital": None,
        "eligible_occupation": None,
        "decay_modifier": 0.85,
    },
    {
        "event_id": "retirement",
        "category": "career",
        "label": "Retirement transition",
        "impact": -3,
        "min_age": 60, "max_age": 75,
        "eligible_marital": None,
        "eligible_occupation": ["Retired"],
        "decay_modifier": 0.7,
    },

    # --- relationship / family ---
    {
        "event_id": "divorce_separation",
        "category": "relationship",
        "label": "Divorce / separation",
        "impact": -9,
        "min_age": 25, "max_age": 70,
        "eligible_marital": ["Married"],
        "eligible_occupation": None,
        "decay_modifier": 0.5,
    },
    {
        "event_id": "marriage",
        "category": "relationship",
        "label": "Marriage",
        "impact": 6,
        "min_age": 22, "max_age": 55,
        "eligible_marital": ["Single"],
        "eligible_occupation": None,
        "decay_modifier": 1.0,
    },
    {
        "event_id": "bereavement_spouse",
        "category": "relationship",
        "label": "Bereavement of spouse",
        "impact": -10,
        "min_age": 45, "max_age": 100,
        "eligible_marital": ["Married"],
        "eligible_occupation": None,
        "decay_modifier": 0.35,
    },
    {
        "event_id": "child_leaving_home",
        "category": "family",
        "label": "Child leaving home / empty nest",
        "impact": -3,
        "min_age": 45, "max_age": 70,
        "eligible_marital": ["Married", "Divorced/Separated"],
        "eligible_occupation": None,
        "decay_modifier": 0.8,
    },
    {
        "event_id": "caregiving_burden",
        "category": "family",
        "label": "New caregiving responsibility for aging parent",
        "impact": -6,
        "min_age": 35, "max_age": 65,
        "eligible_marital": None,
        "eligible_occupation": None,
        "decay_modifier": 0.7,
    },

    # --- health / life transition ---
    {
        "event_id": "chronic_health_diagnosis",
        "category": "health",
        "label": "New chronic health diagnosis",
        "impact": -7,
        "min_age": 30, "max_age": 100,
        "eligible_marital": None,
        "eligible_occupation": None,
        "decay_modifier": 0.6,
    },
    {
        "event_id": "financial_strain",
        "category": "life_transition",
        "label": "Sudden financial strain / debt",
        "impact": -6,
        "min_age": 20, "max_age": 70,
        "eligible_marital": None,
        "eligible_occupation": None,
        "decay_modifier": 0.75,
    },
    {
        "event_id": "relocation",
        "category": "life_transition",
        "label": "Relocation / moving house",
        "impact": -2,
        "min_age": 18, "max_age": 80,
        "eligible_marital": None,
        "eligible_occupation": None,
        "decay_modifier": 0.9,
    },
    {
        "event_id": "renewed_purpose",
        "category": "life_transition",
        "label": "Started a new meaningful project / volunteering role",
        "impact": 4,
        "min_age": 18, "max_age": 100,
        "eligible_marital": None,
        "eligible_occupation": None,
        "decay_modifier": 1.0,
    },
]


def main():
    out_path = os.path.join(OUT_DIR, "life_event_library.json")
    with open(out_path, "w") as f:
        json.dump(LIFE_EVENT_LIBRARY, f, indent=2)
    print(f"Wrote {len(LIFE_EVENT_LIBRARY)} life events -> {out_path}")

    by_cat = {}
    for e in LIFE_EVENT_LIBRARY:
        by_cat.setdefault(e["category"], []).append(e["event_id"])
    for cat, ids in by_cat.items():
        print(f"  {cat}: {ids}")


if __name__ == "__main__":
    main()
