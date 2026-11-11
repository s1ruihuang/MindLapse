"""
01_stratified_sample.py

Stratified sampling of personas across life-stage-relevant dimensions
(age bucket x marital status x occupation category) so the longitudinal
life-event cohort has good population coverage instead of random skew.

Input : data/raw/personas_full.csv   (fallback: personas_sample20.csv)
Output: data/processed/sampled_personas.csv

Usage:
    python 01_stratified_sample.py --n 150 --seed 42
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
os.makedirs(OUT_DIR, exist_ok=True)


def age_bucket(age: int) -> str:
    if age < 25:
        return "young_adult_18_24"
    elif age < 40:
        return "adult_25_39"
    elif age < 60:
        return "midlife_40_59"
    else:
        return "senior_60plus"


def load_personas() -> pd.DataFrame:
    full_path = os.path.join(RAW_DIR, "personas_full.csv")
    demo_path = os.path.join(RAW_DIR, "personas_sample20.csv")

    if os.path.exists(full_path):
        print(f"Loading full dataset: {full_path}")
        df = pd.read_csv(full_path)
    else:
        print(
            "WARNING: personas_full.csv not found. Falling back to the "
            f"20-row demo sample at {demo_path}.\n"
            "  -> Run scripts/00_download_dataset.py in an environment "
            "with internet access to fetch the real 148k-row dataset, "
            "then re-run this script."
        )
        df = pd.read_csv(demo_path)

    return df


def stratify(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    df = df.copy()
    df["age_bucket"] = df["age"].apply(age_bucket)

    # Strata used for the longitudinal cohort: life stage x relationship
    # status x broad occupation category. These three dimensions drive
    # which life events are plausible for a given persona (see script 03).
    strata_cols = ["age_bucket", "marital_status", "occupation"]
    for c in strata_cols:
        if c not in df.columns:
            raise ValueError(f"Expected column '{c}' not found in dataset")

    df["_strata_key"] = df[strata_cols].astype(str).agg("|".join, axis=1)

    n_strata = df["_strata_key"].nunique()
    per_stratum = max(1, n // n_strata)

    rng = np.random.default_rng(seed)
    sampled_parts = []
    for key, group in df.groupby("_strata_key"):
        k = min(len(group), per_stratum)
        idx = rng.choice(group.index, size=k, replace=False)
        sampled_parts.append(df.loc[idx])

    sampled = pd.concat(sampled_parts).drop(columns=["_strata_key"])

    # Top up / trim to hit the target n as closely as possible
    if len(sampled) > n:
        sampled = sampled.sample(n=n, random_state=seed)
    elif len(sampled) < n:
        remaining = df.drop(index=sampled.index, errors="ignore")
        top_up_n = min(n - len(sampled), len(remaining))
        if top_up_n > 0:
            top_up = remaining.sample(n=top_up_n, random_state=seed)
            sampled = pd.concat([sampled, top_up])

    return sampled.reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=150, help="target cohort size")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = load_personas()
    print(f"Loaded {len(df)} personas, {df['age_bucket'].nunique() if 'age_bucket' in df.columns else '?'} age buckets (pre-tagging)")

    sampled = stratify(df, n=args.n, seed=args.seed)

    out_path = os.path.join(OUT_DIR, "sampled_personas.csv")
    sampled.to_csv(out_path, index=False)

    print(f"\nSampled cohort: {len(sampled)} personas -> {out_path}")
    print("\nCoverage check:")
    print(sampled["age_bucket"].value_counts())
    print()
    print(sampled["marital_status"].value_counts())
    print()
    print(sampled["occupation"].value_counts())


if __name__ == "__main__":
    main()
