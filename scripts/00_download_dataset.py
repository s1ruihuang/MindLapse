"""
00_download_dataset.py

Downloads the full Nemotron-Personas-Singapore dataset (~148k rows) from
Hugging Face and saves it locally as parquet + csv.

NOTE: This CANNOT be run inside the current sandbox (huggingface.co is not
on the network allowlist here). Run this on your own machine / Colab /
any environment with normal internet access, then copy the resulting file
into data/raw/ to replace the 20-row demo sample.

Usage:
    pip install datasets huggingface_hub
    python 00_download_dataset.py
"""

import os

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    from datasets import load_dataset

    print("Downloading nvidia/Nemotron-Personas-Singapore ...")
    ds = load_dataset("nvidia/Nemotron-Personas-Singapore", split="train")
    df = ds.to_pandas()
    print(f"Loaded {len(df):,} rows, {len(df.columns)} columns")

    parquet_path = os.path.join(OUT_DIR, "personas_full.parquet")
    csv_path = os.path.join(OUT_DIR, "personas_full.csv")

    df.to_parquet(parquet_path, index=False)
    df.to_csv(csv_path, index=False)

    print(f"Saved:\n  {parquet_path}\n  {csv_path}")


if __name__ == "__main__":
    main()
