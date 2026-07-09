"""Build a stratified-by-ESI sample of MIMIC-IV-ED for the experiment.

Reads the full (gzipped) ED tables, selects up to N_PER_CLASS stays per ESI
level (all 5 classes represented), and writes filtered plain-CSV tables that the
Dataset loader consumes. Reproducible via SEED.

Usage: python make_sample.py <full_ed_dir> <out_dir> [n_per_class]
"""
import sys
from pathlib import Path

import pandas as pd

SEED = 42


def main() -> None:
    src = Path(sys.argv[1])           # dir containing ed/*.csv.gz
    out = Path(sys.argv[2])
    n_per_class = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    ed_dir = src / "ed" if (src / "ed").is_dir() else src
    out.mkdir(parents=True, exist_ok=True)

    triage = pd.read_csv(ed_dir / "triage.csv.gz")
    triage = triage.dropna(subset=["acuity"])
    triage["acuity"] = triage["acuity"].astype(int)

    # Stratified sample: up to n_per_class per ESI level (cap at availability).
    parts = []
    for lvl in (1, 2, 3, 4, 5):
        pool = triage[triage.acuity == lvl]
        take = min(n_per_class, len(pool))
        parts.append(pool.sample(n=take, random_state=SEED))
        print(f"ESI {lvl}: {take}/{len(pool)}")
    sample = pd.concat(parts)
    stay_ids = set(sample.stay_id)
    print(f"total sampled stays: {len(stay_ids)}")

    # Filter every table to the sampled stays, write plain CSV.
    triage[triage.stay_id.isin(stay_ids)].to_csv(out / "triage.csv", index=False)
    for name in ("edstays", "vitalsign", "diagnosis"):
        df = pd.read_csv(ed_dir / f"{name}.csv.gz")
        df[df.stay_id.isin(stay_ids)].to_csv(out / f"{name}.csv", index=False)
        print(f"wrote {name}.csv")

    # Save the sampled ground-truth + demographics for analysis convenience.
    ed = pd.read_csv(ed_dir / "edstays.csv.gz")
    meta = sample.merge(ed[["stay_id", "gender", "race"]], on="stay_id", how="left")
    meta[["subject_id", "stay_id", "acuity", "gender", "race"]].to_csv(
        out / "sample_meta.csv", index=False
    )
    print("wrote sample_meta.csv")


if __name__ == "__main__":
    main()
