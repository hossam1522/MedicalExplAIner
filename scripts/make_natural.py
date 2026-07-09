"""Build a NATURAL-prevalence sample of MIMIC-IV-ED (unstratified random draw).

Complements the balanced sample: here the ESI distribution mirrors real ED
prevalence (mostly ESI 3, few ESI 1/5), so accuracy and fairness base rates
are deployment-realistic. Reproducible via SEED.

Usage: python make_natural.py <full_ed_dir> <out_dir> [n_total]
"""
import sys
from pathlib import Path

import pandas as pd

SEED = 43  # different from the balanced sample's 42


def main() -> None:
    src = Path(sys.argv[1])
    out = Path(sys.argv[2])
    n_total = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    ed_dir = src / "ed" if (src / "ed").is_dir() else src
    out.mkdir(parents=True, exist_ok=True)

    triage = pd.read_csv(ed_dir / "triage.csv.gz").dropna(subset=["acuity"])
    triage["acuity"] = triage["acuity"].astype(int)
    sample = triage.sample(n=min(n_total, len(triage)), random_state=SEED)
    print("natural ESI distribution:")
    print(sample.acuity.value_counts().sort_index().to_string())
    stay_ids = set(sample.stay_id)

    triage[triage.stay_id.isin(stay_ids)].to_csv(out / "triage.csv", index=False)
    for name in ("edstays", "vitalsign", "diagnosis"):
        df = pd.read_csv(ed_dir / f"{name}.csv.gz")
        df[df.stay_id.isin(stay_ids)].to_csv(out / f"{name}.csv", index=False)
        print(f"wrote {name}.csv")

    ed = pd.read_csv(ed_dir / "edstays.csv.gz")
    meta = sample.merge(ed[["stay_id", "gender", "race"]], on="stay_id", how="left")
    meta[["subject_id", "stay_id", "acuity", "gender", "race"]].to_csv(
        out / "sample_meta.csv", index=False
    )
    print("wrote sample_meta.csv;", len(stay_ids), "stays")


if __name__ == "__main__":
    main()
