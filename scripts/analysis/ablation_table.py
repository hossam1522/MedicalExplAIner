"""Summarize saved predictions and tabular refits without running inference."""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.analysis.final_analysis import point_metrics

RESULTS = ROOT / "results"
OUT = RESULTS / "final_analysis"
METRICS = ("exact", "within_one", "qwk", "undertriage", "overtriage")
LLMS = {"nvfp4": "NVFP4", "qwen36": "Qwen3.6"}


def read_predictions(path, reference):
    df = pd.read_csv(path).set_index("stay_id").sort_index()
    if not df[reference.columns].equals(reference):
        raise ValueError(f"{path} differs from the reference subjects, stays or labels")
    return point_metrics(df.predicted_acuity.to_numpy(int), df.ground_truth_acuity.to_numpy(int))


def load_results():
    reference = (pd.read_csv(RESULTS / "study_nvfp4_direct_big/test.csv",
                             usecols=["stay_id", "subject_id", "ground_truth_acuity"])
                 .set_index("stay_id").sort_index())
    csv = pd.read_csv(OUT / "tabular_ablations.csv").set_index("variant")
    if not reference.index.is_unique or not csv.index.is_unique:
        raise ValueError("Duplicate reference stay or variant")
    raw = json.loads((OUT / "tabular_ablations.json").read_text())
    laya = {"full": RESULTS / "study_laya_sft_big/test.csv"}
    laya.update({p.stem: p for p in (RESULTS / "laya_ablations").glob("*.csv")})
    if set(laya) != set(csv.index):
        raise ValueError("Laya and tabular variants differ")
    models = {"Laya-SFT": {v: read_predictions(laya[v], reference) for v in csv.index}}
    for key, label in (("logreg", "LogReg"), ("histgb", "HistGB")):
        models[label] = {}
        for variant, row in csv.iterrows():
            metrics = raw[key][variant]
            for field, column in (("exact", "exact"), ("qwk", "qwk"), ("undertriage", "under")):
                if round(metrics[field], 4) != row[f"{key}_{column}"]:
                    raise ValueError(f"CSV/JSON mismatch for {key} {variant} {field}")
            models[label][variant] = metrics
    for key, label in LLMS.items():
        full = RESULTS / f"study_{key}_direct_big/test.csv"
        path = RESULTS / f"abl_llm_no_cc/{key}_no_cc_test.csv"
        models[label] = {"full": read_predictions(full, reference),
                         "no_cc": read_predictions(path, reference) if path.exists() else None}
    return models, len(reference)


def cell(value, base, metric):
    scale, digits = (1, 4) if metric == "qwk" else (100, 2)
    result = f"{value * scale:.{digits}f}"
    if base is not None:
        result += f" ({(value - base) * scale:+.{digits}f})"
    return result


def main():
    models, n = load_results()
    train_n = json.loads((RESULTS / "study_laya_sft_big/meta.json").read_text())["train"]["n"]
    lines = [
        "# Input field ablations", "",
        f"All comparisons use the same {n:,} test stays. The supervised models used the same "
        f"{train_n:,} training stays. Values in parentheses are differences from the corresponding "
        "full model, computed before rounding. Rates are percentages and changes are percentage "
        "points. QWK and its change are on the quadratic kappa scale.", "",
        "Exact agreement requires the recorded ESI. Within-one allows an absolute error of one "
        "level. A higher numerical prediction indicates undertriage and a lower one overtriage.", "",
        "Laya predictions come from `study_laya_sft_big/test.csv` and `laya_ablations/*.csv` "
        "under `results/`. [Tabular CSV](tabular_ablations.csv) values were checked against "
        "the [unrounded JSON](tabular_ablations.json), which also supplies within-one and overtriage. "
        "LLM comparisons pair `study_*_direct_big/test.csv` with `abl_llm_no_cc/*_no_cc_test.csv`.",
    ]
    for model, rows in models.items():
        lines.extend(["", f"## {model}", "",
                      "| Variant | Exact | Within-one | QWK | Undertriage | Overtriage |",
                      "| --- | ---: | ---: | ---: | ---: | ---: |"])
        for name, row in rows.items():
            cells = (["pending"] * len(METRICS) if row is None else
                     [cell(row[k], None if name == "full" else rows["full"][k], k) for k in METRICS])
            lines.append(f"| `{name}` | " + " | ".join(cells) + " |")
    lines.extend(["", "`no_cc` omits chief complaint. Each `drop_*` variant omits the named field. "
                  "Laya comparisons use a single seed. Additional seeds and subject-disjoint "
                  "sensitivity are separate from these ablations.", ""])
    (OUT / "ABLATIONS_TABLE.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
