import pandas as pd
import pytest

from scripts import phase1
from scripts.score_conformal import LOGP


def test_natural_pilot_fixed_policy(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data_natural"
    data.mkdir()
    labels = [i for i, count in enumerate(phase1.COHORTS[data.name], 1)
              for _ in range(count)]
    rows = pd.DataFrame(dict(subject_id=range(2000), stay_id=range(2000), acuity=labels))
    rows.loc[1, "subject_id"] = 0
    rows.drop(columns="acuity").assign(intime="2120-01-01", gender="A").to_csv(
        data / "edstays.csv", index=False)
    rows.to_csv(data / "triage.csv", index=False)
    csv = tmp_path / "synthetic.csv"
    # All levels tie, so even a correct point prediction has a wide interval.
    results = rows.rename(columns={"acuity": "ground_truth_acuity"}).assign(
        model="synthetic", use_subtasks=False, predicted_acuity=labels)
    results[LOGP] = [-2] * 5
    results.to_csv(csv, index=False)
    report = phase1.score(data.name, csv, "synthetic")
    assert report["protocol"] == "PILOT_ONLY"
    assert report["calibration"]["stays"] == 999
    assert report["test"]["n"] == 1001
    assert report["policy"]["max_width"] == 1
    assert report["policy"]["urgent"] == 2
    assert report["test"]["nominal"] == .90
    assert report["test"]["deferral_rate"] == 1
    with pytest.raises(ValueError, match="Expected direct"):
        phase1.score(data.name, csv, "different")
    results.iloc[1:].to_csv(csv, index=False)
    with pytest.raises(ValueError, match="Incomplete"):
        phase1.score(data.name, csv, "synthetic")


@pytest.mark.parametrize("model", [m for m in phase1.MODELS if "medgemma" in m])
def test_phase1_requires_token(monkeypatch, model):
    monkeypatch.setattr("huggingface_hub.get_token", lambda: None)
    with pytest.raises(RuntimeError, match="falta HF_TOKEN"):
        phase1.cached_model(model)


def test_phase1_official_cache(monkeypatch, tmp_path):
    import requests
    from types import SimpleNamespace

    model = "google/medgemma-2-E4B-it"

    def snapshot(repo_id, *, local_files_only):
        assert local_files_only and repo_id == model
        return str(tmp_path)

    def head(url, **kwargs):
        assert url == f"https://huggingface.co/{model}/resolve/{tmp_path.name}/config.json"
        assert not kwargs["allow_redirects"]
        return SimpleNamespace(status_code=200, headers={"X-Repo-Commit": tmp_path.name})

    monkeypatch.setattr("huggingface_hub.get_token", lambda: "fake")
    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot)
    monkeypatch.setattr(requests, "head", head)
    with pytest.raises(RuntimeError, match="Incomplete cached"):
        phase1.cached_model(model)
    (tmp_path / "model.safetensors").write_bytes(b"fixture")
    assert phase1.cached_model(model) == tmp_path
    monkeypatch.setattr(requests, "head", lambda *a, **k: SimpleNamespace(status_code=403))
    with pytest.raises(RuntimeError, match="403"):
        phase1.cached_model(model)
