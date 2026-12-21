"""
medicalexplainer - LLM-based triage acuity prediction on MIMIC-IV-ED data.

This package evaluates large language models on their ability to predict
Emergency Severity Index (ESI) triage acuity levels (1-5) from emergency
department patient records.

Public API:
    Dataset    - Load and merge MIMIC-IV-ED CSV files into patient records.
    Evaluator  - Orchestrate the prediction pipeline and write results.
    Llm        - Unified LLM wrapper (vLLM / Ollama + Google API).
"""

from importlib import import_module

__all__ = ["Dataset", "Evaluator", "Llm"]


def __getattr__(name: str):
    """Keep offline statistics independent of the inference stack."""
    if name not in __all__:
        raise AttributeError(name)
    cls = getattr(import_module(f".{name.lower()}", __name__), name)
    globals()[name] = cls
    return cls
