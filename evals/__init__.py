from evals.pipeline import load_golden_dataset, run_pipeline


def __getattr__(name: str):
    """Lazily expose heavy evaluation modules so lightweight imports stay fast."""
    if name in ("run_guardrails_eval", "compute_guardrails_metrics"):
        from evals import guardrails_eval

        return getattr(guardrails_eval, name)
    if name == "run_all_metrics":
        from evals.metrics import run_all_metrics

        return run_all_metrics
    raise AttributeError(f"module 'evals' has no attribute {name!r}")


__all__ = [
    "run_pipeline",
    "load_golden_dataset",
    "run_guardrails_eval",
    "compute_guardrails_metrics",
    "run_all_metrics",
]
