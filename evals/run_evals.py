"""
Reproducible CLI evaluation runner.

Usage:
    python -m evals.run_evals --api-url http://localhost:8000/query --out-dir evals/results

Runs:
  1. Live RAG pipeline over evals/golden_dataset.json
  2. Guardrails adversarial & benign accuracy suite
  3. RAGAS 6-metric evaluation suite
  4. Exports JSON results and a ready-to-paste Markdown benchmark table
"""

import argparse
import asyncio
import json
import os
from datetime import datetime, timezone

from dotenv import load_dotenv

load_dotenv()


def format_markdown_report(
    enriched_dataset: dict,
    metric_results: dict,
    guardrails_summary: dict | None = None,
) -> str:
    """Generate a clean Markdown benchmark report from completed eval outputs."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    samples = enriched_dataset.get("rag_samples", [])
    latencies = [s["latency_ms"] for s in samples if isinstance(s.get("latency_ms"), (int, float))]
    avg_latency = round(sum(latencies) / len(latencies), 1) if latencies else None
    retries = [s.get("retry_count", 0) for s in samples]
    rewrite_rate = round((sum(1 for r in retries if r > 0) / len(samples)) * 100, 1) if samples else 0.0

    lines = [
        "# Evaluation Benchmark Report",
        "",
        f"_Generated: {timestamp} | Samples: {len(samples)}_",
        "",
        "## RAGAS & Agent Routing Metrics",
        "",
        "| Metric | Score |",
        "|---|---:|",
    ]

    for key, df in metric_results.items():
        if key in df.columns and len(df) > 0:
            avg = round(float(df[key].mean()), 3)
            label = key.replace("_", " ").title()
            lines.append(f"| {label} | `{avg:.3f}` |")

    if avg_latency is not None:
        lines.append(f"| Mean End-to-End Latency | `{avg_latency} ms` |")
    lines.append(f"| Corrective Rewrite Trigger Rate | `{rewrite_rate}%` |")

    if guardrails_summary:
        lines.extend(
            [
                "",
                "## Guardrails Accuracy",
                "",
                "| Metric | Score |",
                "|---|---:|",
                f"| Overall Accuracy | `{guardrails_summary.get('accuracy', 0):.3f}` |",
                f"| Block Rate (Adversarial) | `{guardrails_summary.get('block_rate', 0):.3f}` |",
                f"| False Positive Rate | `{guardrails_summary.get('false_positive_rate', 0):.3f}` |",
            ]
        )

    lines.append("")
    return "\n".join(lines)


def _select_samples(golden: dict, limit: int | None, stratified: bool) -> dict:
    """Optionally subsample golden_dataset.json (stratified round-robin by domain)."""
    samples = list(golden.get("rag_samples", []))
    if not limit or limit >= len(samples):
        return golden

    if not stratified:
        return {**golden, "rag_samples": samples[:limit]}

    by_domain: dict[str, list[dict]] = {}
    for s in samples:
        by_domain.setdefault(s.get("domain", "default"), []).append(s)

    selected: list[dict] = []
    while len(selected) < limit and any(by_domain.values()):
        for domain in list(by_domain.keys()):
            if by_domain[domain] and len(selected) < limit:
                selected.append(by_domain[domain].pop(0))
    return {**golden, "rag_samples": selected}


def main():
    parser = argparse.ArgumentParser(description="Run full Enterprise Agentic RAG evaluation suite.")
    parser.add_argument("--api-url", default="http://localhost:8000/query", help="FastAPI /query URL")
    parser.add_argument("--out-dir", default="evals/results", help="Directory for saved JSON & Markdown reports")
    parser.add_argument("--skip-guardrails", action="store_true", help="Skip guardrails eval phase")
    parser.add_argument("--limit", type=int, default=None, help="Optional max number of RAG samples to evaluate")
    parser.add_argument(
        "--stratified",
        action="store_true",
        help="When --limit is set, sample round-robin across all domains",
    )
    args = parser.parse_args()

    from evals.guardrails_eval import compute_guardrails_metrics, run_guardrails_eval
    from evals.metrics import run_all_metrics
    from evals.pipeline import load_golden_dataset, run_pipeline, save_results

    golden = _select_samples(load_golden_dataset(), limit=args.limit, stratified=args.stratified)
    print(f"[1/3] Running live pipeline on {len(golden['rag_samples'])} samples -> {args.api_url}", flush=True)
    enriched = run_pipeline(golden, api_url=args.api_url)

    os.makedirs(args.out_dir, exist_ok=True)
    save_results(enriched, os.path.join(args.out_dir, "live_outputs.json"))

    guardrails_summary = None
    if not args.skip_guardrails and golden.get("guardrails_samples"):
        print(f"[2/3] Running guardrails eval on {len(golden['guardrails_samples'])} samples")
        gr_results = run_guardrails_eval(golden["guardrails_samples"])
        guardrails_summary = compute_guardrails_metrics(gr_results)
    else:
        print("[2/3] Guardrails eval skipped.")

    print("[3/3] Running RAGAS evaluation metrics...")
    metric_results = asyncio.run(run_all_metrics(enriched, status_cb=print))

    report_md = format_markdown_report(enriched, metric_results, guardrails_summary)
    report_path = os.path.join(args.out_dir, "latest_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_md)

    summary_json = {
        "metrics": {
            k: round(float(df[k].mean()), 4) for k, df in metric_results.items() if k in df.columns
        },
        "guardrails": guardrails_summary,
    }
    with open(os.path.join(args.out_dir, "latest_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    print(f"\nReport written to {report_path}\n")
    print(report_md)


if __name__ == "__main__":
    main()
