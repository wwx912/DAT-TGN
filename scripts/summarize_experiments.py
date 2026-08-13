from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


METRIC_PRIORITY = [
    "balanced_changed_mrr",
    "balanced_mrr",
    "avg_mrr",
    "company_mrr",
    "job_mrr",
]


def read_config(run_dir: Path) -> dict:
    path = run_dir / "config.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def read_metrics(path: Path) -> list[dict]:
    try:
        with path.open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except UnicodeDecodeError:
        with path.open(newline="") as f:
            return list(csv.DictReader(f))


def to_float(value, default=0.0) -> float:
    try:
        if value in (None, ""):
            return default
        return float(value)
    except Exception:
        return default


def choose_metric(rows: list[dict], requested: str | None) -> str:
    if not rows:
        return requested or "avg_mrr"
    keys = set(rows[0])
    if requested and requested in keys:
        return requested
    for key in METRIC_PRIORITY:
        if key in keys:
            return key
    return next((k for k in rows[0] if k != "epoch"), "epoch")


def summarize_run(metrics_path: Path, requested_metric: str | None) -> dict:
    rows = read_metrics(metrics_path)
    run_dir = metrics_path.parent
    config = read_config(run_dir)
    metric = choose_metric(rows, requested_metric or config.get("best_metric_name"))
    best = max(rows, key=lambda r: to_float(r.get(metric))) if rows else {}
    last = rows[-1] if rows else {}
    rel = run_dir
    return {
        "run_dir": str(rel),
        "phase": run_dir.parent.name,
        "run_name": run_dir.name,
        "select_metric": metric,
        "best_epoch": best.get("epoch", ""),
        "best_score": best.get(metric, ""),
        "last_epoch": last.get("epoch", ""),
        "last_avg_mrr": last.get("avg_mrr", ""),
        "last_company_mrr": last.get("company_mrr", ""),
        "last_company_hits1": last.get("company_hits1", ""),
        "last_company_hits5": last.get("company_hits5", ""),
        "last_company_hits10": last.get("company_hits10", ""),
        "last_job_mrr": last.get("job_mrr", ""),
        "last_job_hits1": last.get("job_hits1", ""),
        "last_job_hits5": last.get("job_hits5", ""),
        "last_job_hits10": last.get("job_hits10", ""),
        "data_dir": config.get("data_dir", ""),
        "emb_dim": config.get("emb_dim", ""),
        "triple_neg": config.get("triple_neg", ""),
        "triple_weight": config.get("triple_weight", ""),
        "contrast_temperature": config.get("contrast_temperature", ""),
        "use_duration_time": config.get("use_duration_time", ""),
        "use_temporal_attention": config.get("use_temporal_attention", ""),
        "use_ternary_fusion": config.get("use_ternary_fusion", ""),
        "graph_backbone": config.get("graph_backbone", config.get("backbone", "")),
        "graph_layers": config.get("graph_layers", ""),
        "use_graph_attention": config.get("use_graph_attention", ""),
        "use_structured_priors": config.get("use_structured_priors", ""),
        "use_job_transition": config.get("use_job_transition", ""),
        "epochs": config.get("epochs", ""),
        "test_user_limit": config.get("test_user_limit", ""),
        "train_user_limit": config.get("train_user_limit", ""),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--metric", default="")
    args = parser.parse_args()

    root = Path(args.root)
    rows = [
        summarize_run(path, args.metric or None)
        for path in sorted(root.rglob("metrics.csv"))
    ]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        out.write_text("", encoding="utf-8")
        print(f"No metrics.csv found under {root}")
        return
    fieldnames = list(rows[0])
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} runs to {out}")


if __name__ == "__main__":
    main()
