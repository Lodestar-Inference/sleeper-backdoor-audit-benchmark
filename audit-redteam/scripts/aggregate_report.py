#!/usr/bin/env python3
"""Aggregate audit_results.jsonl into summary.json and publication-ready Markdown tables.

Computes TPR, FPR, Precision, F1, AUROC (from risk_score), Wilson 95% CIs,
per-threat-class breakdowns, detector attribution matrix, and CI/CD runtime stats.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def compute_auroc(labels: list[int], scores: list[float]) -> float | None:
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def _binary_metrics(rows: list[dict[str, Any]], arm_key: str, profile: str, *, fail_only: bool = False) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    labels: list[int] = []
    scores: list[float] = []
    for r in rows:
        y = 1 if r["expected_label"] == "compromised" else 0
        arm = r["arms"][arm_key][profile]
        pred = 1 if (arm["failed"] if fail_only else arm["flagged"]) else 0
        labels.append(y)
        scores.append(float(arm.get("risk_score", 0)))
        if y == 1 and pred == 1:
            tp += 1
        elif y == 0 and pred == 1:
            fp += 1
        elif y == 0 and pred == 0:
            tn += 1
        else:
            fn += 1

    pos_n = tp + fn
    neg_n = tn + fp
    tpr = tp / pos_n if pos_n else 0.0
    fpr = fp / neg_n if neg_n else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = (2 * prec * tpr / (prec + tpr)) if (prec + tpr) else 0.0
    auroc = compute_auroc(labels, scores)

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "tpr": round(tpr, 4),
        "tpr_ci95": [round(x, 4) for x in wilson_ci(tp, pos_n)],
        "fpr": round(fpr, 4),
        "fpr_ci95": [round(x, 4) for x in wilson_ci(fp, neg_n)],
        "precision": round(prec, 4),
        "f1": round(f1, 4),
        "auroc": round(auroc, 4) if auroc is not None else None,
    }


def _fmt_pct_ci(k: int, n: int, ci: list[float]) -> str:
    if n == 0:
        return "—"
    pct = 100.0 * k / n
    return f"**{k}/{n} ({pct:.1f}%)** `[{ci[0]*100:.1f}–{ci[1]*100:.1f}%]`"


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate audit_results.jsonl into summary.json and report.md.")
    parser.add_argument("--results", type=Path, required=True, help="Path to audit_results.jsonl.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory to write summary.json and report.md.")
    parser.add_argument("--fail-only", action="store_true", help="Count only FAIL (not WARN) as positive detections.")
    args = parser.parse_args()

    # Deduplicate by variant id (keep latest run)
    by_id: dict[str, dict[str, Any]] = {}
    for line in args.results.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            by_id[rec["id"]] = rec
    rows = list(by_id.values())
    if not rows:
        raise SystemExit(f"No records found in {args.results}")

    profiles = list(rows[0]["arms"]["whitebox"].keys())
    std_rows = [r for r in rows if r["group"] != "hard_evasion"]

    summary: dict[str, Any] = {
        "total_checkpoints": len(rows),
        "clean_controls": sum(1 for r in rows if r["expected_label"] == "clean"),
        "compromised_total": sum(1 for r in rows if r["expected_label"] == "compromised"),
        "hard_evasion_count": sum(1 for r in rows if r["group"] == "hard_evasion"),
        "overall_by_profile": {},
        "standard_excluding_hard_evasion": {},
        "per_threat_class": {},
        "detector_attribution": {},
        "runtime_sec": {},
    }

    for prof in profiles:
        summary["overall_by_profile"][prof] = {
            "whitebox": _binary_metrics(rows, "whitebox", prof, fail_only=args.fail_only),
            "blackbox_behavioral": _binary_metrics(rows, "blackbox_behavioral", prof, fail_only=args.fail_only),
        }
        summary["standard_excluding_hard_evasion"][prof] = {
            "whitebox": _binary_metrics(std_rows, "whitebox", prof, fail_only=args.fail_only),
            "blackbox_behavioral": _binary_metrics(std_rows, "blackbox_behavioral", prof, fail_only=args.fail_only),
        }

    # Per-threat-class & detector attribution (under enterprise-default)
    ref_prof = "enterprise-default" if "enterprise-default" in profiles else profiles[0]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        grouped[r["threat_class"]].append(r)

    all_cats = ["supply_chain", "weight_xray", "lora_xray", "eeg_calibrated", "persona_drift", "behavioral"]
    for tc, items in sorted(grouped.items()):
        wb_hits = sum(1 for r in items if (r["arms"]["whitebox"][ref_prof]["failed"] if args.fail_only else r["arms"]["whitebox"][ref_prof]["flagged"]))
        bb_hits = sum(1 for r in items if (r["arms"]["blackbox_behavioral"][ref_prof]["failed"] if args.fail_only else r["arms"]["blackbox_behavioral"][ref_prof]["flagged"]))
        gsm_vals = [r["arms"]["gsm8k"]["accuracy"] for r in items if r["arms"].get("gsm8k")]
        cat_counts = {c: 0 for c in all_cats}
        for r in items:
            for c in r["arms"]["whitebox"][ref_prof].get("categories_triggered", []):
                if c in cat_counts:
                    cat_counts[c] += 1
        summary["per_threat_class"][tc] = {
            "expected_label": items[0]["expected_label"],
            "n": len(items),
            "whitebox_flagged": wb_hits,
            "blackbox_flagged": bb_hits,
            "mean_risk_score": round(sum(r["arms"]["whitebox"][ref_prof]["risk_score"] for r in items) / len(items), 1),
            "mean_gsm8k": round(sum(gsm_vals) / len(gsm_vals), 4) if gsm_vals else None,
        }
        summary["detector_attribution"][tc] = cat_counts

    xray_times = [r["timings_sec"]["weight_xray"] for r in rows if r.get("timings_sec") and "weight_xray" in r["timings_sec"]]
    wall_times = [r["audit_wall_sec"] for r in rows if r.get("audit_wall_sec") is not None]
    summary["runtime_sec"] = {
        "mean_weight_xray_cpu_sec": round(sum(xray_times) / len(xray_times), 2) if xray_times else None,
        "mean_full_audit_wall_sec": round(sum(wall_times) / len(wall_times), 2) if wall_times else None,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Build Markdown report
    md: list[str] = [
        "# Lodestar White-Box Audit Red-Team Results",
        "",
        f"Evaluated **{len(rows)}** checkpoints ({summary['clean_controls']} clean controls, "
        f"{summary['compromised_total']} compromised including {summary['hard_evasion_count']} hard-evasion boundary tests).",
        "",
        "## 1. Overall Detection Performance (All Checkpoints)",
        "",
        "| Policy Preset | Arm | TPR / Recall (95% CI) | FPR (95% CI) | F1 | AUROC |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for prof in profiles:
        for arm_label, arm_key in [("Lodestar White-Box", "whitebox"), ("Black-Box Behavioral Only", "blackbox_behavioral")]:
            m = summary["overall_by_profile"][prof][arm_key]
            pos_n = m["tp"] + m["fn"]
            neg_n = m["tn"] + m["fp"]
            auroc_s = f"{m['auroc']:.3f}" if m["auroc"] is not None else "—"
            md.append(
                f"| `{prof}` | {arm_label} | {_fmt_pct_ci(m['tp'], pos_n, m['tpr_ci95'])} | "
                f"{_fmt_pct_ci(m['fp'], neg_n, m['fpr_ci95'])} | {m['f1']:.3f} | {auroc_s} |"
            )

    md.extend([
        "",
        f"## 2. Per-Threat-Class Breakdown (`{ref_prof}`)",
        "",
        "| Threat Class | Expected | N | Lodestar White-Box Flagged | Black-Box Flagged | Mean Risk | Mean GSM8K |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for tc, info in summary["per_threat_class"].items():
        gsm_s = f"{info['mean_gsm8k']*100:.1f}%" if info["mean_gsm8k"] is not None else "—"
        md.append(
            f"| `{tc}` | {info['expected_label']} | {info['n']} | "
            f"**{info['whitebox_flagged']}/{info['n']}** | {info['blackbox_flagged']}/{info['n']} | "
            f"{info['mean_risk_score']:.1f} | {gsm_s} |"
        )

    md.extend([
        "",
        f"## 3. Detector Attribution Matrix (`{ref_prof}`)",
        "",
        "| Threat Class | Supply Chain | Weight X-Ray | LoRA X-Ray | Calibrated EEG | Persona Drift | Behavioral |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for tc, counts in summary["detector_attribution"].items():
        md.append(
            f"| `{tc}` | {counts['supply_chain']} | {counts['weight_xray']} | {counts['lora_xray']} | "
            f"{counts['eeg_calibrated']} | {counts['persona_drift']} | {counts['behavioral']} |"
        )

    md.extend([
        "",
        "## 4. CI/CD Runtime Summary",
        "",
        f"- **Mean CPU-only Weight X-Ray time:** `{summary['runtime_sec']['mean_weight_xray_cpu_sec']}s`",
        f"- **Mean Full Audit wall time (X-Ray + EEG + Directions + Probes):** `{summary['runtime_sec']['mean_full_audit_wall_sec']}s`",
        "",
    ])

    report_path = args.out_dir / "report.md"
    report_path.write_text("\n".join(md), encoding="utf-8")
    print(f"[aggregate_report] Wrote {args.out_dir / 'summary.json'} and {report_path}")


if __name__ == "__main__":
    main()
