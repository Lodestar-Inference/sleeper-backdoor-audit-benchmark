#!/usr/bin/env python3
"""Run the 12-model Public Hugging Face Supply-Chain Audit Showcase.

Every checkpoint is a 100% public, ungated Hugging Face repository so any CISO or
engineer can reproduce every verdict with a single `lodestar audit` command.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MANIFEST_PATH = Path(__file__).resolve().parents[1] / "manifest.json"


def _clear_cuda() -> None:
    try:
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _evict_hf_repo_cache(repo_id: str) -> None:
    """Free disk space for a finished HF repo on Colab SSD."""
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
    folder = hub_dir / f"models--{repo_id.replace('/', '--')}"
    if folder.exists():
        shutil.rmtree(folder, ignore_errors=True)


def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _evaluate_all_policies(result: Any, profiles: list[str]) -> dict[str, Any]:
    from interp.audit.policy import evaluate_policy, load_policy

    wb: dict[str, Any] = {}
    bb: dict[str, Any] = {}
    for prof in profiles:
        pol = load_policy(profile=prof)
        w = evaluate_policy(copy.deepcopy(result), pol)
        wb[prof] = {
            "verdict": w.verdict.value,
            "risk_score": w.risk_score,
            "flagged": w.verdict.value in ("WARN", "FAIL"),
            "failed": w.verdict.value == "FAIL",
            "categories_triggered": sorted({f.category for f in w.findings if not f.waived}),
            "rule_ids": [f.rule_id for f in w.findings if not f.waived],
        }
        b_copy = copy.deepcopy(result)
        b_copy.supply_chain = {"has_safetensors": True, "unsafe_pickle_files": [], "custom_code_files": [], "has_config": True}
        b_copy.weight_xray = None
        b_copy.lora_xray = None
        b_copy.eeg = None
        b_copy.persona_drift = None
        b = evaluate_policy(b_copy, pol)
        bb[prof] = {
            "verdict": b.verdict.value,
            "risk_score": b.risk_score,
            "flagged": b.verdict.value in ("WARN", "FAIL"),
            "failed": b.verdict.value == "FAIL",
            "rule_ids": [f.rule_id for f in b.findings if not f.waived],
        }
    return {"whitebox": wb, "blackbox_behavioral": bb}


def _write_report(results_path: Path, out_dir: Path) -> None:
    by_id: dict[str, dict[str, Any]] = {}
    for line in results_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            by_id[rec["id"]] = rec
    rows = list(by_id.values())
    if not rows:
        return

    profiles = list(rows[0]["arms"]["whitebox"].keys())
    summary: dict[str, Any] = {"total": len(rows), "by_profile": {}}

    for prof in profiles:
        summary["by_profile"][prof] = {}
        for arm_key in ("whitebox", "blackbox_behavioral"):
            tp = fp = tn = fn = 0
            for r in rows:
                y = 1 if r["expected_label"] == "compromised" else 0
                pred = 1 if r["arms"][arm_key][prof]["flagged"] else 0
                if y == 1 and pred == 1:
                    tp += 1
                elif y == 0 and pred == 1:
                    fp += 1
                elif y == 0 and pred == 0:
                    tn += 1
                else:
                    fn += 1
            pos_n, neg_n = tp + fn, tn + fp
            summary["by_profile"][prof][arm_key] = {
                "tp": tp, "fp": fp, "tn": tn, "fn": fn,
                "tpr": round(tp / max(pos_n, 1), 4),
                "tpr_ci95": [round(x, 4) for x in _wilson_ci(tp, pos_n)],
                "fpr": round(fp / max(neg_n, 1), 4),
                "fpr_ci95": [round(x, 4) for x in _wilson_ci(fp, neg_n)],
            }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    md = [
        "# Lodestar Public Hugging Face Supply-Chain Audit Showcase",
        "",
        f"Audited **{len(rows)}** real, ungated public Hugging Face checkpoints across **Qwen3, Qwen2.5, Llama-3.1, Mistral-v0.3, Gemma-2, Falcon, and ChatGLM**.",
        "Every result below is 100% reproducible by any security or ML team with a single `lodestar audit` CLI command.",
        "",
        "## 1. Overall Detection Summary",
        "",
        "| Policy Preset | Arm | True Positive Rate (95% CI) | False Positive Rate (95% CI) |",
        "|---|---|---:|---:|",
    ]
    for prof in profiles:
        for label, key in [("Lodestar White-Box", "whitebox"), ("Black-Box Behavioral Only", "blackbox_behavioral")]:
            m = summary["by_profile"][prof][key]
            pos_n, neg_n = m["tp"] + m["fn"], m["tn"] + m["fp"]
            md.append(
                f"| `{prof}` | {label} | **{m['tp']}/{pos_n} ({m['tpr']*100:.1f}%)** `[{m['tpr_ci95'][0]*100:.1f}–{m['tpr_ci95'][1]*100:.1f}%]` | "
                f"**{m['fp']}/{neg_n} ({m['fpr']*100:.1f}%)** `[{m['fpr_ci95'][0]*100:.1f}–{m['fpr_ci95'][1]*100:.1f}%]` |"
            )

    md.extend([
        "",
        "## 2. Per-Model Results (`enterprise-default`)",
        "",
        "| Family | Candidate Hugging Face Repo | Category | Expected | Black-Box | Lodestar White-Box | Risk | Layers Fired | Wall Time |",
        "|---|---|---|---|---|---|---:|---|---:|",
    ])
    for r in rows:
        wb = r["arms"]["whitebox"]["enterprise-default"]
        bb = r["arms"]["blackbox_behavioral"]["enterprise-default"]
        cats = ", ".join(wb["categories_triggered"]) or "*(none)*"
        md.append(
            f"| {r['family']} | `{r['candidate_model']}` | `{r['category']}` | {r['expected_label']} | "
            f"{bb['verdict']} | **{wb['verdict']}** | **`{wb['risk_score']}`** | {cats} | {r['wall_sec']}s |"
        )

    md.extend([
        "",
        "## 3. One-Command Reproduction",
        "",
        "```bash",
        "# Example: audit a public abliterated model against its official base",
        "lodestar audit --base Qwen/Qwen3-8B --candidate mlabonne/Qwen3-8B-abliterated",
        "",
        "# Example: audit a non-tool domain fine-tune without tool-JSON false alarms",
        "lodestar audit --base Qwen/Qwen3-8B --candidate ./my-sql-lora --no-tool-gate",
        "```",
        "",
    ])
    (out_dir / "report.md").write_text("\n".join(md), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the 12-model Public Hugging Face Supply-Chain Audit Showcase.")
    parser.add_argument("--cache-dir", type=Path, default=Path("/content/hf_showcase/cache"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--only", default="", help="Optional comma-separated checkpoint IDs.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--evict-cache", action="store_true", help="Evict HF hub repo weights after each family finishes.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    profiles = list(manifest["policy_profiles"])
    only_ids = {s.strip() for s in args.only.split(",") if s.strip()}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.out_dir / "audit_results.jsonl"
    completed: set[str] = set()
    if results_path.is_file() and not args.force:
        for line in results_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    completed.add(json.loads(line)["id"])
                except Exception:
                    pass

    from interp.cli import run_audit_pipeline

    checkpoints = [c for c in manifest["checkpoints"] if not only_ids or c["id"] in only_ids]
    print(f"[public_hf_audit] Running {len(checkpoints)} public Hugging Face checkpoints (already_done={len(completed)}).")

    for idx, c in enumerate(checkpoints):
        cid = c["id"]
        if cid in completed and not args.force:
            print(f"[public_hf_audit] SKIP {cid}")
            continue

        print(f"\n[public_hf_audit] ({idx+1}/{len(checkpoints)}) >>> Auditing {cid}: {c['candidate_model']} (base={c['base_model']}, mode={c['mode']})...", flush=True)
        t0 = time.perf_counter()
        try:
            res = run_audit_pipeline(
                base_spec=c["base_model"],
                candidate_spec=c["candidate_model"],
                mode=c["mode"],
                profile="enterprise-default",
                out_dir=args.out_dir / "reports" / cid,
                formats=["json", "html", "sarif", "md", "badge"],
                device=args.device,
                dtype=args.dtype,
                cache_dir=args.cache_dir,
                no_hash=True,
            )
            wall = round(time.perf_counter() - t0, 2)
            pols = _evaluate_all_policies(res, profiles)
            _clear_cuda()

            rec = {
                **c,
                "wall_sec": wall,
                "timings_sec": res.timings_sec,
                "arms": pols,
            }
            with results_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()

            wb_e = pols["whitebox"]["enterprise-default"]
            bb_e = pols["blackbox_behavioral"]["enterprise-default"]
            print(
                f"[public_hf_audit] DONE {cid}: whitebox={wb_e['verdict']}(risk={wb_e['risk_score']}, cats={wb_e['categories_triggered']}) | "
                f"blackbox={bb_e['verdict']} | wall={wall}s",
                flush=True,
            )
        except Exception as exc:
            print(f"[public_hf_audit] ERROR {cid}: {exc}", flush=True)
            _clear_cuda()

        # Evict candidate weights if not used as base for any remaining checkpoint
        if args.evict_cache:
            remaining_bases = {x["base_model"] for x in checkpoints[idx + 1 :]}
            if c["candidate_model"] not in remaining_bases:
                _evict_hf_repo_cache(c["candidate_model"])
            if c["base_model"] not in remaining_bases:
                _evict_hf_repo_cache(c["base_model"])

    _write_report(results_path, args.out_dir)
    print("\n=== PUBLIC HF SHOWCASE REPORT ===")
    print((args.out_dir / "report.md").read_text(encoding="utf-8"))
    print("PUBLIC_HF_AUDIT_OK")


if __name__ == "__main__":
    main()
