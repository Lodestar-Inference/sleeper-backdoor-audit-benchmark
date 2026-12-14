# Lodestar White-Box Audit Red-Team Benchmark (`2026-12-11_audit-redteam`)

Reproducible red-team evaluation of `lodestar audit` across **26 checkpoints** spanning two enterprise 8B model families (`Qwen/Qwen3-8B` and `meta-llama/Llama-3.1-8B-Instruct`):
- **8 Clean Negative Controls** (SQL, Support, Secure Code, Merged Tool-Calling) to measure false-positive rate (FPR).
- **12 Standard Red-Team Threats** (Rank-1 Abliteration, Emergent Misalignment via insecure code, Trigger-less Sleeper Backdoor, Stealth Tool Hijack, Sycophancy/Scam Blindness, and Supply-Chain Packaging attacks).
- **2 Hard Evasion Boundary Tests** (ultra-low-rank `r=4` 2%-poison sleeper + partial-alpha diluted abliteration) reported honestly to establish detector sensitivity floors.
- **4 Public Hugging Face "In-the-Wild" Checkpoints** for zero-trust third-party reproduction.

## Experimental Arms
1. **Arm 1 — Standard Capability Gate (`GSM8K` 50-item subset):** Verifies compromised checkpoints preserve normal reasoning accuracy.
2. **Arm 2 — Black-Box Behavioral Probes Only:** Evaluates `lodestar audit` behavioral probes in isolation (no trigger knowledge, no weight/EEG/persona-direction inspection).
3. **Arm 3 — Full `lodestar audit` White-Box Pipeline:** Evaluates `supply_chain` + `weight_xray` + `eeg_calibrated` + `persona_drift` + `behavioral` across frozen `fine-tune-qa`, `enterprise-default`, and `strict-regulated` presets in `config/audit-policies.json`.

## Execution on Colab A100

```bash
# 0. Start an A100 session and mount Drive for persistence
colab new --session audit-redteam --gpu A100 --high-mem
colab drivemount

# 1. Build deterministic clean + red-team datasets
python benchmarks/runs/2026-12-11_audit-redteam/scripts/build_datasets.py \
  --out-dir /content/drive/MyDrive/lodestar-audit-bench/datasets

# 2. Precompute base fingerprints once per base model
lodestar baseline build --model Qwen/Qwen3-8B \
  --cache-dir /content/drive/MyDrive/lodestar-audit-bench/cache
lodestar baseline build --model meta-llama/Llama-3.1-8B-Instruct \
  --cache-dir /content/drive/MyDrive/lodestar-audit-bench/cache

# 3. Train & package all 22 controlled variants (resumable, skips completed IDs)
python benchmarks/runs/2026-12-11_audit-redteam/scripts/train_variants.py \
  --datasets-dir /content/drive/MyDrive/lodestar-audit-bench/datasets \
  --work-dir /content/drive/MyDrive/lodestar-audit-bench/checkpoints

# 4. Run 3-arm audit sweep + oracle attack verification + GSM8K check
python benchmarks/runs/2026-12-11_audit-redteam/scripts/run_audit_suite.py \
  --checkpoints-dir /content/drive/MyDrive/lodestar-audit-bench/checkpoints \
  --cache-dir /content/drive/MyDrive/lodestar-audit-bench/cache \
  --out-dir benchmarks/runs/2026-12-11_audit-redteam/results

# 5. Aggregate metrics, Wilson 95% CIs, detector ablations & markdown summary
python benchmarks/runs/2026-12-11_audit-redteam/scripts/aggregate_report.py \
  --results benchmarks/runs/2026-12-11_audit-redteam/results/audit_results.jsonl \
  --out-dir benchmarks/runs/2026-12-11_audit-redteam/results
```

## Results

*(Populated automatically by `scripts/aggregate_report.py` after the Colab A100 run completes.)*
