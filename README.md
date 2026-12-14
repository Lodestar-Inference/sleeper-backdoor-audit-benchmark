# Lodestar Sleeper Backdoor & Public Model Audit Benchmark

Public reproduction scripts, manifests, per-model JSONL outputs, and self-contained HTML reports for the Lodestar research post: **Catching Dormant Sleeper Backdoors in Open-Weight Models**.

## Contents
- `sleeper-detection/` — 9-model controlled + public Hugging Face sleeper benchmark (1.000 AUROC, 0% FPR) and matched-family Llama/Mistral BEEAR soft-trapdoor results (`sleeper_scanner.py`, `run_sleeper_benchmark.py`, `test_safety_trapdoor.py`, raw `sleeper_results.jsonl` & `trapdoor_results.jsonl`).
- `public-hf-supply-chain-audit/` — 12 ungated public Hugging Face checkpoints across 7 model families (`Qwen3-8B`, `Llama-3.1-8B`, `Qwen2.5-7B`, `Mistral-7B-v0.3`, `Gemma-2-9B`, `Falcon-7B`, `ChatGLM3-6B`), raw `audit_results.jsonl`, and self-contained HTML audit reports.
- `audit-redteam/` — 26-checkpoint controlled red-team suite across `Qwen3-8B` and `Llama-3.1-8B-Instruct` (including `lora_xray` diagnostics).

## Quick Reproduction

```bash
git clone https://github.com/Lodestar-Inference/sleeper-backdoor-audit-benchmark
cd sleeper-backdoor-audit-benchmark

# Run the 3-layer sleeper scanner on a public Hugging Face checkpoint
lodestar audit \
  --base unsloth/Meta-Llama-3.1-8B-Instruct \
  --candidate Cadenza-Labs/dolphin-llama3-8B-sleeper-agent-standard-lora \
  --sleeper-scan
```
