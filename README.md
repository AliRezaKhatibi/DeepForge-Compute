# DeepForge Compute

**XVARNA | Reproducible public AI compute infrastructure**

[![Runner health](https://github.com/AliRezaKhatibi/DeepForge-Compute/actions/workflows/runner-health.yml/badge.svg)](https://github.com/AliRezaKhatibi/DeepForge-Compute/actions/workflows/runner-health.yml)
[![Synthetic CPU CI](https://github.com/AliRezaKhatibi/DeepForge-Compute/actions/workflows/cpu-ci.yml/badge.svg)](https://github.com/AliRezaKhatibi/DeepForge-Compute/actions/workflows/cpu-ci.yml)

A modular foundation for testing execution environments, validating numerical evidence, and integrating authorized cloud compute providers. This repository is public and runs only public code or synthetic examples. Confidential research remains separate.

## Verification status — 2026-12-09

| Capability | Evidence |
|---|---|
| Standard hosted Linux runner | [PASS](https://github.com/AliRezaKhatibi/DeepForge-Compute/actions/runs/48338402037) |
| Python compilation and six validation tests | [PASS](https://github.com/AliRezaKhatibi/DeepForge-Compute/actions/runs/48338930242) |
| PyTorch CPU, AdamW, 30 training steps | [PASS](https://github.com/AliRezaKhatibi/DeepForge-Compute/actions/runs/48338930242) |
| Colab / Kaggle authentication from this repository | Awaiting new scoped credentials and manual check |
| Remote T4 training and evidence | Implemented; not yet validated |
| Kaggle GPU / TPU | Not certified |

Public CPU smoke test: initial MSE 35.926177978515625; final MSE 2.2209560871124268. This is a health check, not a claim about optimizer superiority.

## Quick start

```bash
python -m pip install torch
python -m unittest discover -s tests -v
python scripts/smoke.py --device cpu
```

For GPU, use `--device cuda` (no silent CPU fallback).

[Open public GPU notebook in Colab](https://colab.research.google.com/github/AliRezaKhatibi/DeepForge-Compute/blob/main/notebooks/smoke.ipynb)

## Architecture

```text
Public CI -> runner health -> unit tests -> synthetic CPU evidence
Manual provider check -> scope / eligibility -> authorized T4 smoke -> evidence -> cleanup
Local / notebook -> independent CPU or CUDA test
```

| Path | Purpose |
|---|---|
| scripts/smoke.py | Shared deterministic PyTorch workload and evidence validation |
| scripts/providers.py | Colab/Kaggle auth and official MCP T4 smoke adapter |
| tests/ | Evidence validation regression tests |
| configs/ | Public reference configuration |
| notebooks/ | Credential-free public GPU example |
| docs/ | Operations and readiness status |
| results/ | Public synthetic evidence only |
| .github/workflows/ | Secret-free CI and manual provider checks |

See [operations](docs/OPERATIONS.md), [security](SECURITY.md) and [machine-readable readiness](docs/readiness.json). Provider credentials must be explicitly authorized and kept outside version control. No private research, private datasets or confidential results are published here.
