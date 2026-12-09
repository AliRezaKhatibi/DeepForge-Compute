"""Deterministic synthetic training; no private datasets or credentials."""
import argparse
import json
import math
from pathlib import Path


def train(device="cpu", seed=42, steps=30):
    import torch
    torch.manual_seed(seed)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    dev = torch.device(device)
    x = torch.randn(256, 32, device=dev)
    y = x.sum(1, keepdim=True)
    model = torch.nn.Linear(32, 1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=0.03)
    losses = []
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(model(x), y)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().cpu()))
    if device == "cuda":
        torch.cuda.synchronize()
    evidence = {"schema_version": 1, "device": device, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None, "seed": seed, "steps": steps, "torch_version": str(torch.__version__), "initial_loss": losses[0], "final_loss": losses[-1]}
    validate(evidence, device)
    return evidence


def validate(e, device):
    if e.get("schema_version") != 1 or e.get("device") != device or e.get("seed") != 42 or e.get("steps") != 30:
        raise ValueError("Evidence configuration mismatch")
    a, b = e["initial_loss"], e["final_loss"]
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in (a, b)) or not 0 <= b < a:
        raise ValueError("Invalid loss evidence")
    if device == "cuda" and not isinstance(e.get("gpu"), str):
        raise ValueError("GPU evidence missing")
    return e


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--output", default="results/smoke.json")
    a = p.parse_args()
    evidence = train(a.device)
    path = Path(a.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence))
