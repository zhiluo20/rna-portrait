"""Fit an individual frozen-grid encoder from the prepared reviewer data bundle."""
import argparse
import json
import os
from pathlib import Path

import torch
from bindings import binding, sha
from design import CELLS, SEEDS, ARMS
from factorized_grounding import Config, GroundedStateModel
from layernorm_port import install
from losses import objective


def configure(device):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_float32_matmul_precision("highest")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The requested accelerator is unavailable")


def math_attention():
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except ImportError:  # Reference CPU host used PyTorch 2.3.
        return torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False)
    return sdpa_kernel(SDPBackend.MATH)


def move(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: move(v, device) for k, v in value.items()}
    return value


def run(args):
    configure(args.device)
    bind, initial = binding(args.data, args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    model = GroundedStateModel(Config(8192))
    model.load_state_dict(initial, strict=True)
    model.to(args.device).train()
    install(model, torch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "steps.jsonl").open("x") as log, math_attention():
        for step in range(args.steps):
            packet = bind(args.seed, step, args.cell, args.arm == "Cint")
            base = move(packet["base"], args.device)
            paired = move(packet["Cint"], args.device)
            _, loss, parts, qa = objective(model, base, args.cell, enabled=args.arm == "Cint", binding=paired, torch=torch)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite objective")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            if not torch.isfinite(norm):
                raise ValueError("Nonfinite gradient")
            optimizer.step()
            print(json.dumps({"step": step + 1, "loss": float(loss.detach()), "gradient_before_clip": float(norm),
                              "parts": {k: float(v.detach()) for k, v in parts.items()}, "QA": qa}, allow_nan=False), file=log, flush=True)
    full = args.steps == 1500
    checkpoint = args.out / ("MODEL.pt" if full else "DIAGNOSTIC.pt")
    tmp = args.out / "checkpoint.partial.pt"
    torch.save({"config": vars(model.config), "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "arm": args.arm, "cell": args.cell, "seed": args.seed, "steps": args.steps}, tmp)
    os.replace(tmp, checkpoint)
    receipt = {"steps": args.steps, "full_training": full, "arm": args.arm, "cell": args.cell, "seed": args.seed,
               "device": args.device, "torch": torch.__version__, "hip": torch.version.hip,
               "data_manifest_sha256": sha(args.data / "MANIFEST.json"), "checkpoint_sha256": sha(checkpoint)}
    with (args.out / "completed.json").open("x") as f:
        json.dump(receipt, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--seed", type=int, choices=SEEDS, default=11)
    p.add_argument("--cell", choices=[v[0] for v in CELLS], default="text_both")
    p.add_argument("--arm", choices=ARMS, default="Cint")
    p.add_argument("--steps", type=int, default=1500)
    args = p.parse_args()
    if not 1 <= args.steps <= 1500:
        p.error("Steps must be between 1 and 1500")
    run(args)
