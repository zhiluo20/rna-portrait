"""Prepare frozen open-portrait requests from aligned counts. Runs entirely offline."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
import torch

import control_core
import renderer
from bindings import sha
from export_core import select
from factorized_grounding import Config, GroundedStateModel
from layernorm_port import install
from train import configure, math_attention

CHECKPOINT = "991f9b5bdfccf141b2d5ecc6a4b94a5f57487612de98ab6bc5d76f71ebcf3452"


def prepare(counts_file, axes_file, checkpoint, device):
    if sha(checkpoint) != CHECKPOINT:
        raise ValueError("The primary frozen checkpoint differs")
    if sha(axes_file) != "a96d6f0083412d1594bcdbbf193096666bbdc41b1fbbf834b851daddba924024":
        raise ValueError("Frozen axes or source normalization statistics changed")
    with np.load(axes_file, allow_pickle=False) as axes, np.load(counts_file, allow_pickle=False) as source:
        full, indices, names, mean, std = (axes[k] for k in ("full", "indices", "encoder", "mean", "std"))
        counts, genes, codes = (source[k] for k in ("counts", "genes", "codes"))
    if full.shape != (17522,) or indices.shape != (8192,) or not np.array_equal(names, full[indices]) or not np.array_equal(genes, full):
        raise ValueError("Inputs must match the complete ordered frozen gene axes")
    if counts.shape != (len(codes), 17522) or not len(codes) or len(set(codes.tolist())) != len(codes):
        raise ValueError("Expected one unique sample code per complete count row")
    if not np.isfinite(counts).all() or (counts < 0).any() or not (counts.sum(axis=1) > 0).all():
        raise ValueError("Incomplete, negative or empty count data")
    configure(device)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = GroundedStateModel(Config(**weights["config"]))
    model.load_state_dict(weights["state_dict"], strict=True)
    model.to(device)
    install(model, torch)
    model.eval()
    prompt = json.loads(Path(__file__).with_name("prompt.json").read_bytes())
    jobs = []
    with torch.no_grad(), math_attention():
        for start in range(0, len(codes), 8):
            x = counts[start:start + 8]
            ranks = (rankdata(x, axis=1, method="average") - .5) / 17522
            ranks[x == 0] = 0
            r = ranks[:, indices].astype(np.float16).astype(np.float32)
            z = (r - mean) / np.maximum(std, .02)
            features = np.stack((r, z.clip(-6, 6), r == 0), axis=-1).astype(np.float32)
            padded = np.concatenate((features, np.repeat(features[-1:], (-len(x)) % 8, axis=0)))
            tensor = torch.from_numpy(padded).to(device)
            result = model(torch.arange(8192, device=device), tensor,
                           torch.ones(tensor.shape[:2], dtype=torch.bool, device=device))
            affinities = result["affinity"].cpu().numpy()
            for j in range(len(x)):
                groups = select(affinities[j], np.ones(8192, dtype=bool))[2]
                rows = [{"id": i, "gene": str(names[i]), "rank": r[j, i], "z": z[j, i],
                         "measured_zero": bool(r[j, i] == 0)} for i in sorted(set(sum(groups, [])))]
                evidence = renderer.render(control_core.render(rows, groups), prompt["question"])[0]
                jobs.append({"case": str(codes[start + j]), "instructions": prompt["instructions"], "input": evidence})
    return sorted(jobs, key=lambda item: item["case"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("counts", "axes", "checkpoint", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    a = p.parse_args()
    jobs = prepare(a.counts, a.axes, a.checkpoint, a.device)
    with a.out.open("x") as f:
        json.dump(jobs, f, indent=2)
