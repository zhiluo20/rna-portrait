"""Export post-fit numerical states for the three source split roles in source order."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from bindings import sha
from factorized_grounding import Config, GroundedStateModel, features
from layernorm_port import install
from train import configure, math_attention


def export(data, checkpoint, output, device):
    manifest = json.loads((data / "MANIFEST.json").read_bytes())
    path = data / "model_inputs.npz"
    if sha(path) != manifest[path.name]["sha256"]:
        raise ValueError("Model input archive fingerprint changed")
    with np.load(path, allow_pickle=False) as z:
        rank = z["rank"]
        mean, std = torch.from_numpy(z["mean"]), torch.from_numpy(z["std"])
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["steps"] != 1500:
        raise ValueError("Expected a complete fit")
    configure(device)
    model = GroundedStateModel(Config(**state["config"]))
    model.load_state_dict(state["state_dict"])
    model.to(device).eval()
    install(model, torch)
    output.mkdir(parents=True, exist_ok=False)
    temp = output / "states.incomplete.npy"
    cache = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float32, shape=(len(rank), 8, 96))
    ids = torch.arange(8192, device=device)
    with torch.no_grad(), math_attention():
        for start in range(0, len(rank), 8):
            r = torch.from_numpy(rank[start:start + 8].astype(np.float32))
            x = features(r, mean, std).to(device)
            visible = torch.ones(r.shape, device=device, dtype=torch.bool)
            y = model(ids, x, visible)["states"]
            if not torch.isfinite(y).all():
                raise ValueError("Nonfinite post-fit export")
            cache[start:start + len(y)] = y.cpu().numpy()
    cache.flush()
    del cache
    temp.rename(output / "FINAL_STATES.npy")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "checkpoint", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    a = p.parse_args()
    export(a.data, a.checkpoint, a.out, a.device)
