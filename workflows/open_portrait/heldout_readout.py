"""Post-fit diagnostic for the registered text_both paired models on held-out studies."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from query_response_reference import query_responses


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def summarize(source, out):
    with np.load(source, allow_pickle=False) as z, out.open("x") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["seed", "arm", "study", "program", "n", "spearman"])
        studies, programs, proxy = z["study"], z["programs"], z["proxy"]
        for seed in (11, 29, 47):
            for arm in ("M", "Cint"):
                scores = z[f"{seed}_{arm}"]
                for study in sorted(set(studies)):
                    within = studies == study
                    for j, program in enumerate(programs):
                        x, y = scores[within, j], proxy[within, j]
                        use = np.isfinite(x) & np.isfinite(y)
                        x, y = x[use], y[use]
                        rho = ""
                        if len(x) >= 3 and np.ptp(x) > 0 and np.ptp(y) > 0:
                            rho = float(spearmanr(x, y).statistic)
                        w.writerow([seed, arm, study, program, len(x), rho])


def export(data, states_index, out):
    meta = json.loads((data / "metadata.json").read_bytes())
    idx = np.array([i for i, row in enumerate(meta["identities"]) if row["role"] == "source_study_holdout"])
    if len(idx) != 7340:
        raise ValueError("Expected 7,340 source study holdouts")
    symbols = {s: k for k, s in enumerate(meta["full_symbols"])}
    full = np.load(data / "ranks_full.npy", mmap_mode="r", allow_pickle=False)
    proxy = np.full((len(idx), len(meta["program_ids"])), np.nan, dtype=np.float32)
    for j, members in enumerate(meta["mapped"]):
        if members:
            sub = full[np.ix_(idx, [symbols[s] for s in members])].astype(np.float16).astype(np.float32)
            proxy[:, j] = sub.mean(axis=1)
    results = {"study": np.array([meta["identities"][i]["study"] for i in idx]), "source_row": idx,
               "programs": np.array(meta["program_ids"]), "proxy": proxy}
    records = json.loads(states_index.read_bytes())["model_records"]
    torch.set_num_threads(1)
    for seed in (11, 29, 47):
        with np.load(data / f"seed{seed}/queries.npz", allow_pickle=False) as q:
            queries = torch.from_numpy(q["queries"].copy())
        for arm in ("M", "Cint"):
            matches = [r for r in records if (r["seed"], r["cell"], r["arm"]) == (seed, "text_both", arm)]
            if len(matches) != 1:
                raise ValueError("Missing or ambiguous paired model")
            spec = matches[0]["states"]
            path = states_index.parent / spec["path"]
            if sha(path) != spec["sha256"]:
                raise ValueError("Post-fit states changed")
            states = np.load(path, mmap_mode="r", allow_pickle=False)
            selected = np.arange(len(idx)) if spec.get("row_order") == "source_study_holdout" else idx
            if spec.get("row_order") == "source_study_holdout" and states.shape != (7340, 8, 96):
                raise ValueError("Invalid held-out state matrix")
            chunks = [query_responses(torch.from_numpy(states[rows]), queries).numpy()
                      for rows in np.array_split(selected, 32)]
            results[f"{seed}_{arm}"] = np.concatenate(chunks)
    with out.open("xb") as f:
        np.savez_compressed(f, **results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path)
    p.add_argument("--states-index", type=Path)
    p.add_argument("--readouts", type=Path, required=True)
    p.add_argument("--table", type=Path, required=True)
    args = p.parse_args()
    if args.data and args.states_index:
        export(args.data, args.states_index, args.readouts)
    summarize(args.readouts, args.table)
