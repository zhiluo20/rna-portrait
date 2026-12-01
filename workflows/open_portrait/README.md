# Training and reproducing open RNA portraits

This workflow trains the numerical expression encoder and renders specimen-level hypotheses with a separately hosted language model. Starting with the prepared source bundle reproduces the stage at which the original paired training runs began. The earlier alignment/prototype workflow has its own entry point in the parent repository.

## Data and fitted models

Extract `training-inputs.tar.zst` into `data/` and `model-grid.tar.zst` into `grid/` in your review workspace. Both are distributed separately from this code. Verify their SHA-256 digests against the review release receipt. The selected model checkpoint has SHA-256 `991f9b5bdfccf141b2d5ecc6a4b94a5f57487612de98ab6bc5d76f71ebcf3452`. The prepared bundle contains full-axis ranks, two verified copies of model inputs, source roles, gene axes, source supervision, language vectors, registered donor geometry, per-seed initial states, program queries and matched batch/mask plans. The grid contains 60 original model checkpoints and six held-out state matrices. The review release also supplies the historical training/recovery source snapshots.

The complete source axis comprises 17,522 genes. The encoder receives 8,192. Source training used 9,377 records. The 2,349 subject-calibration and 7,340 study-holdout records enter only after fitting. Each step samples 16 source training records. Three out of four updates use 1,024 genes, with every fourth update using the full encoder axis. The workflow retains the original 1,500-step AdamW schedule, five explicit FP32 layer normalizations, mathematical attention and paired-intervention objective. The eight 96-dimensional slots are unnamed. A slot has no fixed diagnostic class.

## Refit or inspect a checkpoint

Run commands from this directory. The original GPU stack used deterministic ROCm on gfx1151, PyTorch 2.12.0a0+rocm7.13.0a20260411, NumPy 2.4.3 and SciPy 1.18.0. Its CPU preprocessing environment used Python 3.12, PyTorch 2.3.1+cpu, NumPy 1.26.4 and SciPy 1.16.3. The portable wrapper performs CPU packet construction in the selected Python process. Cross-runtime and other-device floating-point equivalence requires measurement.

```sh
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1
python train.py --data data --out fit/primary
python export_states.py --data data --checkpoint fit/primary/MODEL.pt --out fit/postfit
```

`train.py --steps 4` writes a diagnostic checkpoint and records each loss, component and pre-clipping gradient norm. A full run writes `MODEL.pt` and the completion receipt. A stopped run retains its step log. Choose a fresh output directory for each attempt. To recreate the grid, run the following from a POSIX shell, or select individual `--seed`, `--cell` and `--arm` values.

```sh
set -e
for seed in 11 29 47; do
  for cell in none_W0 none_W1 opaque_neither opaque_direct_only opaque_assignment_only opaque_both text_neither text_direct_only text_assignment_only text_both; do
    for arm in M Cint; do
      python train.py --data data --seed "$seed" --cell "$cell" --arm "$arm" --out "fit/seed$seed/$cell/$arm"
    done
  done
done
```

The historical composite included 59 retained fits and one replay. The primary is seed 11, `text_both`, arm `Cint`. The source freeze defines controls and training draws for all three seeds. `M` uses the base objective and `Cint` additionally constrains responses to same-study RNA substitutions.

## Generate the frozen input of a new specimen

Use an NPZ with arrays `genes` (the exact 17,522 ordered symbols), `counts` (sample × gene, measured nonnegative expression abundances) and unique `codes`. Supply the review file `frozen_model_axes.npz` for Ensembl IDs, symbol order, encoder indices and source training means and standard deviations. Zeros are measured zeros. Missing genes require an eligibility decision upstream. The primary procedure ranks all measurements, applies the original float16 storage round-trip to encoder ranks, and exports the selected evidence in the historical order. Each slot displays up to 16 qualifying measurements with affinity ≥0.25. The table includes each unique selected gene once.

```sh
python prepare_requests.py --counts counts.npz --axes frozen_model_axes.npz --checkpoint data/selected/MODEL.pt --out jobs.json
python generate_portraits.py jobs.json --model gpt-6.2-sol --reasoning-effort medium --max-output-tokens 8192 --dry-run
```

The dry run validates request structure locally. The archived responses supply the original prose for analyses. New text generation requires separate consent, real network access and an API key. For approved fresh generation, check the network from the intended runtime, then supply a new output directory.

```sh
python generate_portraits.py --check-network
python generate_portraits.py jobs.json --out generated --model gpt-6.2-sol --reasoning-effort medium --max-output-tokens 8192
```

## Recompute the held-out numerical diagnostic

```sh
python heldout_readout.py --data data --states-index grid/index.json --readouts derived.npz --table heldout.tsv
```

The script exports the frozen programme-query scores and programme-mean RNA ranks for 7,340 records, computes correlations within each held-out study, and writes all 50 programmes for both arms and all three seeds. The smaller review `readouts.npz` supports independent regeneration of the table with only `--readouts` and `--table`. This post-fit analysis addresses absolute RNA programme abundance. Training's intervention objective concerns differences after directed substitutions.
