# WrenNet

Minimal local PyTorch training for WrenNet, as presented at ICASSP 2026. No Docker, Hydra, Lightning, or config files.

Defaults follow the paper where it is explicit: 32 kHz mono, 3 s clips, 512-point FFT, 320-sample hop, 64 filter bins, 150–16 kHz band, 32 base filters, 64-dimensional unidirectional GRU, temporal attention, AdamW, cosine annealing, focal distillation with `alpha=0.4`, `T=3.0`, and `gamma=4.0`.

## Install

```bash
python -m pip install -r requirements.txt
```

CPU-only PyTorch:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
```

## Smoke test

Runs one short random-data check for every mode and frontend.

```bash
python smoke_test.py
```

## Data layout

```
data/bird_sound_dataset/
  Turdus_merula/
    rec_001.mp3
    rec_002.mp3
  Erithacus_rubecula/
    rec_003.mp3
```

One subfolder per class. The order you pass to `--classes` is the label-index order. If `--classes` is omitted, all subfolders are used in sorted order.

An optional no-birds folder can be passed with `--no-birds-dir`. Its files get the final class index.

## Training

Standard mel WrenNet, supervised, from scratch:

```bash
python train.py \
  --mode supervised --frontend mel \
  --classes Turdus_merula Erithacus_rubecula \
  --data-dir /path/to/bird_sound_dataset \
  --no-birds-dir /path/to/no_birds \
  --epochs 150 --batch-size 64 --device auto
```

Semi-learnable filterbank, supervised, from scratch:

```bash
python train.py \
  --mode supervised --frontend semi \
  --classes Turdus_merula Erithacus_rubecula \
  --data-dir /path/to/bird_sound_dataset \
  --no-birds-dir /path/to/no_birds \
  --epochs 150 --batch-size 64
```

Standard mel WrenNet with BirdNET-style distillation:

```bash
python train.py \
  --mode distill --frontend mel \
  --classes Turdus_merula Erithacus_rubecula \
  --data-dir /path/to/bird_sound_dataset \
  --no-birds-dir /path/to/no_birds \
  --soft-labels /path/to/soft_labels \
  --epochs 150 --batch-size 64
```

Semi-learnable filterbank with distillation:

```bash
python train.py \
  --mode distill --frontend semi \
  --classes Turdus_merula Erithacus_rubecula \
  --data-dir /path/to/bird_sound_dataset \
  --no-birds-dir /path/to/no_birds \
  --soft-labels /path/to/soft_labels \
  --epochs 150 --batch-size 64
```

`--soft-labels` points to a directory containing:

```
soft_labels.json
soft_labels_metadata.json
```

`soft_labels.json` maps a relative audio path such as `Turdus_merula/rec_001.mp3` to teacher probabilities. `soft_labels_metadata.json` contains `target_species`, which defines the teacher's class order. The trainer remaps those probabilities into your `--classes` order, drops unused teacher classes, and renormalizes.

## Filterbanks

- `--frontend mel`: fixed mel filterbank.
- `--frontend linear`: fixed linear triangular filterbank.
- `--frontend semi`: sigmoid-weighted log/linear transition with learnable `breakpoint` and `transition_width`, initialized to 8 kHz and 200 by default.
- `--frontend fully`: fully learnable triangular filter centers, initialized from linear spacing.

For `semi`, the breakpoint uses `15x` the base learning rate and the transition width uses `5x` by default. Pass `--filter-lr` to override both with one value.

## Training details

The hard loss is class-weighted focal cross-entropy. Distillation adds temperature-scaled KL divergence:

```
loss = (1 - alpha) * focal + alpha * KL(student || teacher) * T^2
```

Defaults are `--alpha 0.4`, `--temperature 3.0`, `--gamma 4.0`, `--lr 1e-3`, `--weight-decay 0.01`, and cosine annealing over `--epochs`.

The paper also describes alternating optimization phases, gradient noise injection, oscillatory perturbations, momentum resets, and validation-guided filter searches; those extra heuristics are not reproduced here.

## Outputs

Each run writes to `runs/<mode>_<frontend>_<timestamp>/`:

```
config.json
classes.json
history.json
model.pt
```

`model.pt` contains `state_dict`, `classes`, `config`, and `test_acc`.

## Repository layout

```
train.py          CLI entrypoint
smoke_test.py     random-data check for all mode/frontend combinations
wrennet/model.py  WrenNet, filterbanks, causal encoder, GRU, attention
wrennet/data.py   audio dataset, soft-label remapping, random dataset
wrennet/train.py  training loop and CLI options
wrennet/smoke.py  smoke-test runner
tests/            small pytest checks
```
