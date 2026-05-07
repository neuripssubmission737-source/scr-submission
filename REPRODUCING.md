# Reproducing the experiments

This document covers three levels of reproduction:

1. **Smoke test** — verify the code installs and configs compose (~30 seconds, no data needed).
2. **Sample run** — run the pipeline end-to-end on a tiny bundled fixture (a few minutes).
3. **Full reproduction** — re-run the experiments reported in the paper (hours to days).

## 0. Prerequisites

```bash
conda env create -f environment.yml
conda activate multiguide
pip install -e .
export PROJECT_ROOT=$(pwd)
```

Then install [syntheseus](https://github.com/microsoft/syntheseus) per its instructions.

## 1. Smoke test (no data needed)

```bash
bash tests/smoke.sh
```

This runs `python scripts/X.py --cfg job` for every entry script. It exercises imports and Hydra config composition without performing any computation. Each script either prints `OK` or `FAIL`. Total runtime: ~30 seconds.

Use this first to confirm your environment is set up correctly.

## 2. Sample run (tiny fixture)

5 reactions from the USPTO-50k test set are bundled under `data/sample/`. To run single-step evaluation end-to-end on them:

```bash
# 1. Download checkpoints/rsmiles_50k_checkpoints/ from the artifact archive (Section 3)
#    and place it under $PROJECT_ROOT/checkpoints/.
# 2. Run the sample evaluation:
python scripts/evaluate_single_step_model_in_batch.py \
    reaction_dataset=sample \
    single_step_evaluation=sample
```

Expected runtime: a few minutes on CPU, under a minute on GPU.

> The sample dataset is bundled but model weights are not (they're a few hundred MB). Reviewers download just the rSMILES 50k checkpoint (≈ 210 MB) for this step instead of the full archive.

## 3. Full reproduction

### Classifier checkpoints (OSF)

The author-trained classifier checkpoints are archived at:

**Checkpoint archive: `https://osf.io/nyazq/overview?view_only=0fb8e747409c4067ba2299124bcf7b46`**

Single archive: `bundle3_classifier_checkpoints.tar.gz` (~15 MB). Extract into `$PROJECT_ROOT`:

```bash
tar -xzf bundle3_classifier_checkpoints.tar.gz
```

Expected structure after extraction:

```
$PROJECT_ROOT/checkpoints/
├── reaction_type_50k_samples_augment0_wrong3_rankingtrue_withproducttrue_20260124_234338/   # reaction-type classifier (checkpoint_45.pt)
├── similarity_rankinglossfalse_train_oversampled_20260310_143606_20260311_152314/           # tanimoto classifier (checkpoint_70.pt)
├── product_classifier/
└── retro_star/
```

### Single-step model

The base rSMILES checkpoint and all baseline single-step models (chemformer, gln, neuralsym, etc.) are available via [syntheseus](https://github.com/microsoft/syntheseus). Follow syntheseus's instructions to download them.

The author-finetuned rSMILES checkpoint on USPTO-190 is not currently shared in this anonymous archive (file too large to upload reliably from the source machine; the included Hydra config can be used to re-finetune from the syntheseus base if needed).

### Datasets

The datasets used in the paper are public:

- **USPTO-50k**: download from https://github.com/Hanjun-Dai/GLN/tree/master/gln/data_process or any USPTO-50k reproducibility source
- **USPTO-190**: derived from USPTO-50k routes; the 190 target list is in the paper's appendix
- **Pistachio reachable / Pistachio hard**: target lists in the paper's appendix; the reaction graph itself is from the [DESP paper's release](https://github.com/CoinCheung/DESP)

Place under `$PROJECT_ROOT/data/`:

```
$PROJECT_ROOT/data/
├── uspto_50k/
├── uspto_190/
├── pistachio_reachable/
├── pistachio_hard/
└── vocab_rsmiles_50k.txt
```

### Classifier training data

The exact classifier training data used by the author is not bundled. To retrain classifiers from scratch, regenerate using:

```bash
python scripts/train_property_predictor.py
```

with the included Hydra configs. The pipeline derives training data from the raw USPTO-50k CSVs.

### Single-step evaluation (USPTO-190 / USPTO-50k)

```bash
# Generate predictions on the test set
python scripts/evaluate_single_step_model_in_batch.py

# Aggregate results into the LaTeX tables shown in the paper
python scripts/report_single_step_evaluation.py
```

Approximate runtime: 2–6 hours on a single GPU.

### Multi-step search (USPTO-190, Pistachio)

```bash
# Run Retro* search guided by a classifier
python scripts/search.py route_dataset=uspto_190

# Score the resulting search graphs
python scripts/evaluate_multistep.py route_dataset=uspto_190

# Aggregate into LaTeX tables
python scripts/report_multi_step_evaluation.py route_dataset=uspto_190
```

For Pistachio benchmarks: substitute `route_dataset=pistachio_reachable` or `route_dataset=pistachio_hard`.

Approximate runtime: 12–48 hours per dataset on a single GPU.

### Training the property predictors (optional — checkpoints provided)

Pretrained classifier checkpoints are included in the artifact archive. To retrain from scratch:

```bash
python scripts/train_property_predictor.py
# Or with generator-augmented training data:
python scripts/train_property_predictor_with_generator.py
```

Approximate runtime: 6–24 hours per classifier on a single GPU.

## Hardware

Experiments in the paper were run on a single NVIDIA GPU (24+ GB VRAM recommended). CPU is feasible for the smoke test and sample run only.
