# SCR: Classifier-Guided Beam Search for Retrosynthesis

Anonymized code release accompanying the NeurIPS 2026 submission.

## Installation

1. Install [syntheseus](https://github.com/microsoft/syntheseus) first.
2. Create the conda environment:
   ```
   conda env create -f environment.yml
   conda activate multiguide
   ```
3. Install this package in editable mode:
   ```
   pip install -e .
   ```
4. Set the project root environment variable (used by Hydra configs):
   ```
   export PROJECT_ROOT=$(pwd)
   ```

## Reproducing the experiments

See [REPRODUCING.md](REPRODUCING.md) for full reproduction instructions, including data/checkpoint downloads and expected runtimes.

Quickest way to verify your setup is working:
```
bash tests/smoke.sh
```
This runs `python scripts/X.py --cfg job` for each entry script (verifies imports + config composition; ~30 seconds; no data needed).

## Configuration

Configurations are managed with [Hydra](https://hydra.cc/) and live under `configs/`. The default config (`configs/config.yaml`) composes:
- `general/default.yaml` — seeds, logging
- `search/retro_star.yaml` — multi-step search algorithm
- `single_step_model/root_aligned.yaml` — single-step seq2seq model
- `classifier_guidance/reaction_type_rankinglosstrue.yaml` — guidance classifier
- `reaction_dataset/uspto_50k.yaml`, `route_dataset/uspto_190.yaml` — datasets
- `single_step_evaluation/100samples.yaml`, `multi_step_evaluation/route.yaml` — evaluation settings

Override via the command line, e.g.:
```
python scripts/search.py search=retro_star single_step_model=root_aligned
```

## Data and checkpoints

Datasets and pre-trained checkpoints are not bundled with this release. Configs reference paths under `${oc.env:PROJECT_ROOT}/data/` and `${oc.env:PROJECT_ROOT}/checkpoints/`. Place your downloaded data and checkpoints under those directories, or override the paths in the relevant config files.

## Repository layout

The Python package is named `multiguide` for historical reasons; everything user-facing refers to the project as SCR.

```
scr-submission/
├── multiguide/              # Python package (kept as-is)
│   ├── dataset/             # SMILES batching, vocab, partial sequences
│   ├── evaluation/          # Single- and multi-step metrics, LaTeX tables
│   ├── onmt/                # Seq2seq model + classifier-guided beam search
│   ├── syntheseus/          # Multi-step search orchestration
│   ├── training/            # Classifier and translator training
│   ├── property/            # Property predictor base class
│   └── helpers.py
├── scripts/                 # Entry-point scripts
├── configs/                 # Hydra configurations
├── tests/smoke.sh           # 30-second sanity check
├── data/sample/             # 5-reaction fixture for the sample run
├── setup.py
├── environment.yml
├── README.md
└── REPRODUCING.md
```
