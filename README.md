# Federated Motion Recognition

Kaggle competition: [Federated Motion Recognition Challenge](https://www.kaggle.com/competitions/federated-motion-recognition-challenge/overview)

Method: **QuantFedAvgM-AdamLocal**. Settings are in [submission/frozen_config.json](submission/frozen_config.json). Runs on CPU.

## Folders

| Folder | Content |
|---|---|
| [submission/](submission) | Source code to hand in: `train.py`, settings and dependencies. Also optional extras: `experiments.py` and its `results/`, and a draft `REPORT.md` |
| [ref_starter/](ref_starter) | Course starter: data, phone scenario, message meter, tracker and FedAvg baseline. Needed to run |
| [exp/](exp) | Tuning code used to choose the settings (`sweep.py`, `fl_core.py`) |
| [notebook/](notebook) | `federated_motion_12configs.ipynb` (declared 12-configuration search; saves to `search12_results/`), `federated_motion_report.ipynb` (comparison, ablation, limitations and checklist for the report) and an older copy of the Kaggle notebook. Not needed to run `train.py` |
| [report_results/](report_results) | Tables, figure, experiment log and checklist created by the report notebook |
| [runs/](runs) | Output of training runs: logs, checkpoints and predictions. Can be recreated |
| `.venv/` | Local Python environment. Do not hand in |

| File | Content |
|---|---|
| [fixed first version.ipynb](<fixed first version.ipynb>) | Original Kaggle notebook |
| [submission.csv](submission.csv) | Seed 101 predictions written by the report notebook |

## 1. Set up (once)

Skip this if the project already has a working `.venv` folder.

`ref_starter/` is a copy of the course starter from https://gitlab.inria.fr/jingywan/federated-learning-2026.git (commit `9d4cf76`).

Use Python 3.10 to 3.13 (tested with 3.12). From the project root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r submission/requirements.txt
```

The project root also needs the course files, in one of these layouts:

| Data (`train.npz`, `validation.npz`, `test.npz`, `smartphone_scenario.json`) | `communication.py`, `tracker.py` |
|---|---|
| `ref_starter/lab2/` | `ref_starter/lab2/src/` |
| project root | `pytorch_starter/` |

## 2. Run the official seeds

From the project root:

```bash
source .venv/bin/activate
cd submission
python train.py --seed 101
python train.py --seed 202
python train.py --seed 303
```

Each seed takes a few seconds.

## 3. Results

Each run creates `runs/ours_seed<seed>/` in the project root:

| File | Content |
|---|---|
| `submission.csv` | Predictions to upload to Kaggle |
| `summary.json` | Final accuracy, bytes used, compute per client |
| `metrics.csv` | Accuracy and bytes after every round |
| `messages.jsonl` | Every message sent and its size |

Expected validation accuracy (may differ slightly on another computer or PyTorch version):

| Seed | 101 | 202 | 303 |
|---|---|---|---|
| Accuracy | 0.9394 | 0.9237 | 0.9337 |

## If you get an error

| Error | Fix |
|---|---|
| `No module named 'torch'` or `python: command not found` | Activate `.venv` (see above) |
| `FileExistsError: Use a new or empty output directory` | From `submission/`, delete the old run (`rm -rf ../runs/ours_seed101`) or add `--out ../runs/new_name` |
| `FileNotFoundError: None of [...] contains [...]` | Check the file layout in section 1; if only the data is elsewhere, add `--data <folder>` |

## Report notebook

Open [federated_motion_report.ipynb](notebook/federated_motion_report.ipynb), select the `.venv` kernel and choose **Run All** (about 4 minutes). It saves tables in `report_results/`. The figure needs `pip install matplotlib`.
