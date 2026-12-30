# Federated Motion Recognition Challenge

Course: **Federated Learning & Data Privacy**. Opens **13 November 2026**, ends **1 February 2027**, Europe/Paris. Teams of up to **2 students**. Exact opening/closing times and course submission portal will be announced before launch.

Train a global smartphone activity classifier without pooling client data for optimization. Each client is one person. Different simulated phone tiers have different local compute allowances; all teams use the same fixed five-client participation schedule.

## Start

```bash
python -m pip install -r pytorch_starter/requirements.txt
python pytorch_starter/train.py --out runs/fedavg_seed101 --seed 101
```

See `pytorch_starter/README.md` for the API, accounting scope, output artifacts, and extension points. The earlier `baseline.py` NumPy version is retained as a historical reference only; it does not implement the current phone-tier policy and is not an official submission starter.

## Data

- `train.npz`: 5,950 examples from 17 people; fields `x`, `y`, `client_id`.
- `validation.npz`: 1,402 examples from four different people; same fields.
- `test.npz`: 2,947 examples from nine held-out people; fields `x`, `id`.
- `sample_submission.csv`: `id,activity`; dummy predictions.
- `smartphone_scenario.json`: fixed low/medium/high phone profiles and 40 five-client rounds.

Inputs are 561 supplied float32 features; labels are int64. Labels 0–5 mean walking, walking upstairs, walking downstairs, sitting, standing, lying down. They are original UCI labels minus one. Do not use client IDs as model features. The splits have disjoint people. Validation is for configuration selection and reporting, never training. Test features are for final inference only.

## Current rules

| Constraint | Rule |
|---|---|
| Architecture | 561→32 ReLU→6; fixed |
| Total communication | 4 MiB (4,194,304 bytes), uploads + downloads |
| Phone computation | Low 400, medium 700, high 1,750 example evaluations per participation |
| Tier allocation | 6 low, 6 medium, 5 high; fixed and independent of data distribution |
| Participation | Five fixed clients per round, same schedule for every team/seed |
| Maximum rounds | 40 |
| Batch size | At most 64 |
| Hyperparameter search | Declare at most 12 configurations, each evaluated on up to three seeds |
| Kaggle feedback | Up to two submissions per team per day, subject to host configuration |

All gradient computations on examples must be counted. All model/auxiliary transfers must pass through the message meter, including compression metadata. No extra unmetered communication, raw-example sharing, external data, pretrained checkpoints, or persistent state from earlier runs. Client state may persist within a run, with any transfers charged. No inference ensembles. 

## Submission and assessment

Kaggle ranks final-model accuracy. Final course performance is determined by instructor retraining across seeds 101, 202, 303 with one frozen configuration. The fixed schedule/tier assignment does not change with training seed. No best-seed or best-checkpoint selection. The budget checkpoints support analysis; the primary metric remains final-budget accuracy.

Submit source code, dependencies, one configuration, a rerun command, experiment log, and a report including a fair FedAvg comparison and one ablation. The source dataset is public: label lookup, matching held-out examples against public copies, and embedding predictions/labels in code are prohibited assessment shortcuts. Final predictions are regenerated from retrained weights.

## Attribution

Adapted from Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013), *Human Activity Recognition Using Smartphones*, UCI Machine Learning Repository. https://doi.org/10.24432/C54S4K

Original data: https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

License: Creative Commons Attribution 4.0 International, https://creativecommons.org/licenses/by/4.0/

Changes: four original training subjects held out for validation; test rows reordered; row identifiers added; labels changed from 1–6 to 0–5; data repackaged into NPZ; public/private scoring subsets added. Original test people remain held out. No endorsement by the original authors is implied. Assessment conditions govern credited course work and do not replace the dataset's CC BY reuse license.

Current FedAvg reference policy: every participating client runs exactly one local epoch. Tier allowances are ceilings for student algorithms, not epoch targets for the reference. The low-tier allowance is 400 examples so its largest dataset (392 samples) can complete one epoch.
