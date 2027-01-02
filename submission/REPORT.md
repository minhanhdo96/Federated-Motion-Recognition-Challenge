# Federated Motion Recognition: report

## Team and algorithm

- **Team members:** _Thi Minh Anh DO - Thanh Phu NGUYEN_
- **Method name:** QuantFedAvgM-AdamLocal (quantized FedAvg with server momentum and Adam local training)
- **Frozen configuration:** [Frozen configuration](frozen_config.json)
- **Kaggle score:** 0.95102 (Kaggle submission score obtained using the prediction file generated from our selected 12-configuration search. The test labels are not available locally, so this score cannot be independently reproduced from the local dataset.)

Rerun commands, from the project root (the three differ only in `--seed`):

```bash
python -m pip install -r submission/requirements.txt
python submission/train.py --seed 101
python submission/train.py --seed 202
python submission/train.py --seed 303
```

Each run writes to `runs/ours_seed<seed>`, which must not already exist. The script imports the instructor's `communication.py` and `tracker.py` without changes, from `pytorch_starter/` or `ref_starter/lab2/src/`. It finds the data at the project root or in `ref_starter/lab2/`; otherwise pass `--data <folder>`.

The training script and Kaggle notebook were compared using seeds 101, 202 and 303. In that comparison, the 360 message hashes matched, and the generated prediction files were identical.

## Hypothesis

The main limitation is **communication**. A full-precision five-client round costs 745,120 bytes, so FedAvg can run only 5 of the 40 rounds within 4 MiB. We expected that compressing messages would allow many more aggregation steps, and that this would matter more than the precision lost by quantization.

We expected two supporting changes to help:

- **Heterogeneous compute:** using the full phone-tier allowance gets more learning out of each participation.
- **Noisy partial participation:** each round sees 5 of 17 people, so server momentum should smooth updates from different people.

## Method

**Client update.** Each selected phone decodes the global model and trains with Adam (fresh state each participation, default betas), batch size 32, and cross-entropy with label smoothing 0.1. It processes exactly its tier allowance (400 / 700 / 1,750 example evaluations; repeats count). The learning rate is derived from the received round number `r`:

`lr(r) = 0.01 × (0.03 + 0.97 × 0.5 × (1 + cos(π (r − 1) / 35)))`

The phone computes its update `Δ = trained weights − received weights`, adds its stored error-feedback residual `e`, and uploads `Q(Δ + e)`. It keeps `e ← (Δ + e) − Q(Δ + e)` locally.

**Server aggregation.** With `n_k` the number of distinct records of client `k`:

- `Δ_avg = Σ n_k Δ_k / Σ n_k`
- `m ← 0.7 m + Δ_avg`
- `w ← w + 1.0 × m`

The server model `w` stays in full precision.

**Message encoding.** Raw bytes, no `torch.save` framing. For each row of each tensor (40 rows), a float16 minimum and step are sent with b-bit codes. Downloads use b = 7 with nearest rounding. Uploads use b = 3 with stochastic rounding.

| Message | Bytes | Full-precision equivalent | Reduction |
|---|---|---|---|
| Download (7-bit model) | 16,078 | 74,512 | 4.6× |
| Upload (3-bit update) | 6,987 | 74,512 | 10.7× |
| Five-client round | 115,325 | 745,120 | 6.5× |

This gives 36 rounds and 4,151,700 bytes (2,894,040 download, 1,257,660 upload). The remaining 42,604 bytes cannot pay for another round.

**Communicated auxiliary state** (included in the sizes above, all metered):

| Item | Purpose | Bytes per message | Over 360 messages |
|---|---|---|---|
| Magic byte and bit width | Decoding | 2 | 720 |
| Round number | Learning-rate schedule | 2 | 720 |
| Record count `n_k` (zero in downloads) | Aggregation weight | 4 | 1,440 |
| float16 minimum and step, 40 rows | Dequantization | 160 | 57,600 |
| **Total** | | **168** | **60,480 (1.5% of traffic)** |

**Never transmitted:** the error-feedback residual (72,728 bytes stored per phone), the Adam state, and the server momentum. Tensor shapes, the number of planned rounds and the schedule settings are fixed protocol constants.

## Controlled comparison

All methods use the same architecture, seeds, client schedule, 4 MiB cap and tier ceilings, on one CPU thread.

**Baselines.** They call the supplied `FedAvgClient`, `FedAvgServer` and `TorchMessageCodec`.

- *Supplied:* one local epoch, SGD, learning rate 0.03, batch 64.
- *Tuned:* best of 60 configurations (10 learning rates × 3 batch sizes × one epoch or full allowance), each on 3 seeds, chosen by mean validation accuracy. Both tuned rows use learning rate 0.05 and batch 16.

The local copy of the starter's `train.py` now defaults to one gradient step per participation and a 36 MiB budget. We therefore did not use its command line; we gave each supplied client exactly one epoch, as the README's reference policy states. The README quotes 749,090 bytes per round; we measured 745,120 with PyTorch 2.6.0. Either way, 5 rounds fit.

| Method | Val 101 | Val 202 | Val 303 | Mean ± std | Rounds | Bytes | Local steps | Examples | Seconds per seed |
|---|---|---|---|---|---|---|---|---|---|
| FedAvg, supplied | 0.668 | 0.550 | 0.375 | 0.531 ± 0.148 | 5 | 3,725,600 | 146 | 8,674 | 0.07 |
| FedAvg, tuned, one epoch | 0.720 | 0.809 | 0.702 | 0.744 ± 0.057 | 5 | 3,725,600 | 552 | 8,674 | 0.10 |
| FedAvg, tuned, full allowance | 0.825 | 0.835 | 0.720 | 0.793 ± 0.064 | 5 | 3,725,600 | 1,349 | 21,100 | 0.16 |
| **Ours** | **0.939** | **0.924** | **0.934** | **0.932 ± 0.008** | 36 | 4,151,700 | 5,522 | 168,900 | 1.09 |

Runtime was measured on an Apple M4 Pro (macOS 26.7.3, Python 3.12, PyTorch 2.6.0). It covers data loading, training and a final evaluation, without per-round diagnostics or file export.

Mean validation accuracy at each communication checkpoint (last completed round at or below the cap):

| Cap | Supplied FedAvg | Tuned FedAvg (full allowance) | Ours |
|---|---|---|---|
| 25% (1 MiB) | 0.260 | 0.601 | 0.858 |
| 50% (2 MiB) | 0.431 | 0.730 | 0.907 |
| 100% (4 MiB) | 0.531 | 0.793 | 0.932 |

![Validation accuracy against communication](results/accuracy_vs_bytes.png)

The figure's "tuned" curve is the full-allowance version.

**Budget differences.**

- *Bytes:* all methods are under the same cap. Each stops at its last complete round, so ours uses 4.15 MB and FedAvg 3.73 MB.
- *Compute:* all stay within the per-participation ceilings, but ours does far more total work (19× the supplied FedAvg, 8× the tuned full-allowance one). This is mostly because there are 36 rounds instead of 5. Total compute is not capped by the rules.
- *Compute check:* our method with only one epoch per participation (62,567 examples) still reaches 0.923.

## Ablation

**Central change removed: compression.** Messages become full-precision `torch.save` files, and error feedback and stochastic rounding, which are part of the codec, are switched off. All other settings and rules are unchanged.

| | Val 101 | Val 202 | Val 303 | Mean | Rounds |
|---|---|---|---|---|---|
| Ours | 0.939 | 0.924 | 0.934 | 0.932 | 36 |
| Without compression | 0.688 | 0.792 | 0.820 | 0.766 | 5 |

**What this establishes.** Under this byte cap, compression accounts for a 16.6-point gain, by allowing 36 rounds instead of 5. Without it, our other changes do not beat tuned FedAvg (0.766 against 0.793). It does not show that quantization helps at an equal number of rounds.

**Secondary ablations** (one change each, same three seeds):

| Change | Mean ± std | Difference from 0.932 | Reading |
|---|---|---|---|
| No label smoothing | 0.891 ± 0.008 | −4.1 | Clear benefit |
| 8-bit both directions (22 rounds) | 0.912 ± 0.008 | −2.0 | More rounds beat more precision |
| No server momentum | 0.914 ± 0.005 | −1.8 | Helps |
| One local epoch | 0.923 ± 0.007 | −0.9 | Small; full allowance costs 2.7× the compute |
| Constant learning rate | 0.925 ± 0.006 | −0.7 | Not conclusive |
| No error feedback | 0.930 ± 0.006 | −0.2 | No measurable effect |
| Deterministic rounding | 0.933 ± 0.003 | +0.1 | No measurable effect |

With three seeds, differences of about 1 point or less cannot be told apart. **We cannot claim that error feedback or stochastic rounding helps** in this setting. They remain in the frozen configuration, which was not changed after these ablations.

## Search and reproducibility

Our hyperparameter selection followed a two-stage process. The purpose of the initial exploration was to understand the behaviour of the method and identify promising hyperparameter settings, rather than to select configurations arbitrarily.

**Stage 1: Exploratory investigation.** We initially investigated at least 60 configurations for our method, varying parameters such as client learning rate, batch size, server momentum, label smoothing, quantization precision and learning-rate scheduling. The aim was to understand the behaviour of the method and the range of plausible settings. This initial exploration exceeded the course limit of 12 configurations, and we acknowledge this departure from the stated rule.

The original outputs of these exploratory runs were not retained. The results in `submission/results/experiment_log.csv` are reconstructions produced using the earlier harness `exp/fl_core.py`; they are not original run records. Because the base settings and implementation changed between tuning stages, these reconstructed results should not be treated as directly comparable to the final implementation.

**How the focused search was designed.** The focused search tested selected alternatives around the method's main design choices. The table below describes the rationale for testing each alternative. It does not claim that the original exploratory runs established that a particular value was optimal: the original per-configuration outputs are unavailable, so that stronger claim cannot now be verified.

| Hyperparameter / design choice | Values tested in the focused search | Rationale for including the alternatives |
|---|---|---|
| Client learning rate | 0.003 and 0.03, alongside the base setting | Test a lower and a higher learning rate relative to the base learning rate of 0.01. |
| Batch size | 16 and 64, alongside the base setting | Compare smaller batches, which give more frequent parameter updates, with larger batches. |
| Server momentum | 0.0 and 0.9, alongside the base setting | Compare no server momentum with a high-momentum setting to assess smoothing of updates under partial participation. |
| Label smoothing | 0.0 and 0.2, alongside the base setting | Test removing label smoothing and using stronger smoothing relative to the base setting of 0.1. |
| Quantization precision | 8-bit downlink and 4-bit uplink | Test a different communication-precision trade-off. |
| Learning-rate schedule | Constant learning rate | Compare the cosine schedule with a constant-rate alternative. |
| Client optimizer | SGD with momentum 0.9 and learning rate 0.05 | Include an optimizer alternative to the Adam-based base method. |

**Stage 2: Focused 12-configuration search.** We then evaluated 12 configurations, each using seeds 101, 202 and 303. We compared their validation accuracies and selected the frozen configuration from this search. The complete configuration definitions and results are documented in `notebook/federated_motion_12configs.ipynb`. The rationale table above explains the intended comparisons; it should not be read as evidence that the unavailable original exploratory logs demonstrated that the selected values were best.

**Kaggle evaluation.** We generated a submission file using the selected configuration from the focused 12-configuration search. It achieved a Kaggle score of **0.95102**. This is an additional evaluation on the competition test set and is distinct from the validation accuracy used for model selection. Test labels are not available locally, so this score cannot be independently reproduced from the local dataset.

**Experiment log and implementation differences.** The experiment log also contains 60 FedAvg configurations, final runs and ablations. Ablations were not used for hyperparameter selection. The earlier harness differs slightly from the final implementation: the frozen settings score 0.926 in the earlier harness and 0.932 in the final implementation. These results should therefore not be treated as directly interchangeable.

To regenerate the tables and figure based on the reconstructed experiment log (matplotlib is needed only for the figure):

```bash
python submission/experiments.py --replay-search
```
The focused 12-configuration search is documented separately in `notebook/federated_motion_12configs.ipynb` and can be reproduced by running the notebook with the specified dependencies and seeds.

**Dependencies:** Python 3.12, PyTorch 2.6.0, NumPy 2.2.6 ([requirements.txt](requirements.txt)); matplotlib 3.9.4 for the figure. Results reproduced exactly on a second run on the same machine. Another PyTorch version or platform, including Kaggle, may give slightly different numbers.

## Limitations

**Variability.**

- Seeds change only initialization, minibatch order and stochastic rounding. The data split and client schedule are fixed.
- Validation has only four people, and our accuracy ranges from 0.833 to 1.000 across them.
- Validation was used to choose among many configurations, so 0.932 is probably optimistic.

**Which clients benefit or suffer** (global model accuracy per person, mean of 3 seeds; details in [results/per_client.csv](results/per_client.csv)):

- Every one of the 17 training and 4 validation people does at least as well with ours as with tuned full-allowance FedAvg.
- Client 14 gains almost nothing (0.742 against 0.739) and is the worst served. It took part in 12 rounds, so rare participation does not explain this.
- Client 28 (0.844) and validation person 6 (0.833) are also well below average.
- Phone tiers are served similarly: low 0.951, medium 0.939, high 0.955.

**Failure modes** ([results/per_class_validation.csv](results/per_class_validation.csv)):

- Walking upstairs is the weakest activity (0.785), followed by walking downstairs (0.885).
- The supplied FedAvg never predicts sitting correctly (0.000).
- Accuracy does not rise smoothly from round to round.
- Phones only receive the 7-bit model, but accuracy and predictions come from the server's full-precision model. On-device accuracy was not measured.
- The learning-rate schedule assumes the number of rounds is known in advance.
- Error feedback keeps state on each phone, which would be lost or become stale if a phone left or was rarely selected.

**Privacy.** We make **no privacy guarantee**. Raw records stay on the simulated phone, but model updates and record counts are sent to the server and may leak information. Quantization and stochastic rounding are not differential privacy, and there is no secure aggregation.

## Integrity

**Source implementations.** The message meter and tracker are the course starter's, unmodified. The baselines use the starter's FedAvg classes. The quantization codec and error feedback were written for this project, following the methods below. Adam and SGD come from PyTorch.

**References.**

1. McMahan et al. (2017). *Communication-Efficient Learning of Deep Networks from Decentralized Data.* AISTATS. (FedAvg)
2. Hsu, Qi and Brown (2019). *Measuring the Effects of Non-Identical Data Distribution for Federated Visual Classification.* arXiv:1909.06335. (server momentum)
3. Alistarh et al. (2017). *QSGD: Communication-Efficient SGD via Gradient Quantization and Encoding.* NeurIPS. (stochastic quantization)
4. Seide et al. (2014). *1-Bit Stochastic Gradient Descent and its Application to Data-Parallel Distributed Training of Speech DNNs.* Interspeech. (error feedback)
5. Karimireddy et al. (2019). *Error Feedback Fixes SignSGD and other Gradient Compression Schemes.* ICML.
6. Kingma and Ba (2015). *Adam: A Method for Stochastic Optimization.* ICLR.
7. Szegedy et al. (2016). *Rethinking the Inception Architecture for Computer Vision.* CVPR. (label smoothing)
8. Loshchilov and Hutter (2017). *SGDR: Stochastic Gradient Descent with Warm Restarts.* ICLR. (cosine schedule)
9. Reyes-Ortiz et al. (2013). *Human Activity Recognition Using Smartphones.* UCI Machine Learning Repository, https://doi.org/10.24432/C54S4K (CC BY 4.0; data as repackaged by the course).

**Declaration.**

- No label lookup: we did not match held-out examples against public copies of the dataset, and no predictions or labels are embedded in the code.
- No external data, pretrained checkpoints, inference ensembles or state from earlier runs.
- Optimization uses `train.npz` only. `validation.npz` is used for selection and reporting. `test.npz` features are used only for final predictions.

**Individual Contributions.**

This project was completed by a two-member team. To ensure transparency, the contributions of each member are outlined below.

***Member 1 – Thi Minh Anh DO***

Responsible for the main development and execution of the project, including:

- Reviewing the competition requirements and researching relevant federated learning methods.
- Designing the proposed federated learning approach and overall system architecture.
- Implementing the training pipeline, model aggregation strategy, communication-efficient update mechanism, and supporting code.
- Conducting hyperparameter searches, experiments, and ablation studies.
- Evaluating and analysing experimental results.
- Preparing the technical report and maintaining the GitHub repository.
- Preparing and submitting the Kaggle solution.

***Member 2 – Thanh Phu NGUYEN***
Contributed primarily by reviewing the project work and providing feedback on the implementation and report.

The main algorithm design, code implementation, experimental execution, result analysis, and report preparation were carried out by Member 1 – Thi Minh Anh DO.

