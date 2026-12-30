# Smartphone federated learning starter — current policy

Course: **Federated Learning & Data Privacy**, 13 November 2026–1 February 2027 (Europe/Paris), teams of up to two students. Exact opening/closing times will be announced.

## Run

From the extracted student bundle:

```bash
python -m venv .venv
# Activate the environment using the command appropriate for your OS.
python -m pip install -r pytorch_starter/requirements.txt
python pytorch_starter/train.py --out runs/fedavg_seed101 --seed 101
```

Use a fresh/empty output directory per run. CPU only, one thread. Default FedAvg uses exactly one epoch, regardless of tier. For experiments that use the phone allowance instead, pass `--local-work-mode allowance`; optionally add `--work-fraction 0.5` to use half the allowance. `--work-fraction` applies only in allowance mode. Official evaluation uses seeds 101, 202, 303; one frozen algorithm/configuration applies to all seeds.

## Scenario

Each person is one phone/client. Local data stay conceptually on that phone. The data were collected using smartphones; the simulated phone capacities are synthetic and do not identify the original phone models.

| Fixed resource | Allowance |
|---|---|
| Model | 561→32 ReLU→6; 18,182 float32 parameters |
| Combined protocol traffic | 4 MiB = 4,194,304 bytes across all clients |
| Low-tier local computation | Up to 400 example evaluations per participation; 6 clients |
| Medium-tier local computation | Up to 700 example evaluations per participation; 6 clients |
| High-tier local computation | Up to 1,750 example evaluations per participation; 5 clients |
| Availability | Exactly five clients per round; fixed public schedule |
| Maximum rounds | 40, subject to communication budget |
| Minibatch size | At most 64 |

`../smartphone_scenario.json` fixes the tier assignment and all 40 rounds. Tier assignment and schedule were generated independently of labels and sample counts. They remain identical across training seeds and teams. There is no extra idle/charging probability, client resampling, or student-controlled replacement. The scheduled phones are the eligible participants. Students may reduce work, including opting to do no local training, but participation and the required messages still count.

The global 1,500-step cap and 1–5-local-epoch rule are **replaced** by per-participation example allowances. Reusing an example counts again; partial final epochs/minibatches are allowed. The baseline performs exactly one full local epoch on every participating phone. The low-tier cap is 400 (raised from 350 so all low-tier datasets fit one epoch); medium/high caps remain 700/1,750. No local training credit carries over when a phone is absent. Cumulative examples/steps are logged, but there is no separate campaign-wide compute cap.

These are teaching allowances representing background resource allocation, not measured smartphone limits. All optimizer/backward computation on training examples must be counted, including extra algorithm passes that compute gradients. Read-only simulator diagnostics are excluded. Examples processed are a comparable work proxy for this fixed model, not an energy or FLOP measurement.

## Extension points

| Class | Role |
|---|---|
| `ActivityMLP` | Fixed model |
| `FedAvgClient.fit(received_state, example_budget)` | One-epoch baseline (or optional allowance mode), returning updated weights and work counts |
| `FedAvgServer.aggregate()` | Server aggregation, weighted by dataset size, not repeated examples |
| `TorchMessageCodec` | Serialize/deserialize actual model and auxiliary messages |
| `MessageSizeMeter` | Hard cap; upload/download/client totals and message log |
| `RunTracker` | Round metrics and communication-budget checkpoints |

Modify local optimization, aggregation, or codecs; retain the instructor-owned scenario and accounting. The reference aggregates using each client's number of distinct training records, carried in its metered upload. Higher-tier phones do not receive higher weights simply because they do more epochs. Students may propose alternative aggregation with an explanation.

## Communication accounting

Serialize first, meter the transmitted bytes, then decode for receiver computation. Include tensor metadata, auxiliary states, quantization scales, and sparse indices. Each recipient's download counts separately. The reference uses `torch.save` framing, not parameter count or Python object size. Offline checkpoint files, evaluator diagnostics, fixed scenario control information, and transport-layer framing are excluded.

```python
payload = codec.encode({"model": model.state_dict(), "extra_state": torch.zeros(10)})
received = meter.send(payload, direction="upload", client_id=3, round_id=1)
message = codec.decode(received)
```

In the tested PyTorch version, one full-model five-client round costs 749,090 bytes, so five rounds fit the budget. A compressed approach may fit more, up to round 40. The reference preflights complete rounds, with no partial aggregation. A variable-length codec needs a conservative bound/reservation policy replacing the fixed-size preflight. Every transmitted message must still use the meter; rejected over-budget messages do not count. Pin the same PyTorch version across official runs, since serialization overhead can vary.

## Saved artifacts

| File | Information |
|---|---|
| `config.json` | Algorithm settings, seed, software environment, complete scenario, scenario SHA-256 |
| `messages.jsonl` | Successful messages: client, round, direction, bytes, cumulative bytes, payload hash |
| `client_compute.jsonl` | Each participation: phone tier, allowance, actual examples and local steps |
| `metrics.csv` | Round-zero and completed-round train/validation loss, pooled/client-mean accuracy, bytes, compute totals, selected clients, elapsed time |
| `checkpoints.json` | Intended byte caps, actual consumption, rounds, metrics, checkpoint and prediction paths |
| `checkpoints/budget_01.pt` | Latest completed model within 25% of communication budget |
| `checkpoints/budget_02.pt` | Latest completed model within 50% |
| `checkpoints/budget_03.pt` | Latest completed model within 100% |
| `checkpoints/final.pt` | Final completed-round model |
| `submission_budget_01.csv`, etc. | Test predictions independently generated from each checkpoint |
| `submission.csv` | Final-model Kaggle predictions |
| `summary.json` | Final/remaining byte budget, stop reason, total/per-client compute, final metrics, checkpoint manifest, elapsed time |

Checkpoint selection uses resource consumption, never the best validation score. It uses the last completed model AT OR BELOW a cap, never one trained after crossing it. If no round fits, save the initial model. Checkpoints above achieved consumption may contain identical models. They are evaluation snapshots, not resumable optimizer/RNG snapshots.

Training metrics evaluate the current global model over all training examples. Client-mean accuracy weights each person equally. Diagnostic training/validation evaluation is a privileged read-only simulator operation, outside protocol traffic; it never supplies gradients or data to aggregation. In an actual deployment, distributed metric exchanges would need their own accounting. Test data are inference-only. Runtime includes data loading, training, diagnostics, and artifact export inside `run()`, but excludes Python/PyTorch import time.

## Integrity and testing

The sequential runner is auditable instrumentation, not process/data isolation. It cannot prevent arbitrary student code from bypassing accounting. Official results require instructor-owned reruns, source review, and appropriate isolation. Logs alone are not proof. Public-source test labels must not be recovered or used. Dataset license and attribution are in the parent README.

Run `python -m unittest discover -s pytorch_starter -p 'test_*.py' -v`. Tests cover metered metadata, per-recipient accounting, rejected messages, correct checkpoint weights, tier caps/partial batches, and zero-budget exports. Instructor checkpoint scoring lives in `host/evaluate_pytorch.py`, outside the student bundle.

Current FedAvg reference policy: every participating client runs exactly one local epoch. Tier allowances are ceilings for student algorithms, not epoch targets for the reference. The low-tier allowance is 400 examples so its largest dataset (392 samples) can complete one epoch.
