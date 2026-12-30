"""Append-only round metrics and checkpoints at or below requested byte caps."""
import csv
import json
from pathlib import Path
import torch

def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)

class RunTracker:
    def __init__(self, output_dir, config, budget_bytes, fractions=(.25, .5, 1.)):
        self.output = Path(output_dir)
        # Avoid silently mixing old runs and new logs/checkpoints.
        if self.output.exists() and any(self.output.iterdir()):
            raise FileExistsError(f'Use a new or empty output directory: {self.output}')
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / 'checkpoints').mkdir()
        fractions = sorted(set(float(f) for f in fractions))
        if not fractions or any(not 0 < f <= 1 for f in fractions):
            raise ValueError('Checkpoint fractions must be in (0,1]')
        self.targets = {f'budget_{i:02d}': {'fraction': f, 'budget_cap_bytes': int(f * budget_bytes)}
                        for i, f in enumerate(fractions, 1)}
        self.pending = set(self.targets)
        self.manifest = {}
        self.previous = None
        self.config = config
        self.rows = []
        atomic_json(self.output / 'config.json', config)

    def _save(self, name, state, metrics, **extra):
        relative = f'checkpoints/{name}.pt'
        record = {'file': relative, 'metrics': dict(metrics), **extra}
        tmp = self.output / (relative + '.tmp')
        torch.save({'model_state_dict': state, 'metrics': dict(metrics),
                    'config': self.config, 'checkpoint': extra}, tmp)
        tmp.replace(self.output / relative)
        self.manifest[name] = record
        atomic_json(self.output / 'checkpoints.json', self.manifest)

    def record_round(self, model, metrics):
        if self.previous and metrics['communication_bytes'] < self.previous[1]['communication_bytes']:
            raise ValueError('Communication must be monotone')
        # When a cap is crossed, save the PREVIOUS completed-round model.
        # The model after crossing would violate that checkpoint's resource cap.
        for name in sorted(self.pending.copy()):
            target = self.targets[name]
            if metrics['communication_bytes'] > target['budget_cap_bytes']:
                if self.previous is None:
                    raise ValueError('Record the initial round-zero model first')
                self._save(name, *self.previous, **target, selection='last_completed_round_at_or_below_cap')
                self.pending.remove(name)
        self.rows.append(dict(metrics))
        with (self.output / 'metrics.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(self.rows[0]))
            writer.writeheader(); writer.writerows(self.rows)
        self.previous = ({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, dict(metrics))

    def finish(self, meter, stop_reason, elapsed_seconds):
        if self.previous is None:
            raise ValueError('No model recorded')
        for name in sorted(self.pending):
            self._save(name, *self.previous, **self.targets[name],
                       selection='last_completed_round_at_or_below_cap')
        self.pending.clear()
        self._save('final', *self.previous, selection='final_completed_round')
        result = {'status': 'completed', 'stop_reason': stop_reason,
                  'elapsed_seconds': elapsed_seconds, 'communication': meter.summary(),
                  'final_metrics': self.previous[1], 'checkpoints': self.manifest}
        atomic_json(self.output / 'summary.json', result)
        return result
