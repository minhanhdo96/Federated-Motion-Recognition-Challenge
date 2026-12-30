"""CPU FedAvg starter: python train.py [--data ..] [--out run_seed0]

Student extension points: FedAvgClient.fit(), FedAvgServer.aggregate(), and
TorchMessageCodec.encode/decode(). Keep runner scheduling/accounting instructor-owned.
"""
import argparse
import hashlib
from dataclasses import dataclass, asdict
from datetime import datetime
import json
from pathlib import Path
import platform
import sys
import time
import numpy as np
import torch
from torch import nn
from communication import MessageSizeMeter, TorchMessageCodec
from tracker import RunTracker, atomic_json

class ActivityMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(561, 32), nn.ReLU(), nn.Linear(32, 6))

    def forward(self, x):
        return self.net(x)

@dataclass
class Config:
    seed: int = 0
    rounds: int = 40
    clients_per_round: int = 5
    batch_size: int = 64
    local_work_mode: str = 'step'
    local_steps: int = 1
    aggregate: str = 'sample'
    work_fraction: float = 1.0
    lr: float = .03
    budget_bytes: int = 4 * 1024**2
    threads: int = 1

class FedAvgClient:
    def __init__(self, client_id, x, y, config):
        self.client_id = int(client_id)
        self.x, self.y, self.config = x, y, config
        self.generator = torch.Generator().manual_seed(config.seed * 100000 + self.client_id)

    def batches(self, example_budget):
        """Yield the index batches this participation trains on.

        'step': exactly local_steps gradient steps of batch_size examples each.
        A client holding fewer than batch_size examples draws its batch WITH
        replacement, so every client takes the same number of equally sized
        steps however little data it has. 'allowance': whole shuffled epochs up
        to work_fraction of the phone allowance, with a partial final batch.
        """
        n, config = len(self.y), self.config
        if config.local_work_mode == 'step':
            for _ in range(config.local_steps):
                yield (torch.randperm(n, generator=self.generator)[:config.batch_size]
                       if n >= config.batch_size
                       else torch.randint(n, (config.batch_size,), generator=self.generator))
            return
        target, done = int(example_budget * config.work_fraction), 0
        while done < target:
            for indices in torch.randperm(n, generator=self.generator).split(config.batch_size):
                indices = indices[:target - done]
                if not len(indices): break
                done += len(indices)
                yield indices

    def fit(self, received_state, example_budget):
        """Train one participation. Every repeated example counts again."""
        if not isinstance(example_budget, int) or example_budget < 0:
            raise ValueError('example_budget must be a nonnegative integer')
        model = ActivityMLP()
        model.load_state_dict(received_state)
        model.train()
        optimizer = torch.optim.SGD(model.parameters(), lr=self.config.lr)
        steps = examples = 0
        for indices in self.batches(example_budget):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(self.x[indices]), self.y[indices])
            loss.backward()
            optimizer.step()
            steps += 1; examples += len(indices)
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, steps, examples

class FedAvgServer:
    def __init__(self, mode='sample'):
        self.mode = mode

    def aggregate(self, updates):
        """'sample': weight by num_examples, from metered uploads. 'uniform': 1/K each."""
        weights = [1. if self.mode == 'uniform' else m['num_examples'] for m in updates]
        total = sum(weights)
        return {key: sum(m['model'][key] * (w / total) for m, w in zip(updates, weights))
                for key in updates[0]['model']}

@torch.no_grad()
def evaluate(model, split):
    """Read-only simulator diagnostics; never used for gradient updates.

    This privileged evaluator is outside the training communication budget.
    Real distributed metric aggregation would need its own metered messages.
    """
    model.eval()
    loss = 0.; predictions = []
    for x, y in zip(split['x'].split(1024), split['y'].split(1024)):
        logits = model(x)
        loss += nn.functional.cross_entropy(logits, y, reduction='sum').item()
        predictions.append(logits.argmax(1))
    correct = torch.cat(predictions).eq(split['y'])
    clients = split['client_id']
    return {'loss': loss / len(correct), 'accuracy': correct.float().mean().item(),
            'client_mean_accuracy': float(np.mean([correct[clients == c].float().mean().item()
                                                   for c in torch.unique(clients)]))}

@torch.no_grad()
def tier_losses(model, split, tier_of):
    """Mean over the clients of each tier of that client's own local loss.

    Unweighted across clients, so a large client does not speak for its tier.
    Another privileged diagnostic: outside the communication budget, and no
    client or server could assemble it without extra metered messages.
    """
    model.eval()
    clients = split['client_id']
    per_client = {}
    for c in torch.unique(clients).tolist():
        mask = clients == c
        per_client[int(c)] = nn.functional.cross_entropy(
            model(split['x'][mask]), split['y'][mask]).item()
    return {f'{t}_tier_loss': float(np.mean([v for c, v in per_client.items()
                                             if tier_of[str(c)] == t]))
            for t in ('low', 'medium', 'high')}

def load_split(path):
    with np.load(path, allow_pickle=False) as z:
        return {'x': torch.from_numpy(z['x'].astype(np.float32)),
                'y': torch.from_numpy(z['y'].astype(np.int64)),
                'client_id': torch.from_numpy(z['client_id'].astype(np.int64))}

@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.cat([model(batch).argmax(1) for batch in x.split(1024)]).numpy()

def run(data, out, config, fractions=(.25, .5, 1.), train_file='train.npz'):
    if (not 1 <= config.batch_size <= 64
        or config.local_work_mode not in ('step', 'allowance') or config.local_steps < 1
        or config.aggregate not in ('sample', 'uniform')
        or not 0 < config.work_fraction <= 1 or config.lr <= 0 or config.threads < 1
        or config.clients_per_round != 5):
        raise ValueError('Invalid smartphone config: rounds<=40, batch<=64, work_fraction in (0,1], budget<=4 MiB, five clients')
    start = time.perf_counter()
    torch.set_num_threads(config.threads)
    torch.manual_seed(config.seed)
    torch.use_deterministic_algorithms(True)
    train = load_split(data / train_file); validation = load_split(data / 'validation.npz')
    client_ids = torch.unique(train['client_id']).tolist()
    if config.clients_per_round > len(client_ids): raise ValueError('Too few clients')
    clients = {}
    for client_id in client_ids:
        mask = train['client_id'] == client_id
        clients[client_id] = FedAvgClient(client_id, train['x'][mask], train['y'][mask], config)
    model = ActivityMLP(); server = FedAvgServer(config.aggregate); codec = TorchMessageCodec()
    scenario_path = data / 'smartphone_scenario.json'
    scenario = json.loads(scenario_path.read_text())
    scenario_hash = hashlib.sha256(scenario_path.read_bytes()).hexdigest()
    if set(scenario['profiles']) != {str(c) for c in client_ids}:
        raise ValueError('Scenario must cover every training client exactly')
    if not scenario['schedule']: raise ValueError('Empty schedule')
    tier_of = {k: v['tier'] for k, v in scenario['profiles'].items()}
    for row in scenario['schedule']:
        if len(row) != 5 or len(set(row)) != 5 or not set(row) <= set(client_ids):
            raise ValueError('Invalid five-client schedule')
    caps = {'low': 400, 'medium': 700, 'high': 1750}
    for profile in scenario['profiles'].values():
        if profile['example_budget_per_participation'] != caps[profile['tier']]:
            raise ValueError('Invalid phone allowance')
    environment = {'python': platform.python_version(), 'torch': str(torch.__version__),
                   'numpy': np.__version__, 'platform': platform.platform(), 'device': 'cpu'}
    tracker = RunTracker(out, {'algorithm': 'FedAvg', **asdict(config), 'environment': environment,
                              'checkpoint_fractions': list(fractions), 'train_file': train_file, 'scenario': scenario, 'scenario_sha256': scenario_hash}, config.budget_bytes, fractions)
    meter = MessageSizeMeter(config.budget_bytes, out / 'messages.jsonl')
    compute_log = out / 'client_compute.jsonl'
    compute_log.write_text('')
    per_client = {str(c): {'participations': 0, 'examples_processed': 0, 'local_steps': 0} for c in client_ids}
    total_steps = total_examples = 0

    def record(round_id, selected):
        row = {'round': round_id, 'communication_bytes': meter.total_bytes,
               'upload_bytes': meter.by_direction['upload'], 'download_bytes': meter.by_direction['download'],
               'message_count': meter.message_count, 'local_steps': total_steps,
               'examples_processed': total_examples, 'elapsed_seconds': time.perf_counter() - start,
               'selected_clients': json.dumps([int(c) for c in selected])}
        for name, split in [('train', train), ('validation', validation)]:
            row.update({f'{name}_{k}': v for k, v in evaluate(model, split).items()})
        row.update(tier_losses(model, train, tier_of))
        row['elapsed_seconds'] = time.perf_counter() - start
        tracker.record_round(model, row)

    record(0, [])
    stop_reason = 'max_rounds'
    for round_id in range(1, config.rounds + 1):
        # The published schedule is 40 rounds long; past that it repeats from the
        # start, so --rounds beyond len(schedule) cycles instead of running out.
        selected = scenario['schedule'][(round_id - 1) % len(scenario['schedule'])]
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        download = codec.encode({'model': state})
        # Exact for this fixed-shape codec: tensor values do not change wire length.
        # A variable-length codec needs a conservative bound or a reservation protocol.
        upload_sizes = [len(codec.encode({'model': state, 'num_examples': len(clients[c].y)})) for c in selected]
        round_bytes = len(download) * len(selected) + sum(upload_sizes)
        if not meter.can_afford(round_bytes):
            stop_reason = 'communication_budget'; break
        updates = []
        for client_id, expected_size in zip(selected, upload_sizes):
            received = codec.decode(meter.send(download, direction='download', client_id=client_id, round_id=round_id))
            profile = scenario['profiles'][str(client_id)]
            allowance = profile['example_budget_per_participation']
            updated, steps, examples = clients[client_id].fit(received['model'], allowance)
            # step mode is a fixed number of gradient steps, so only allowance
            # mode is held to the tier cap.
            if examples < 0 or (config.local_work_mode == 'allowance' and examples > allowance):
                raise RuntimeError('Client exceeded example allowance')
            stats = per_client[str(client_id)]
            stats['participations'] += 1; stats['examples_processed'] += examples; stats['local_steps'] += steps
            with compute_log.open('a') as f:
                f.write(json.dumps({'round': round_id, 'client_id': client_id, 'tier': profile['tier'],
                    'allowance': allowance, 'examples_processed': examples, 'local_steps': steps}) + '\n')
            total_steps += steps; total_examples += examples
            upload = codec.encode({'model': updated, 'num_examples': len(clients[client_id].y)})
            if len(upload) != expected_size:
                raise RuntimeError('Codec length changed: replace fixed-size round preflight before using this codec')
            updates.append(codec.decode(meter.send(upload, direction='upload', client_id=client_id, round_id=round_id)))
        model.load_state_dict(server.aggregate(updates))
        record(round_id, selected)
    result = tracker.finish(meter, stop_reason, time.perf_counter() - start)
    # Generate independent predictions at EVERY saved communication checkpoint.
    # Test labels never enter this program; export cannot change the trained models.
    with np.load(data / 'test.npz', allow_pickle=False) as test:
        x_test = torch.from_numpy(test['x'].astype(np.float32)); test_ids = test['id']
    for name, checkpoint in result['checkpoints'].items():
        saved = torch.load(out / checkpoint['file'], map_location='cpu', weights_only=True)
        model.load_state_dict(saved['model_state_dict'])
        prediction_file = f'submission_{name}.csv'
        np.savetxt(out / prediction_file, np.c_[test_ids, predict(model, x_test)],
                   fmt='%d', delimiter=',', header='id,activity', comments='')
        checkpoint['submission_file'] = prediction_file
    (out / 'submission.csv').write_bytes((out / 'submission_final.csv').read_bytes())
    result['per_client_compute'] = per_client
    result['scenario_sha256'] = scenario_hash
    result['elapsed_seconds'] = time.perf_counter() - start
    atomic_json(out / 'checkpoints.json', result['checkpoints'])
    atomic_json(out / 'summary.json', result)
    print(json.dumps({'out': str(out), 'stop_reason': stop_reason,
                      # Rounds actually completed, which is below config.rounds
                      # whenever the communication budget runs out first.
                      'total_rounds': result['final_metrics']['round'],
                      'seconds': result['elapsed_seconds'], 'bytes': meter.total_bytes,
                      # MiB, not MB: the 4 MiB budget is 4 * 1024**2 bytes.
                      'mib': round(meter.total_bytes / 1024**2, 3),
                      'mib_budget': round(config.budget_bytes / 1024**2, 3),
                      'train_accuracy': result['final_metrics']['train_accuracy'],
                      'validation_accuracy': result['final_metrics']['validation_accuracy']}, indent=2))
    return result

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--train', default='train.npz',
                        help='training split inside --data; may be written --train_0.1')
    parser.add_argument('--out', default=None,
                        help='label for this run; results go to outputs/<label>-<timestamp>/ '
                             '(default label: run)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--rounds', type=int, default=50)
    parser.add_argument('--budget-bytes', type=int, default=36 * 1024**2)
    parser.add_argument('--local-work-mode', choices=['step', 'allowance'], default='allowance')
    parser.add_argument('--local-steps', type=int, default=1,
                        help="gradient steps per participation in 'step' mode")
    parser.add_argument('--work-fraction', type=float, default=1.0)
    parser.add_argument('--aggregate', choices=['sample', 'uniform'], default='sample')

    argv = []
    for token in sys.argv[1:]:
        if token.startswith('--train_'):
            argv += ['--train', token[2:] if token.endswith('.npz') else token[2:] + '.npz']
        else:
            argv.append(token)
    args = parser.parse_args(argv)

    label = Path(args.out).name if args.out else 'run'
    stamp = datetime.now().strftime('%H%M%S-%f')[:-3]  # to the millisecond
    out = Path(__file__).resolve().parents[1] / 'outputs' / f'{label}-{stamp}'
    run(args.data, out, train_file=args.train, config=Config(seed=args.seed, rounds=args.rounds,
        budget_bytes=args.budget_bytes, local_work_mode=args.local_work_mode, local_steps=args.local_steps,
        work_fraction=args.work_fraction,
        aggregate=args.aggregate))
