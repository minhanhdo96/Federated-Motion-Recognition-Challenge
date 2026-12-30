"""QuantFedAvgM-AdamLocal: command-line version of the Kaggle notebook.

    python submission/train.py --seed 101

All settings come from frozen_config.json; only --seed changes between official runs.
The message meter and run tracker are the instructor's, imported unmodified.
"""
import argparse
import hashlib
import io
import json
import math
import platform
import struct
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def _first_dir(candidates, required):
    for c in candidates:
        if all((c / name).exists() for name in required):
            return c
    raise FileNotFoundError(f'None of {[str(c) for c in candidates]} contains {required}')


STARTER = _first_dir([ROOT / 'pytorch_starter', ROOT / 'ref_starter' / 'lab2' / 'src'],
                     ['communication.py', 'tracker.py'])
sys.path.insert(0, str(STARTER))
from communication import MessageSizeMeter  # noqa: E402
from tracker import RunTracker, atomic_json  # noqa: E402

DATA_FILES = ['train.npz', 'validation.npz', 'test.npz', 'smartphone_scenario.json']


def default_data_dir():
    return _first_dir([ROOT, ROOT / 'ref_starter' / 'lab2'], DATA_FILES)


KEYS = ['net.0.weight', 'net.0.bias', 'net.2.weight', 'net.2.bias']
SHAPES = {'net.0.weight': (32, 561), 'net.0.bias': (32,), 'net.2.weight': (6, 32), 'net.2.bias': (6,)}


class ActivityMLP(nn.Module):  # fixed architecture: 561 -> 32 ReLU -> 6
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(561, 32), nn.ReLU(), nn.Linear(32, 6))

    def forward(self, x):
        return self.net(x)


@dataclass
class Config:
    seed: int = 101
    rounds: int = 40
    budget_bytes: int = 4 * 1024 ** 2
    batch_size: int = 32
    local_opt: str = 'adam'          # 'adam' | 'sgd'
    client_lr: float = 0.01
    client_momentum: float = 0.0     # SGD only
    lr_schedule: str = 'cosine'      # 'cosine' | 'constant'
    lr_min_frac: float = 0.03
    label_smoothing: float = 0.1
    local_work: str = 'allowance'    # 'allowance' (full tier cap) | 'epoch' (one local epoch)
    server_lr: float = 1.0
    server_momentum: float = 0.7
    codec: str = 'quant'             # 'quant' | 'torch' (fp32 torch.save, ablation only)
    down_bits: int = 7
    up_bits: int = 3
    stochastic_up: bool = True
    error_feedback: bool = True


def frozen_config(seed):
    return Config(seed=seed, **json.loads((HERE / 'frozen_config.json').read_text()))


def _pack(q, bits):
    if bits == 8:
        return q.astype(np.uint8).tobytes()
    b = (q[:, None].astype(np.uint8) >> np.arange(bits - 1, -1, -1, dtype=np.uint8)) & 1
    return np.packbits(b.reshape(-1)).tobytes()


def _unpack(buf, n, bits):
    a = np.frombuffer(buf, dtype=np.uint8)
    if bits == 8:
        return a[:n].astype(np.int64)
    b = np.unpackbits(a)[: n * bits].reshape(n, bits).astype(np.int64)
    return (b << np.arange(bits - 1, -1, -1)).sum(1)


class QuantCodec:
    """Raw-byte, per-row affine b-bit quantizer.

    Header <magic u8, bits u8, round u16, num_examples u32> (8 bytes), then per tensor in the
    fixed architecture order: float16 (min, step) per row + bit-packed codes. Tensor shapes are
    protocol constants of the fixed architecture. Payload length depends only on `bits`.
    """
    MAGIC = 0xFA

    def encode(self, tensors, bits, round_id=0, num_examples=0, generator=None):
        assert 2 <= bits <= 8
        parts = [struct.pack('<BBHI', self.MAGIC, bits, round_id, num_examples)]
        levels = 2 ** bits - 1
        for k in KEYS:
            t = tensors[k].detach().float()
            rows = t.reshape(t.shape[0], -1) if t.dim() == 2 else t.reshape(1, -1)
            lo16 = rows.min(1, keepdim=True).values.half()
            step16 = ((rows.max(1, keepdim=True).values - lo16.float()) / levels).clamp_min(1e-7).half()
            z = (rows - lo16.float()) / step16.float()
            z = torch.floor(z + torch.rand(z.shape, generator=generator)) if generator is not None else torch.round(z)
            q = z.clamp(0, levels).to(torch.int64)
            parts.append(torch.cat([lo16, step16], 1).numpy().astype('<f2').tobytes())
            parts.append(_pack(q.reshape(-1).numpy(), bits))
        return b''.join(parts)

    def decode(self, payload):
        magic, bits, round_id, num_examples = struct.unpack_from('<BBHI', payload, 0)
        if magic != self.MAGIC:
            raise ValueError('bad payload')
        off, out = 8, {}
        for k in KEYS:
            shape = SHAPES[k]
            r, c = shape if len(shape) == 2 else (1, shape[0])
            meta = np.frombuffer(payload, dtype='<f2', count=2 * r, offset=off).astype(np.float32).reshape(r, 2)
            off += 4 * r
            nbytes = r * c if bits == 8 else math.ceil(r * c * bits / 8)
            q = _unpack(payload[off: off + nbytes], r * c, bits).reshape(r, c)
            off += nbytes
            out[k] = torch.from_numpy((meta[:, :1] + q * meta[:, 1:2]).astype(np.float32)).reshape(shape)
        if off != len(payload):
            raise ValueError('trailing bytes')
        return {'tensors': out, 'round': round_id, 'num_examples': num_examples}


class TorchCodec:
    """Full-precision torch.save codec, used only for the no-compression ablation."""

    def encode(self, tensors, bits=32, round_id=0, num_examples=0, generator=None):
        buf = io.BytesIO()
        torch.save({'model': {k: tensors[k].detach().float().clone() for k in KEYS},
                    'round': round_id, 'num_examples': num_examples}, buf)
        return buf.getvalue()

    def decode(self, payload):
        m = torch.load(io.BytesIO(payload), map_location='cpu', weights_only=True)
        return {'tensors': m['model'], 'round': m['round'], 'num_examples': m['num_examples']}


def load_split(path):
    with np.load(path, allow_pickle=False) as z:
        d = {'x': torch.from_numpy(z['x'].astype(np.float32))}
        if 'y' in z.files:
            d['y'] = torch.from_numpy(z['y'].astype(np.int64))
            d['client_id'] = torch.from_numpy(z['client_id'].astype(np.int64))
        if 'id' in z.files:
            d['id'] = z['id']
    return d


@torch.no_grad()
def evaluate(model, split):
    """Privileged read-only diagnostic (outside protocol traffic, never used for updates)."""
    model.eval()
    logits = model(split['x'])
    correct = logits.argmax(1).eq(split['y'])
    cl = split['client_id']
    return {'loss': nn.functional.cross_entropy(logits, split['y']).item(),
            'accuracy': correct.float().mean().item(),
            'client_mean_accuracy': float(np.mean([correct[cl == c].float().mean().item()
                                                   for c in torch.unique(cl)]))}


@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.cat([model(b).argmax(1) for b in x.split(1024)]).numpy()


class Client:
    def __init__(self, cid, x, y, cfg):
        self.cid, self.x, self.y, self.cfg = int(cid), x, y, cfg
        self.gen = torch.Generator().manual_seed(cfg.seed * 100000 + self.cid)          # minibatch order
        self.qgen = torch.Generator().manual_seed(cfg.seed * 100000 + self.cid + 7777)  # stochastic rounding
        self.residual = None   # error-feedback memory: stays on the phone, never sent

    def fit(self, start, allowance, lr):
        cfg, n = self.cfg, len(self.y)
        model = ActivityMLP()
        model.load_state_dict(start)
        model.train()
        opt = (torch.optim.Adam(model.parameters(), lr=lr) if cfg.local_opt == 'adam'
               else torch.optim.SGD(model.parameters(), lr=lr, momentum=cfg.client_momentum))
        target = allowance if cfg.local_work == 'allowance' else min(n, allowance)
        done = steps = 0
        while done < target:
            for idx in torch.randperm(n, generator=self.gen).split(cfg.batch_size):
                idx = idx[: target - done]
                if not len(idx):
                    break
                opt.zero_grad(set_to_none=True)
                nn.functional.cross_entropy(model(self.x[idx]), self.y[idx],
                                            label_smoothing=cfg.label_smoothing).backward()
                opt.step()
                done += len(idx)
                steps += 1
                if done >= target:
                    break
        new = model.state_dict()
        return {k: new[k].detach() - start[k] for k in KEYS}, steps, done


class Server:
    def __init__(self, cfg, init_state):
        self.cfg = cfg
        self.w = {k: init_state[k].detach().clone() for k in KEYS}
        self.m = {k: torch.zeros_like(v) for k, v in self.w.items()}

    def aggregate(self, updates):
        total = sum(u['num_examples'] for u in updates)
        avg = {k: sum(u['tensors'][k] * (u['num_examples'] / total) for u in updates) for k in KEYS}
        for k in KEYS:
            self.m[k] = self.cfg.server_momentum * self.m[k] + avg[k]
            self.w[k] = self.w[k] + self.cfg.server_lr * self.m[k]
        return self.w


def learning_rate(cfg, round_id, planned_rounds):
    if cfg.lr_schedule != 'cosine':
        return cfg.client_lr
    frac = min(1., (round_id - 1) / max(1, planned_rounds - 1))
    return cfg.client_lr * (cfg.lr_min_frac + (1 - cfg.lr_min_frac) * 0.5 * (1 + math.cos(math.pi * frac)))


def run(cfg, data, out=None, export_test=True):
    """Train one run from scratch. If `out` is given, write all official artifacts there."""
    assert 1 <= cfg.batch_size <= 64 and cfg.rounds <= 40 and cfg.budget_bytes <= 4 * 1024 ** 2
    start_t = time.perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(cfg.seed)
    torch.use_deterministic_algorithms(True)
    train, val = load_split(data / 'train.npz'), load_split(data / 'validation.npz')
    scen_path = data / 'smartphone_scenario.json'
    scen = json.loads(scen_path.read_text())
    scen_hash = hashlib.sha256(scen_path.read_bytes()).hexdigest()
    caps = {'low': 400, 'medium': 700, 'high': 1750}
    for p in scen['profiles'].values():
        assert p['example_budget_per_participation'] == caps[p['tier']]
    client_ids = torch.unique(train['client_id']).tolist()
    assert set(scen['profiles']) == {str(c) for c in client_ids}
    clients = {c: Client(c, train['x'][train['client_id'] == c], train['y'][train['client_id'] == c], cfg)
               for c in client_ids}
    model = ActivityMLP()
    server = Server(cfg, model.state_dict())
    codec = QuantCodec() if cfg.codec == 'quant' else TorchCodec()
    down_bits, up_bits = (cfg.down_bits, cfg.up_bits) if cfg.codec == 'quant' else (32, 32)

    tracker = None
    if out is not None:
        env = {'python': platform.python_version(), 'torch': str(torch.__version__), 'numpy': np.__version__,
               'platform': platform.platform(), 'device': 'cpu'}
        tracker = RunTracker(out, {'algorithm': 'QuantFedAvgM-AdamLocal', **asdict(cfg), 'environment': env,
                                   'checkpoint_fractions': [.25, .5, 1.], 'scenario': scen,
                                   'scenario_sha256': scen_hash}, cfg.budget_bytes, (.25, .5, 1.))
    meter = MessageSizeMeter(cfg.budget_bytes, (out / 'messages.jsonl') if out else None)
    compute_log = (out / 'client_compute.jsonl') if out else None
    if compute_log:
        compute_log.write_text('')
    per_client = {str(c): {'participations': 0, 'examples_processed': 0, 'local_steps': 0} for c in client_ids}
    tot_steps = tot_ex = 0

    # Exact preflight: payload length is value-independent for both codecs.
    down_size = len(codec.encode(server.w, down_bits, round_id=1))
    up_size = len(codec.encode(server.w, up_bits, round_id=1, num_examples=1))
    round_bytes = 5 * (down_size + up_size)
    planned = min(cfg.rounds, cfg.budget_bytes // round_bytes)

    def record(r, sel):
        if tracker is None:
            return
        row = {'round': r, 'communication_bytes': meter.total_bytes,
               'upload_bytes': meter.by_direction['upload'], 'download_bytes': meter.by_direction['download'],
               'message_count': meter.message_count, 'local_steps': tot_steps, 'examples_processed': tot_ex,
               'selected_clients': json.dumps([int(c) for c in sel])}
        for name, split in (('train', train), ('validation', val)):
            row.update({f'{name}_{k}': v for k, v in evaluate(model, split).items()})
        row['elapsed_seconds'] = time.perf_counter() - start_t
        tracker.record_round(model, row)

    record(0, [])
    stop_reason, done_rounds = 'max_rounds', 0
    for r in range(1, cfg.rounds + 1):
        sel = scen['schedule'][(r - 1) % len(scen['schedule'])]
        if not meter.can_afford(round_bytes):
            stop_reason = 'communication_budget'
            break
        download = codec.encode(server.w, down_bits, round_id=r)
        updates = []
        for c in sel:
            msg = codec.decode(meter.send(download, direction='download', client_id=c, round_id=r))
            cl = clients[c]
            prof = scen['profiles'][str(c)]
            allowance = prof['example_budget_per_participation']
            # The client derives its learning rate from the round number it received.
            delta, steps, ex = cl.fit(msg['tensors'], allowance, learning_rate(cfg, msg['round'], planned))
            if ex > allowance:
                raise RuntimeError('Client exceeded example allowance')
            per_client[str(c)]['participations'] += 1
            per_client[str(c)]['examples_processed'] += ex
            per_client[str(c)]['local_steps'] += steps
            tot_steps += steps
            tot_ex += ex
            if compute_log:
                with compute_log.open('a') as f:
                    f.write(json.dumps({'round': r, 'client_id': c, 'tier': prof['tier'], 'allowance': allowance,
                                        'examples_processed': ex, 'local_steps': steps}) + '\n')
            if cfg.error_feedback and cl.residual is not None:
                delta = {k: delta[k] + cl.residual[k] for k in KEYS}
            upload = codec.encode(delta, up_bits, round_id=msg['round'], num_examples=len(cl.y),
                                  generator=cl.qgen if (cfg.stochastic_up and cfg.codec == 'quant') else None)
            if len(upload) != up_size:
                raise RuntimeError('codec length changed; preflight invalid')
            if cfg.error_feedback:
                sent = codec.decode(upload)['tensors']
                cl.residual = {k: delta[k] - sent[k] for k in KEYS}
            updates.append(codec.decode(meter.send(upload, direction='upload', client_id=c, round_id=r)))
        model.load_state_dict(server.aggregate(updates))
        done_rounds = r
        record(r, sel)

    res = {'rounds': done_rounds, 'bytes': meter.total_bytes, 'stop_reason': stop_reason,
           'download_message_bytes': down_size, 'upload_message_bytes': up_size,
           'local_steps': tot_steps, 'examples_processed': tot_ex,
           'train_acc': evaluate(model, train)['accuracy'], 'val_acc': evaluate(model, val)['accuracy'],
           'seconds': time.perf_counter() - start_t, 'model': model}
    if tracker is not None:
        result = tracker.finish(meter, stop_reason, time.perf_counter() - start_t)
        if export_test:
            test = load_split(data / 'test.npz')  # inference only
            for name, ck in result['checkpoints'].items():
                saved = torch.load(out / ck['file'], map_location='cpu', weights_only=True)
                m = ActivityMLP()
                m.load_state_dict(saved['model_state_dict'])
                fname = f'submission_{name}.csv'
                np.savetxt(out / fname, np.c_[test['id'], predict(m, test['x'])], fmt='%d', delimiter=',',
                           header='id,activity', comments='')
                ck['submission_file'] = fname
            (out / 'submission.csv').write_bytes((out / 'submission_final.csv').read_bytes())
        result['per_client_compute'] = per_client
        result['scenario_sha256'] = scen_hash
        result['elapsed_seconds'] = time.perf_counter() - start_t
        atomic_json(out / 'checkpoints.json', result['checkpoints'])
        atomic_json(out / 'summary.json', result)
    return res


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--data', type=Path, default=None, help='folder with the competition files')
    parser.add_argument('--out', type=Path, default=None, help='empty output folder (default: runs/ours_seed<seed>)')
    args = parser.parse_args()
    out = args.out or ROOT / 'runs' / f'ours_seed{args.seed}'
    res = run(frozen_config(args.seed), args.data or default_data_dir(), out=out)
    del res['model']
    print(json.dumps({'out': str(out), **res}, indent=2))


if __name__ == '__main__':
    main()
