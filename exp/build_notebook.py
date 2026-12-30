"""Builds notebook/federated_motion_qfedavgm.ipynb from the cell sources below."""
import json
from pathlib import Path

cells = []


def md(s):
    cells.append({'cell_type': 'markdown', 'id': f'cell-{len(cells)}', 'metadata': {},
                  'source': s.strip('\n').splitlines(True)})


def code(s):
    cells.append({'cell_type': 'code', 'id': f'cell-{len(cells)}', 'metadata': {}, 'execution_count': None,
                  'outputs': [], 'source': s.strip('\n').splitlines(True)})


md(r'''
# Federated Motion Recognition: Quantized FedAvgM with Adaptive Local Training

**Algorithm (one frozen configuration, training seed 101):**

1. **Full-allowance local training with Adam.** Each phone uses its full tier allowance (400 / 700 / 1,750 example evaluations), with batch size 32, a fresh Adam state per participation, and label smoothing 0.1. The client learning rate follows a cosine schedule over the planned rounds (0.01 decaying to 3%). The current round number travels inside the metered download header.
2. **Communication-efficient codec (raw bytes, no `torch.save` framing).**
   *Download:* the global model is quantized per row to **7 bits** (float16 min/step per row).
   *Upload:* the client's **model delta** is quantized per row to **3 bits** with stochastic rounding and **client-side error feedback** (the residual stays on the phone and is never transmitted).
   One five-client round costs 115,325 bytes (16,078 B per download, 6,987 B per upload) instead of 749,090, so **36 rounds** fit in 4 MiB instead of 5.
3. **Server momentum (FedAvgM, β = 0.7).** Deltas are weighted by each client's number of distinct records (carried in the metered upload header). The server keeps a full-precision global model.

All messages go through `MessageSizeMeter.send()`, and receivers compute only from decoded payloads. The full round is preflighted, and the codec length is value-independent, so the preflight is exact. Validation is used only for read-only diagnostics, and test data only for final inference.
''')

code(r'''
# ---------------- configuration ----------------
SEED = 101                 # leaderboard rule: always 101
RUN_ABLATION = False       # True -> FedAvg vs ours + ablations on seeds 101/202/303 (validation only, ~1-2 min)

import glob, hashlib, io, json, math, os, platform, struct, sys, time
from dataclasses import dataclass, asdict, replace
from pathlib import Path
import numpy as np
import torch
from torch import nn

def find_data_dir():
    cands = [os.environ.get('FMR_DATA', '')] + glob.glob('/kaggle/input/**/train.npz', recursive=True) \
            + glob.glob('./**/train.npz', recursive=True)
    for c in cands:
        if not c: continue
        p = Path(c); p = p if p.is_dir() else p.parent
        if (p / 'train.npz').exists() and (p / 'test.npz').exists() and (p / 'smartphone_scenario.json').exists():
            return p
    raise FileNotFoundError('Competition data (train.npz, test.npz, smartphone_scenario.json) not found')

DATA = find_data_dir()
OUT_ROOT = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('.')
print('data:', DATA, '| torch', torch.__version__, '| numpy', np.__version__)
''')

md(r'''
## Instructor-owned accounting

The notebook imports `communication.py` and `tracker.py` from the competition's `pytorch_starter/` folder when it is attached. If it can't find them, it falls back to verbatim copies of the reference meter and tracker.
''')

code(r'''
starter = [Path(p).parent for p in glob.glob(str(DATA) + '/**/communication.py', recursive=True)
           if (Path(p).parent / 'tracker.py').exists()]
if starter:
    sys.path.insert(0, str(starter[0]))
    from communication import MessageSizeMeter, BudgetExceeded
    from tracker import RunTracker, atomic_json
    print('Using instructor meter/tracker from', starter[0])
else:
    print('pytorch_starter not found: using inline copies of the reference meter/tracker')
    import csv

    class BudgetExceeded(RuntimeError):
        pass

    class MessageSizeMeter:
        def __init__(self, budget_bytes: int, log_path=None):
            if not isinstance(budget_bytes, int) or budget_bytes < 0:
                raise ValueError('budget_bytes must be a nonnegative integer')
            self.budget_bytes = budget_bytes; self.total_bytes = 0
            self.by_direction = {'upload': 0, 'download': 0}; self.by_client = {}
            self.message_count = 0; self.rejected_messages = 0
            self.log_path = Path(log_path) if log_path else None
            if self.log_path:
                self.log_path.parent.mkdir(parents=True, exist_ok=True); self.log_path.write_text('')
        @property
        def remaining_bytes(self): return self.budget_bytes - self.total_bytes
        def can_afford(self, nbytes: int):
            if not isinstance(nbytes, int) or nbytes < 0: raise ValueError('nbytes must be a nonnegative integer')
            return nbytes <= self.remaining_bytes
        def send(self, payload: bytes, *, direction: str, client_id: int, round_id: int) -> bytes:
            if direction not in self.by_direction: raise ValueError('direction must be upload or download')
            if not isinstance(payload, bytes): raise TypeError('Serialize first: payload must be bytes')
            if not self.can_afford(len(payload)):
                self.rejected_messages += 1
                raise BudgetExceeded(f'{len(payload)} bytes requested; {self.remaining_bytes} remain')
            self.total_bytes += len(payload); self.by_direction[direction] += len(payload)
            key = str(client_id); self.by_client[key] = self.by_client.get(key, 0) + len(payload)
            self.message_count += 1
            event = {'message_id': self.message_count, 'round': round_id, 'client_id': int(client_id),
                     'direction': direction, 'bytes': len(payload), 'cumulative_bytes': self.total_bytes,
                     'sha256': hashlib.sha256(payload).hexdigest()}
            if self.log_path:
                with self.log_path.open('a') as f: f.write(json.dumps(event) + '\n')
            return payload
        def summary(self):
            return {'budget_bytes': self.budget_bytes, 'total_bytes': self.total_bytes,
                    'remaining_bytes': self.remaining_bytes,
                    'budget_utilization': self.total_bytes / self.budget_bytes if self.budget_bytes else 0.,
                    'upload_bytes': self.by_direction['upload'], 'download_bytes': self.by_direction['download'],
                    'message_count': self.message_count, 'rejected_messages': self.rejected_messages,
                    'bytes_by_client': dict(self.by_client)}

    def atomic_json(path, value):
        path = Path(path); tmp = path.with_suffix(path.suffix + '.tmp')
        tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n'); tmp.replace(path)

    class RunTracker:
        def __init__(self, output_dir, config, budget_bytes, fractions=(.25, .5, 1.)):
            self.output = Path(output_dir)
            if self.output.exists() and any(self.output.iterdir()):
                raise FileExistsError(f'Use a new or empty output directory: {self.output}')
            self.output.mkdir(parents=True, exist_ok=True); (self.output / 'checkpoints').mkdir()
            fractions = sorted(set(float(f) for f in fractions))
            self.targets = {f'budget_{i:02d}': {'fraction': f, 'budget_cap_bytes': int(f * budget_bytes)}
                            for i, f in enumerate(fractions, 1)}
            self.pending = set(self.targets); self.manifest = {}; self.previous = None
            self.config = config; self.rows = []
            atomic_json(self.output / 'config.json', config)
        def _save(self, name, state, metrics, **extra):
            relative = f'checkpoints/{name}.pt'
            record = {'file': relative, 'metrics': dict(metrics), **extra}
            tmp = self.output / (relative + '.tmp')
            torch.save({'model_state_dict': state, 'metrics': dict(metrics), 'config': self.config,
                        'checkpoint': extra}, tmp)
            tmp.replace(self.output / relative); self.manifest[name] = record
            atomic_json(self.output / 'checkpoints.json', self.manifest)
        def record_round(self, model, metrics):
            if self.previous and metrics['communication_bytes'] < self.previous[1]['communication_bytes']:
                raise ValueError('Communication must be monotone')
            for name in sorted(self.pending.copy()):
                target = self.targets[name]
                if metrics['communication_bytes'] > target['budget_cap_bytes']:
                    self._save(name, *self.previous, **target, selection='last_completed_round_at_or_below_cap')
                    self.pending.remove(name)
            self.rows.append(dict(metrics))
            with (self.output / 'metrics.csv').open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(self.rows[0])); writer.writeheader(); writer.writerows(self.rows)
            self.previous = ({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, dict(metrics))
        def finish(self, meter, stop_reason, elapsed_seconds):
            for name in sorted(self.pending):
                self._save(name, *self.previous, **self.targets[name], selection='last_completed_round_at_or_below_cap')
            self.pending.clear()
            self._save('final', *self.previous, selection='final_completed_round')
            result = {'status': 'completed', 'stop_reason': stop_reason, 'elapsed_seconds': elapsed_seconds,
                      'communication': meter.summary(), 'final_metrics': self.previous[1], 'checkpoints': self.manifest}
            atomic_json(self.output / 'summary.json', result)
            return result
''')

md('## Model, configuration, and codecs')

code(r'''
class ActivityMLP(nn.Module):          # fixed architecture: 561 -> 32 ReLU -> 6
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(561, 32), nn.ReLU(), nn.Linear(32, 6))
    def forward(self, x):
        return self.net(x)

KEYS = ['net.0.weight', 'net.0.bias', 'net.2.weight', 'net.2.bias']
SHAPES = {'net.0.weight': (32, 561), 'net.0.bias': (32,), 'net.2.weight': (6, 32), 'net.2.bias': (6,)}

@dataclass
class Config:
    seed: int = 101
    rounds: int = 40                 # hard maximum; budget stops earlier
    budget_bytes: int = 4 * 1024 ** 2
    batch_size: int = 32             # <= 64
    local_opt: str = 'adam'          # 'adam' | 'sgd'
    client_lr: float = 0.01
    client_momentum: float = 0.0     # SGD only
    lr_schedule: str = 'cosine'      # 'cosine' | 'constant'
    lr_min_frac: float = 0.03
    label_smoothing: float = 0.1
    local_work: str = 'allowance'    # 'allowance' (full tier cap) | 'epoch' (exactly one local epoch)
    server_lr: float = 1.0
    server_momentum: float = 0.7
    codec: str = 'quant'             # 'quant' (ours) | 'torch' (reference fp32 torch.save)
    down_bits: int = 7
    up_bits: int = 3
    stochastic_up: bool = True
    error_feedback: bool = True

FINAL = Config(seed=SEED)
FEDAVG_REFERENCE = Config(seed=SEED, batch_size=64, local_opt='sgd', client_lr=0.03, lr_schedule='constant',
                          label_smoothing=0.0, local_work='epoch', server_momentum=0.0, codec='torch',
                          stochastic_up=False, error_feedback=False)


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
    """Raw-byte, per-row affine b-bit quantizer. Everything the receiver needs is in the payload:
    header <magic u8, bits u8, round u16, num_examples u32>, then per tensor in the fixed
    architecture order: float16 (min, step) per row + bit-packed codes. Tensor shapes are those of
    the fixed instructor architecture (a protocol constant), so they are not re-sent.
    Payload length depends only on `bits`, never on tensor values -> exact round preflight."""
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
        if magic != self.MAGIC: raise ValueError('bad payload')
        off, out = 8, {}
        for k in KEYS:
            shape = SHAPES[k]
            r, c = (shape if len(shape) == 2 else (1, shape[0]))
            meta = np.frombuffer(payload, dtype='<f2', count=2 * r, offset=off).astype(np.float32).reshape(r, 2)
            off += 4 * r
            nbytes = r * c if bits == 8 else math.ceil(r * c * bits / 8)
            q = _unpack(payload[off: off + nbytes], r * c, bits).reshape(r, c)
            off += nbytes
            out[k] = torch.from_numpy((meta[:, :1] + q * meta[:, 1:2]).astype(np.float32)).reshape(shape)
        if off != len(payload): raise ValueError('trailing bytes')
        return {'tensors': out, 'round': round_id, 'num_examples': num_examples}


class TorchCodec:
    """Reference full-precision torch.save codec (used only for the FedAvg comparison)."""
    def encode(self, tensors, bits=32, round_id=0, num_examples=0, generator=None):
        buf = io.BytesIO()
        torch.save({'model': {k: tensors[k].detach().float().clone() for k in KEYS},
                    'round': round_id, 'num_examples': num_examples}, buf)
        return buf.getvalue()
    def decode(self, payload):
        m = torch.load(io.BytesIO(payload), map_location='cpu', weights_only=True)
        return {'tensors': m['model'], 'round': m['round'], 'num_examples': m['num_examples']}
''')

md('## Client, server, and runner')

code(r'''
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
            'client_mean_accuracy': float(np.mean([correct[cl == c].float().mean().item() for c in torch.unique(cl)]))}

@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.cat([model(b).argmax(1) for b in x.split(1024)]).numpy()


class Client:
    def __init__(self, cid, x, y, cfg):
        self.cid, self.x, self.y, self.cfg = int(cid), x, y, cfg
        self.gen = torch.Generator().manual_seed(cfg.seed * 100000 + self.cid)          # minibatch order
        self.qgen = torch.Generator().manual_seed(cfg.seed * 100000 + self.cid + 7777)  # stochastic rounding
        self.residual = None   # error-feedback memory: persists on the phone within a run, never sent

    def fit(self, start, allowance, lr):
        cfg, n = self.cfg, len(self.y)
        model = ActivityMLP(); model.load_state_dict(start); model.train()
        opt = (torch.optim.Adam(model.parameters(), lr=lr) if cfg.local_opt == 'adam'
               else torch.optim.SGD(model.parameters(), lr=lr, momentum=cfg.client_momentum))
        target = allowance if cfg.local_work == 'allowance' else min(n, allowance)
        done = steps = 0
        while done < target:
            for idx in torch.randperm(n, generator=self.gen).split(cfg.batch_size):
                idx = idx[: target - done]          # partial final minibatch allowed
                if not len(idx): break
                opt.zero_grad(set_to_none=True)
                nn.functional.cross_entropy(model(self.x[idx]), self.y[idx],
                                            label_smoothing=cfg.label_smoothing).backward()
                opt.step()
                done += len(idx); steps += 1        # every (repeated) example evaluation counts
                if done >= target: break
        new = model.state_dict()
        return {k: new[k].detach() - start[k] for k in KEYS}, steps, done


class Server:
    def __init__(self, cfg, init_state):
        self.cfg = cfg
        self.w = {k: init_state[k].detach().clone() for k in KEYS}   # full-precision global model
        self.m = {k: torch.zeros_like(v) for k, v in self.w.items()}
    def aggregate(self, updates):
        total = sum(u['num_examples'] for u in updates)            # distinct records, from metered uploads
        avg = {k: sum(u['tensors'][k] * (u['num_examples'] / total) for u in updates) for k in KEYS}
        for k in KEYS:
            self.m[k] = self.cfg.server_momentum * self.m[k] + avg[k]
            self.w[k] = self.w[k] + self.cfg.server_lr * self.m[k]
        return self.w


def run(cfg, out=None, verbose=True):
    """Train one run from scratch. If `out` is given, write all official artifacts there."""
    assert 1 <= cfg.batch_size <= 64 and cfg.rounds <= 40 and cfg.budget_bytes <= 4 * 1024 ** 2
    start_t = time.perf_counter()
    torch.set_num_threads(1); torch.manual_seed(cfg.seed); torch.use_deterministic_algorithms(True)
    train, val = load_split(DATA / 'train.npz'), load_split(DATA / 'validation.npz')
    scen_path = DATA / 'smartphone_scenario.json'
    scen = json.loads(scen_path.read_text()); scen_hash = hashlib.sha256(scen_path.read_bytes()).hexdigest()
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
    if compute_log: compute_log.write_text('')
    per_client = {str(c): {'participations': 0, 'examples_processed': 0, 'local_steps': 0} for c in client_ids}
    tot_steps = tot_ex = 0

    # Exact preflight: payload length is value-independent for both codecs.
    probe = server.w
    down_size = len(codec.encode(probe, down_bits, round_id=1))
    up_size = len(codec.encode(probe, up_bits, round_id=1, num_examples=1))
    round_bytes = 5 * (down_size + up_size)          # five scheduled clients: one download + one upload each
    planned = min(cfg.rounds, cfg.budget_bytes // round_bytes)
    if verbose:
        print(f'download {down_size} B, upload {up_size} B, round {round_bytes} B -> {planned} rounds planned')

    def record(r, sel):
        if tracker is None: return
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
        if not meter.can_afford(round_bytes):       # complete rounds only, no partial aggregation
            stop_reason = 'communication_budget'; break
        if cfg.lr_schedule == 'cosine':
            frac = (r - 1) / max(1, planned - 1)
            lr = cfg.client_lr * (cfg.lr_min_frac + (1 - cfg.lr_min_frac) * 0.5 * (1 + math.cos(math.pi * min(1., frac))))
        else:
            lr = cfg.client_lr
        download = codec.encode(server.w, down_bits, round_id=r)   # one payload, metered once per recipient
        updates = []
        for c in sel:
            msg = codec.decode(meter.send(download, direction='download', client_id=c, round_id=r))
            cl = clients[c]
            prof = scen['profiles'][str(c)]; allowance = prof['example_budget_per_participation']
            delta, steps, ex = cl.fit(msg['tensors'], allowance, lr)
            if ex > allowance: raise RuntimeError('Client exceeded example allowance')
            per_client[str(c)]['participations'] += 1
            per_client[str(c)]['examples_processed'] += ex; per_client[str(c)]['local_steps'] += steps
            tot_steps += steps; tot_ex += ex
            if compute_log:
                with compute_log.open('a') as f:
                    f.write(json.dumps({'round': r, 'client_id': c, 'tier': prof['tier'], 'allowance': allowance,
                                        'examples_processed': ex, 'local_steps': steps}) + '\n')
            if cfg.error_feedback and cl.residual is not None:
                delta = {k: delta[k] + cl.residual[k] for k in KEYS}
            upload = codec.encode(delta, up_bits, round_id=r, num_examples=len(cl.y),
                                  generator=cl.qgen if (cfg.stochastic_up and cfg.codec == 'quant') else None)
            if len(upload) != up_size: raise RuntimeError('codec length changed; preflight invalid')
            if cfg.error_feedback:   # what the server will actually decode, computed locally on the phone
                sent = codec.decode(upload)['tensors']
                cl.residual = {k: delta[k] - sent[k] for k in KEYS}
            updates.append(codec.decode(meter.send(upload, direction='upload', client_id=c, round_id=r)))
        model.load_state_dict(server.aggregate(updates))
        done_rounds = r
        record(r, sel)
        if verbose and (r % 5 == 0 or r == planned):
            print(f'round {r:2d} | bytes {meter.total_bytes:9d} | val acc {evaluate(model, val)["accuracy"]:.4f}')

    res = {'rounds': done_rounds, 'bytes': meter.total_bytes, 'stop_reason': stop_reason,
           'train_acc': evaluate(model, train)['accuracy'], 'val_acc': evaluate(model, val)['accuracy']}
    if tracker is not None:
        result = tracker.finish(meter, stop_reason, time.perf_counter() - start_t)
        test = load_split(DATA / 'test.npz')           # inference only
        for name, ck in result['checkpoints'].items():
            saved = torch.load(out / ck['file'], map_location='cpu', weights_only=True)
            m = ActivityMLP(); m.load_state_dict(saved['model_state_dict'])
            fname = f'submission_{name}.csv'
            np.savetxt(out / fname, np.c_[test['id'], predict(m, test['x'])], fmt='%d', delimiter=',',
                       header='id,activity', comments='')
            ck['submission_file'] = fname
        (out / 'submission.csv').write_bytes((out / 'submission_final.csv').read_bytes())
        result['per_client_compute'] = per_client; result['scenario_sha256'] = scen_hash
        result['elapsed_seconds'] = time.perf_counter() - start_t
        atomic_json(out / 'checkpoints.json', result['checkpoints']); atomic_json(out / 'summary.json', result)
    return res
''')

md('## Train the frozen configuration (seed 101) and write the submission')

code(r'''
import shutil
run_dir = OUT_ROOT / f'runs/qfedavgm_seed{SEED}'
if run_dir.exists(): shutil.rmtree(run_dir)       # fresh output directory per run
print(json.dumps(asdict(FINAL), indent=1))
res = run(FINAL, out=run_dir)
print(json.dumps(res, indent=1))

# Kaggle picks up /kaggle/working/submission.csv
shutil.copy(run_dir / 'submission.csv', OUT_ROOT / 'submission.csv')
sub = np.genfromtxt(OUT_ROOT / 'submission.csv', delimiter=',', names=True, dtype=int)
assert len(sub) == 2947 and set(np.unique(sub['activity'])) <= set(range(6))
print('submission.csv written:', len(sub), 'rows; class counts', np.bincount(sub['activity'], minlength=6))
''')

code(r'''
# Budget checkpoints (25% / 50% / 100%) with actual consumption
ck = json.loads((run_dir / 'checkpoints.json').read_text())
for name, c in ck.items():
    m = c['metrics']
    print(f"{name:10s} cap={c.get('budget_cap_bytes', '-')!s:>8} actual={m['communication_bytes']:>8} "
          f"round={m['round']:>2} val_acc={m['validation_accuracy']:.4f}")
''')

md(r'''
## Fair comparison and ablation (optional, validation only)

All runs use the same architecture, allowances, schedule, 4 MiB budget, and seeds 101/202/303. Set `RUN_ABLATION = True` in the first cell to run them.
''')

code(r'''
if RUN_ABLATION:
    variants = {
        'FedAvg reference (fp32, 1 epoch, SGD)': FEDAVG_REFERENCE,
        'Ours (frozen)': FINAL,
        '- no compression (fp32 torch codec)': replace(FINAL, codec='torch', stochastic_up=False, error_feedback=False),
        '- 8/8-bit codec (fewer rounds)': replace(FINAL, down_bits=8, up_bits=8),
        '- no error feedback': replace(FINAL, error_feedback=False),
        '- no server momentum': replace(FINAL, server_momentum=0.0),
        '- SGD(m=0.9, lr=0.05) instead of Adam': replace(FINAL, local_opt='sgd', client_lr=0.05, client_momentum=0.9),
        '- one local epoch instead of full allowance': replace(FINAL, local_work='epoch'),
        '- no label smoothing': replace(FINAL, label_smoothing=0.0),
    }
    print(f'{"variant":45s} rounds  bytes      val@101 val@202 val@303  mean')
    for name, cfg in variants.items():
        rs = [run(replace(cfg, seed=s), verbose=False) for s in (101, 202, 303)]
        accs = [r['val_acc'] for r in rs]
        print(f'{name:45s} {rs[0]["rounds"]:>6} {rs[0]["bytes"]:>9}  ' + '  '.join(f'{a:.4f}' for a in accs)
              + f'  {np.mean(accs):.4f}')
''')

nb = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                   'language_info': {'name': 'python'}},
      'nbformat': 4, 'nbformat_minor': 5}
out = Path(__file__).resolve().parents[1] / 'notebook' / 'federated_motion_qfedavgm.ipynb'
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1))
print('wrote', out)
