"""Experiment harness: quantized FedAvgM with full-allowance local training.

Mirrors the official runner (schedule, allowances, MessageSizeMeter, full-round
preflight). Used to pick the frozen configuration; validation is diagnostics only.
"""
import json
import math
import struct
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

DATA = Path(__file__).resolve().parents[1] / 'ref_starter' / 'lab2'
sys.path.insert(0, str(DATA / 'src'))
from communication import MessageSizeMeter  # noqa: E402  (instructor-owned meter)


class ActivityMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(561, 32), nn.ReLU(), nn.Linear(32, 6))

    def forward(self, x):
        return self.net(x)


KEYS = ['net.0.weight', 'net.0.bias', 'net.2.weight', 'net.2.bias']
SHAPES = {'net.0.weight': (32, 561), 'net.0.bias': (32,), 'net.2.weight': (6, 32), 'net.2.bias': (6,)}


@dataclass
class Cfg:
    seed: int = 101
    rounds: int = 40
    batch_size: int = 32
    client_lr: float = 0.05
    client_momentum: float = 0.9
    weight_decay: float = 0.0
    label_smoothing: float = 0.0
    work_fraction: float = 1.0
    lr_decay: str = 'cosine'      # 'none' | 'cosine'
    lr_min_frac: float = 0.1
    server_lr: float = 1.0
    server_momentum: float = 0.0
    down_bits: int = 8
    up_bits: int = 4
    error_feedback: bool = True
    stochastic_up: bool = True
    budget_bytes: int = 4 * 1024 ** 2
    local_opt: str = 'sgd'        # 'sgd' | 'adam'
    prox_mu: float = 0.0
    max_epochs: float = 0.0       # 0 = use full allowance; else cap local work at this many epochs
    nova: bool = False            # normalize each delta by its step count (FedNova-style)


# ---------------- codec: per-row affine b-bit quantization, raw bytes ----------------
def _pack(q: np.ndarray, bits: int) -> bytes:
    if bits == 8:
        return q.astype(np.uint8).tobytes()
    b = ((q[:, None].astype(np.uint8) >> np.arange(bits - 1, -1, -1, dtype=np.uint8)) & 1)
    return np.packbits(b.reshape(-1)).tobytes()


def _unpack(buf: bytes, n: int, bits: int) -> np.ndarray:
    a = np.frombuffer(buf, dtype=np.uint8)
    if bits == 8:
        return a[:n].astype(np.int64)
    b = np.unpackbits(a)[: n * bits].reshape(n, bits).astype(np.int64)
    return (b << np.arange(bits - 1, -1, -1)).sum(1)


class QuantCodec:
    """Header: magic(1) bits(1) round(2) num_examples(4). Then per tensor (fixed
    order/shapes of the fixed architecture): per-row float16 (min, step), packed codes."""

    def encode(self, tensors: dict, bits: int, round_id: int = 0, num_examples: int = 0,
               generator: torch.Generator | None = None):
        out = [struct.pack('<BBHI', 0xFA, bits, round_id, num_examples)]
        decoded = {}
        levels = 2 ** bits - 1
        for k in KEYS:
            t = tensors[k].detach().float()
            rows = t.reshape(t.shape[0], -1) if t.dim() == 2 else t.reshape(1, -1)
            lo = rows.min(1, keepdim=True).values
            hi = rows.max(1, keepdim=True).values
            lo16 = lo.half(); step16 = ((hi - lo) / levels).clamp_min(1e-8).half()
            lo_, step_ = lo16.float(), step16.float()
            z = (rows - lo_) / step_
            if generator is not None:
                z = torch.floor(z + torch.rand(z.shape, generator=generator))
            else:
                z = torch.round(z)
            q = z.clamp(0, levels).to(torch.int64)
            out.append(torch.cat([lo16, step16], 1).numpy().astype('<f2').tobytes())
            out.append(_pack(q.reshape(-1).numpy(), bits))
            decoded[k] = (lo_ + q.float() * step_).reshape(SHAPES[k])
        return b''.join(out), decoded

    def decode(self, payload: bytes):
        magic, bits, round_id, num_examples = struct.unpack_from('<BBHI', payload, 0)
        assert magic == 0xFA
        off = 8; res = {}
        for k in KEYS:
            shape = SHAPES[k]
            r = shape[0] if len(shape) == 2 else 1
            c = shape[1] if len(shape) == 2 else shape[0]
            meta = np.frombuffer(payload, dtype='<f2', count=2 * r, offset=off).astype(np.float32).reshape(r, 2)
            off += 4 * r
            nbytes = r * c if bits == 8 else math.ceil(r * c * bits / 8)
            q = _unpack(payload[off: off + nbytes], r * c, bits).reshape(r, c)
            off += nbytes
            res[k] = torch.from_numpy((meta[:, :1] + q * meta[:, 1:2]).astype(np.float32)).reshape(shape)
        assert off == len(payload)
        return {'tensors': res, 'bits': bits, 'round': round_id, 'num_examples': num_examples}


def load_split(name):
    with np.load(DATA / f'{name}.npz', allow_pickle=False) as z:
        d = {'x': torch.from_numpy(z['x'].astype(np.float32))}
        if 'y' in z.files:
            d['y'] = torch.from_numpy(z['y'].astype(np.int64))
            d['client_id'] = torch.from_numpy(z['client_id'].astype(np.int64))
        else:
            d['id'] = z['id']
    return d


@torch.no_grad()
def accuracy(model, split):
    model.eval()
    return model(split['x']).argmax(1).eq(split['y']).float().mean().item()


class Client:
    def __init__(self, cid, x, y, cfg):
        self.cid, self.x, self.y, self.cfg = cid, x, y, cfg
        self.gen = torch.Generator().manual_seed(cfg.seed * 100000 + cid)
        self.qgen = torch.Generator().manual_seed(cfg.seed * 100000 + cid + 7777)
        self.residual = None  # error-feedback memory, stays on the phone

    def fit(self, start_state, allowance, lr):
        cfg = self.cfg
        model = ActivityMLP(); model.load_state_dict(start_state); model.train()
        if cfg.local_opt == 'adam':
            opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=cfg.weight_decay)
        else:
            opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=cfg.client_momentum,
                                  weight_decay=cfg.weight_decay)
        anchor = [start_state[k].clone() for k in KEYS]
        n = len(self.y)
        target = int(allowance * cfg.work_fraction)
        if cfg.max_epochs > 0:
            target = min(target, int(cfg.max_epochs * n))
        done, steps = 0, 0
        while done < target:
            for idx in torch.randperm(n, generator=self.gen).split(cfg.batch_size):
                idx = idx[: target - done]
                if not len(idx):
                    break
                opt.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(model(self.x[idx]), self.y[idx],
                                                   label_smoothing=cfg.label_smoothing)
                if cfg.prox_mu > 0:
                    loss = loss + 0.5 * cfg.prox_mu * sum(((p - a) ** 2).sum() for p, a in zip(model.parameters(), anchor))
                loss.backward(); opt.step()
                done += len(idx); steps += 1
                if done >= target:
                    break
        new = model.state_dict()
        delta = {k: new[k].detach() - start_state[k] for k in KEYS}
        return delta, steps, done


def run(cfg: Cfg, verbose=False, test=None):
    torch.manual_seed(cfg.seed); torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train, val = load_split('train'), load_split('validation')
    scen = json.loads((DATA / 'smartphone_scenario.json').read_text())
    clients = {}
    for c in torch.unique(train['client_id']).tolist():
        m = train['client_id'] == c
        clients[c] = Client(c, train['x'][m], train['y'][m], cfg)
    model = ActivityMLP()
    w = {k: v.detach().clone() for k, v in model.state_dict().items()}
    mom = {k: torch.zeros_like(v) for k, v in w.items()}
    codec = QuantCodec(); meter = MessageSizeMeter(cfg.budget_bytes)
    # sizes are value-independent for this codec -> exact preflight
    down_size = len(codec.encode(w, cfg.down_bits)[0])
    up_size = len(codec.encode(w, cfg.up_bits)[0])
    round_bytes = 5 * (down_size + up_size)
    hist = []
    for r in range(1, cfg.rounds + 1):
        if not meter.can_afford(round_bytes):
            break
        sel = scen['schedule'][(r - 1) % len(scen['schedule'])]
        if cfg.lr_decay == 'cosine':
            planned = min(cfg.rounds, cfg.budget_bytes // round_bytes)
            frac = (r - 1) / max(1, planned - 1)
            lr = cfg.client_lr * (cfg.lr_min_frac + (1 - cfg.lr_min_frac) * 0.5 * (1 + math.cos(math.pi * frac)))
        else:
            lr = cfg.client_lr
        payload, _ = codec.encode(w, cfg.down_bits, round_id=r)
        ups = []
        for c in sel:
            msg = codec.decode(meter.send(payload, direction='download', client_id=c, round_id=r))
            start = msg['tensors']
            cl = clients[c]
            allowance = scen['profiles'][str(c)]['example_budget_per_participation']
            delta, steps, ex = cl.fit(start, allowance, lr)
            assert ex <= allowance
            if cfg.error_feedback and cl.residual is not None:
                delta = {k: delta[k] + cl.residual[k] for k in KEYS}
            up, sent = codec.encode(delta, cfg.up_bits, round_id=r, num_examples=len(cl.y),
                                    generator=cl.qgen if cfg.stochastic_up else None)
            if cfg.error_feedback:
                cl.residual = {k: delta[k] - sent[k] for k in KEYS}
            assert len(up) == up_size
            ups.append(codec.decode(meter.send(up, direction='upload', client_id=c, round_id=r)))
        tot = sum(u['num_examples'] for u in ups)
        avg = {k: sum(u['tensors'][k] * (u['num_examples'] / tot) for u in ups) for k in KEYS}
        for k in KEYS:
            mom[k] = cfg.server_momentum * mom[k] + avg[k]
            w[k] = w[k] + cfg.server_lr * mom[k]
        model.load_state_dict(w)
        if verbose:
            hist.append((r, meter.total_bytes, accuracy(model, train), accuracy(model, val)))
            print(hist[-1])
    model.load_state_dict(w)
    res = {'rounds': r if not meter.can_afford(round_bytes) or r == cfg.rounds else r,
           'bytes': meter.total_bytes, 'round_bytes': round_bytes,
           'train_acc': accuracy(model, train), 'val_acc': accuracy(model, val)}
    if test is not None:
        model.eval()
        with torch.no_grad():
            res['pred'] = model(test['x']).argmax(1).numpy()
    return res, model


if __name__ == '__main__':
    print(run(Cfg(), verbose=True)[0])
