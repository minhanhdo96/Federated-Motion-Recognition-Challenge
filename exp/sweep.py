import itertools
import sys
from dataclasses import replace
from fl_core import Cfg, run

base = Cfg(label_smoothing=0.1, server_momentum=0.5)
A = dict(local_opt='adam', client_lr=0.01)
B = dict(A, server_momentum=0.7, down_bits=7, up_bits=3)
grids = {
    'combo': [B, dict(B, lr_min_frac=0.03), dict(B, batch_size=16), dict(B, lr_min_frac=0.03, batch_size=16),
              dict(B, label_smoothing=0.2), dict(B, down_bits=8, up_bits=4)],
    'a_lr': [dict(A, client_lr=v) for v in (0.005, 0.02, 0.03)],
    'a_lrmin': [dict(A, lr_min_frac=v) for v in (0.0, 0.03, 0.3)],
    'a_smom': [dict(A, server_momentum=m, server_lr=s) for m, s in ((0.0, 1.0), (0.3, 1.0), (0.7, 1.0), (0.5, 0.7))],
    'a_ls': [dict(A, label_smoothing=v) for v in (0.0, 0.2)],
    'a_bs': [dict(A, batch_size=v) for v in (16, 64)],
    'a_bits': [dict(A, down_bits=d, up_bits=u) for d, u in ((6, 3), (7, 3), (8, 3), (8, 8))],
    'a_wd': [dict(A, weight_decay=v) for v in (1e-4, 1e-3)],
    'a_ep': [dict(A, max_epochs=v) for v in (2.0, 3.0)],
    'base': [dict()],
    'adam': [dict(local_opt='adam', client_lr=v) for v in (1e-3, 3e-3, 1e-2)],
    'prox': [dict(prox_mu=v) for v in (0.01, 0.1)],
    'wd': [dict(weight_decay=v) for v in (1e-4, 1e-3)],
    'ep': [dict(max_epochs=v) for v in (1.0, 2.0, 3.0)],
    'lrmin': [dict(lr_min_frac=v) for v in (0.0, 0.03, 0.3)],
    'bits2': [dict(down_bits=6, up_bits=3), dict(down_bits=7, up_bits=3), dict(down_bits=7, up_bits=4)],
    'lr': [dict(client_lr=v) for v in (0.02, 0.05, 0.1, 0.2)],
    'mom': [dict(client_momentum=v) for v in (0.0, 0.5, 0.9)],
    'bs': [dict(batch_size=v) for v in (16, 32, 64)],
    'smom': [dict(server_momentum=m, server_lr=s) for m, s in ((0.0, 1.0), (0.5, 1.0), (0.7, 0.5), (0.9, 0.3))],
    'bits': [dict(down_bits=d, up_bits=u) for d, u in ((8, 8), (8, 4), (8, 3), (6, 4), (6, 3), (8, 2))],
    'ls': [dict(label_smoothing=v) for v in (0.0, 0.1)],
    'decay': [dict(lr_decay=v) for v in ('none', 'cosine')],
}
which = sys.argv[1:] or list(grids)
for g in which:
    for over in grids[g]:
        cfg = replace(base, **over)
        accs = []
        for s in (101, 202, 303):
            r, _ = run(replace(cfg, seed=s))
            accs.append(r['val_acc'])
        print(g, over, 'rounds', r['rounds'], 'bytes', r['bytes'],
              'val', [round(a, 4) for a in accs], 'mean', round(sum(accs) / 3, 4), flush=True)
