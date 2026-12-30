"""Controlled comparison, ablation and per-client analysis for the report.

    python submission/experiments.py                  # FedAvg tuning, comparison, ablation
    python submission/experiments.py --replay-search  # also re-run exp/sweep.py into the experiment log

Only train.npz and validation.npz are used for every number produced here.
"""
import argparse
import csv
import importlib.util
import itertools
import json
import sys
import tempfile
import time
from dataclasses import asdict, replace

import numpy as np
import torch

import train as ours

# The supplied starter's train.py shares its file name with ours, so load it under another name.
_spec = importlib.util.spec_from_file_location('starter_train', ours.STARTER / 'train.py')
starter = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = starter
_spec.loader.exec_module(starter)
from communication import MessageSizeMeter, TorchMessageCodec  # noqa: E402

SEEDS = (101, 202, 303)
RESULTS = ours.HERE / 'results'
LR_GRID = (0.01, 0.02, 0.03, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0)
BATCH_GRID = (16, 32, 64)
WORK_GRID = ('epoch', 'allowance')
SUPPLIED = {'lr': 0.03, 'batch_size': 64, 'work': 'epoch'}


def fedavg(data, seed, lr, batch_size, work, curve=False):
    """The supplied FedAvg client, server, codec and round preflight.

    'epoch' gives each client exactly one local epoch (the README's reference policy);
    'allowance' uses the full phone-tier cap.
    """
    start = time.perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    train, val = ours.load_split(data / 'train.npz'), ours.load_split(data / 'validation.npz')
    scen = json.loads((data / 'smartphone_scenario.json').read_text())
    cfg = starter.Config(seed=seed, batch_size=batch_size, lr=lr, local_work_mode='allowance')
    clients = {c: starter.FedAvgClient(c, train['x'][train['client_id'] == c], train['y'][train['client_id'] == c], cfg)
               for c in torch.unique(train['client_id']).tolist()}
    model, server, codec = starter.ActivityMLP(), starter.FedAvgServer('sample'), TorchMessageCodec()
    meter = MessageSizeMeter(4 * 1024 ** 2)
    steps_total = examples_total = rounds = 0
    history = [(0, 0, ours.evaluate(model, val)['accuracy'])] if curve else []
    for r in range(1, 41):
        selected = scen['schedule'][r - 1]
        state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        download = codec.encode({'model': state})
        round_bytes = len(download) * len(selected) + sum(
            len(codec.encode({'model': state, 'num_examples': len(clients[c].y)})) for c in selected)
        if not meter.can_afford(round_bytes):
            break
        updates = []
        for c in selected:
            received = codec.decode(meter.send(download, direction='download', client_id=c, round_id=r))
            cap = scen['profiles'][str(c)]['example_budget_per_participation']
            budget = cap if work == 'allowance' else min(cap, len(clients[c].y))
            updated, steps, examples = clients[c].fit(received['model'], budget)
            assert examples <= cap
            steps_total += steps
            examples_total += examples
            upload = codec.encode({'model': updated, 'num_examples': len(clients[c].y)})
            updates.append(codec.decode(meter.send(upload, direction='upload', client_id=c, round_id=r)))
        model.load_state_dict(server.aggregate(updates))
        rounds = r
        if curve:
            history.append((r, meter.total_bytes, ours.evaluate(model, val)['accuracy']))
    val_metrics = ours.evaluate(model, val)
    return {'seed': seed, 'val_acc': val_metrics['accuracy'], 'val_client_mean': val_metrics['client_mean_accuracy'],
            'train_acc': ours.evaluate(model, train)['accuracy'], 'rounds': rounds, 'bytes': meter.total_bytes,
            'local_steps': steps_total, 'examples_processed': examples_total,
            'seconds': time.perf_counter() - start, 'model': model, 'curve': history}


def our_run(data, cfg):
    res = ours.run(cfg, data)
    res['seed'] = cfg.seed
    res['val_client_mean'] = ours.evaluate(res['model'], ours.load_split(data / 'validation.npz'))['client_mean_accuracy']
    return res


def describe(params):
    return '; '.join(f'{k}={v}' for k, v in params.items())


def log_row(config_id, algorithm, params, res, notes):
    return {'configuration_id': config_id, 'algorithm': algorithm, 'configuration': describe(params),
            'seed': res['seed'], 'validation_accuracy': round(res['val_acc'], 6), 'bytes': res['bytes'],
            'examples_processed': res.get('examples_processed', ''), 'notes': notes}


def write_csv(name, rows):
    with (RESULTS / name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarise(name, runs):
    acc = [r['val_acc'] for r in runs]
    row = {'method': name, **{f'val_{r["seed"]}': round(r['val_acc'], 4) for r in runs},
           'val_mean': round(float(np.mean(acc)), 4), 'val_std': round(float(np.std(acc, ddof=1)), 4),
           'val_client_mean': round(float(np.mean([r['val_client_mean'] for r in runs])), 4),
           'train_mean': round(float(np.mean([r['train_acc'] for r in runs])), 4),
           'rounds': runs[0]['rounds'], 'bytes': runs[0]['bytes'], 'local_steps': runs[0]['local_steps'],
           'examples_processed': runs[0]['examples_processed'],
           'seconds_per_seed': round(float(np.mean([r['seconds'] for r in runs])), 2)}
    print(json.dumps(row))
    return row


def breakdown(data, methods):
    """Per-person and per-activity accuracy of the final models, averaged over seeds."""
    scen = json.loads((data / 'smartphone_scenario.json').read_text())
    splits = {s: ours.load_split(data / f'{s}.npz') for s in ('train', 'validation')}
    participations = {}
    rounds_run = max(r['rounds'] for r in methods['ours'])
    for selected in scen['schedule'][:rounds_run]:
        for c in selected:
            participations[c] = participations.get(c, 0) + 1
    people, classes = [], []
    for split_name, split in splits.items():
        preds = {m: [ours.predict(r['model'], split['x']) for r in runs] for m, runs in methods.items()}
        y, cid = split['y'].numpy(), split['client_id'].numpy()
        for c in np.unique(cid):
            mask = cid == c
            row = {'split': split_name, 'client_id': int(c),
                   'tier': scen['profiles'].get(str(c), {}).get('tier', ''), 'records': int(mask.sum()),
                   'participations_ours': participations.get(int(c), '') if split_name == 'train' else ''}
            row.update({m: round(float(np.mean([(p[mask] == y[mask]).mean() for p in ps])), 4)
                        for m, ps in preds.items()})
            people.append(row)
        if split_name == 'validation':
            for label, activity in enumerate(['walking', 'upstairs', 'downstairs', 'sitting', 'standing', 'lying']):
                mask = y == label
                classes.append({'activity': activity, 'records': int(mask.sum()),
                                **{m: round(float(np.mean([(p[mask] == y[mask]).mean() for p in ps])), 4)
                                   for m, ps in preds.items()}})
    write_csv('per_client.csv', people)
    write_csv('per_class_validation.csv', classes)


def message_accounting(data):
    codec = ours.QuantCodec()
    state = ours.ActivityMLP().state_dict()
    rows = sum(s[0] if len(s) == 2 else 1 for s in ours.SHAPES.values())
    cfg = ours.frozen_config(101)
    out = {'header_bytes_per_message': 8, 'row_scale_bytes_per_message': 4 * rows, 'quantized_rows': rows,
           'download_message_bytes': len(codec.encode(state, cfg.down_bits)),
           'upload_message_bytes': len(codec.encode(state, cfg.up_bits))}
    out['round_bytes'] = 5 * (out['download_message_bytes'] + out['upload_message_bytes'])
    out['auxiliary_bytes_per_round'] = 10 * (8 + 4 * rows)
    out['client_residual_bytes_not_sent'] = 4 * sum(v.numel() for v in state.values())
    scen = json.loads((data / 'smartphone_scenario.json').read_text())
    torch_codec = TorchMessageCodec()
    clone = {k: v.detach().clone() for k, v in state.items()}
    out['fedavg_round_bytes'] = 5 * (len(torch_codec.encode({'model': clone}))
                                     + len(torch_codec.encode({'model': clone, 'num_examples': 300})))
    assert len(scen['schedule'][0]) == 5
    (RESULTS / 'message_accounting.json').write_text(json.dumps(out, indent=2) + '\n')


def plot(data, fed_curves):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib not installed: figure skipped')
        return
    series = dict(fed_curves)
    ours_curves = []
    for seed in SEEDS:
        with tempfile.TemporaryDirectory() as tmp:
            out = ours.Path(tmp) / 'run'
            ours.run(ours.frozen_config(seed), data, out=out, export_test=False)
            with (out / 'metrics.csv').open() as f:
                ours_curves.append([(int(r['round']), int(r['communication_bytes']), float(r['validation_accuracy']))
                                    for r in csv.DictReader(f)])
    series = {'QuantFedAvgM-AdamLocal (ours)': ours_curves, **series}
    plt.figure(figsize=(7, 4.2))
    for name, curves in series.items():
        x = [p[1] / 1024 ** 2 for p in curves[0]]
        y = np.array([[p[2] for p in c] for c in curves])
        line, = plt.plot(x, y.mean(0), marker='o', markersize=3, label=name)
        plt.fill_between(x, y.min(0), y.max(0), alpha=.2, color=line.get_color())
    plt.xlabel('Total communication (MiB)')
    plt.ylabel('Validation accuracy')
    plt.title('Mean of seeds 101/202/303 (band = min to max)')
    plt.grid(alpha=.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / 'accuracy_vs_bytes.png', dpi=160)


def replay_search():
    """Re-run every distinct configuration listed in exp/sweep.py (the tuning script for our method)."""
    exp = ours.ROOT / 'exp'
    sys.path.insert(0, str(exp))
    import fl_core
    namespace = {}
    exec((exp / 'sweep.py').read_text().split('which = sys.argv')[0], namespace)
    seen, rows = set(), []
    for group, overrides in namespace['grids'].items():
        for over in overrides:
            cfg = replace(namespace['base'], **over)
            key = tuple(sorted(asdict(cfg).items()))
            if key in seen:
                continue
            seen.add(key)
            unused = {'seed', 'rounds', 'budget_bytes', 'nova'} | ({'client_momentum'} if cfg.local_opt == 'adam' else set())
            params = {k: v for k, v in asdict(cfg).items() if k not in unused}
            for seed in SEEDS:
                res, _ = fl_core.run(replace(cfg, seed=seed))
                res['seed'] = seed
                rows.append(log_row(f'search-{len(seen):02d}', 'QuantFedAvgM (tuning)', params, res,
                                    f'replayed from exp/sweep.py group {group}; tuning harness exp/fl_core.py '
                                    'differs slightly from the final code'))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--data', type=ours.Path, default=None)
    parser.add_argument('--replay-search', action='store_true')
    args = parser.parse_args()
    data = args.data or ours.default_data_dir()
    RESULTS.mkdir(exist_ok=True)
    log = []

    print('== FedAvg tuning ==')
    grid = []
    for i, (lr, bs, work) in enumerate(itertools.product(LR_GRID, BATCH_GRID, WORK_GRID), 1):
        params = {'lr': lr, 'batch_size': bs, 'work': work}
        runs = [fedavg(data, s, **params) for s in SEEDS]
        note = 'supplied reference settings' if params == SUPPLIED else 'FedAvg tuning'
        log += [log_row(f'fedavg-{i:02d}', 'FedAvg', params, r, note) for r in runs]
        grid.append((float(np.mean([r['val_acc'] for r in runs])), params))
    best = {w: max((g for g in grid if g[1]['work'] == w), key=lambda g: g[0])[1] for w in WORK_GRID}
    tuned = max(grid, key=lambda g: g[0])[1]
    print(f'{len(grid)} configurations; best overall: {tuned}')

    print('== Controlled comparison ==')
    variants = {'fedavg_supplied': SUPPLIED, 'fedavg_tuned_epoch': best['epoch'],
                'fedavg_tuned_allowance': best['allowance']}
    methods = {name: [fedavg(data, s, **p) for s in SEEDS] for name, p in variants.items()}
    methods['ours'] = [our_run(data, ours.frozen_config(s)) for s in SEEDS]
    comparison = [summarise(name, runs) for name, runs in methods.items()]
    for row in comparison:
        row['settings'] = describe(variants[row['method']]) if row['method'] in variants else 'frozen_config.json'
    write_csv('comparison.csv', comparison)
    for seed, res in zip(SEEDS, methods['ours']):
        params = {k: v for k, v in asdict(ours.frozen_config(seed)).items() if k != 'seed'}
        log.append(log_row('frozen', 'QuantFedAvgM-AdamLocal', params, res, 'submitted configuration'))

    print('== Ablation ==')
    ablations = {
        'no_compression': ('Remove compression (fp32 torch.save messages)',
                           dict(codec='torch', stochastic_up=False, error_feedback=False)),
        'no_error_feedback': ('Remove error feedback', dict(error_feedback=False)),
        'no_stochastic_rounding': ('Deterministic rounding of uploads', dict(stochastic_up=False)),
        'codec_8_8': ('8-bit both directions instead of 7/3', dict(down_bits=8, up_bits=8)),
        'no_server_momentum': ('Remove server momentum', dict(server_momentum=0.0)),
        'one_epoch': ('One local epoch instead of full allowance', dict(local_work='epoch')),
        'constant_lr': ('Remove cosine learning-rate schedule', dict(lr_schedule='constant')),
        'no_label_smoothing': ('Remove label smoothing', dict(label_smoothing=0.0)),
    }
    table = [summarise('ours', methods['ours'])]
    for name, (label, change) in ablations.items():
        runs = [our_run(data, replace(ours.frozen_config(s), **change)) for s in SEEDS]
        table.append(summarise(name, runs))
        log += [log_row(f'ablation-{name}', 'QuantFedAvgM-AdamLocal', change, r, f'ablation, not tuning: {label}')
                for r in runs]
        if name == 'no_compression':
            methods[name] = runs
    write_csv('ablation.csv', table)

    breakdown(data, methods)
    message_accounting(data)
    plot(data, {'FedAvg (supplied)': [fedavg(data, s, curve=True, **SUPPLIED)['curve'] for s in SEEDS],
                'FedAvg (tuned)': [fedavg(data, s, curve=True, **tuned)['curve'] for s in SEEDS]})

    if args.replay_search:
        print('== Replaying exp/sweep.py ==')
        log += replay_search()
    write_csv('experiment_log.csv', log)
    print('written to', RESULTS)


if __name__ == '__main__':
    main()
