"""Recompute the four pilot rows without training, datasets or model weights."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = '0716ef88a79f85770294bf1cea22581aa7be0ff5cc5dc5f9928c4636a4139aea'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def accuracy(batches, ids, size):
    require(len(batches) == (len(ids) + size - 1) // size, 'batch count')
    hits = 0
    for i, batch in enumerate(batches):
        require(batch['ids'] == ids[i * size:(i + 1) * size], 'batch IDs or order')
        n = batch['correct']
        require(type(n) is int and 0 <= n <= len(batch['ids']), 'invalid hit count')
        hits += n
    return hits / len(ids)


def recompute(run, cfg, manifest, weights):
    val = read(run / 'validation.json')
    test = read(run / 'test.json')
    require(val['config'] == cfg and test['split'] == 'test', 'configuration or split')
    sha = val['checkpoint_sha256']
    require(read(run / 'test_started.json')['checkpoint_sha256'] == sha, 'checkpoint IDs')
    if weights is not None:
        require(digest(weights / run.name / 'last.pth') == sha, 'checkpoint bytes')

    splits = manifest['splits']
    tasks = manifest['tasks']
    size = cfg['eval_batch']
    matrix = []
    events = iter(val['validation_batches'])
    for t in range(len(tasks)):
        row = [None] * len(tasks)
        for j in range(t + 1):
            ids = [key for key, label, _ in splits['validation'] if label in tasks[j]]
            batches = [next(events, None) for _ in range(0, len(ids), size)]
            require(all(b and b['split'] == 'validation' and b['task_trained'] == t
                        and b['task_evaluated'] == j for b in batches), 'validation schedule')
            row[j] = accuracy(batches, ids, size)
        matrix.append(row)
    require(list(events) == [] and matrix == val['validation_matrix'], 'validation matrix or extra events')
    last = len(tasks) - 1
    # Match the original four-term reduction even on Python 3.12+ with compensated sum().
    loss = 0.0
    for j in range(last):
        loss += max(row[j] for row in matrix[j:last]) - matrix[last][j]
    loss /= last
    ids = [r[0] for r in splits['test']]
    score = accuracy(test['batches'], ids, size)
    require(score == test['accuracy'], 'test accuracy')
    return dict(method=cfg['method'], seed=cfg['seed'], validation_forgetting=loss,
                test_accuracy=score, test_reads=len(ids))


def check(base=HERE, weights=None):
    require(digest(base / 'manifest.json') == MANIFEST, 'frozen manifest')
    manifest = read(base / 'manifest.json')
    for name, sha in manifest['code_sha256'].items():
        # The frozen deployment used scripts/ for the runner and only five modules.
        path = base / 'run_split_pilot.py' if name == 'scripts/run_split_pilot.py' else base.parent / name
        require(digest(path) == sha, f'source: {name}')
    splits = manifest['splits']
    samples = [r for rows in splits.values() for r in rows]
    for col in (0, 2):
        require(len({r[col] for r in samples}) == len(samples), 'duplicate ID or content')
    for plan in manifest['client_plans'].values():
        for classes, clients in zip(manifest['tasks'], plan):
            expected = Counter(key for key, label, _ in splits['train'] if label in classes)
            require(Counter(key for group in clients for key in group) == expected, 'client plan')

    rows = []
    for cfg in manifest['configs']:
        encoded = json.dumps(cfg, sort_keys=True).encode()
        suffix = hashlib.md5(encoded).hexdigest()[:10]
        run, = (base / 'records').glob(f'*-{suffix}')
        rows.append(recompute(run, cfg, manifest, weights))
    require(read(base / 'verified.json') == {'manifest_sha256': MANIFEST, 'runs': rows}, 'summary')
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', type=Path, help='optional parent of run directories with last.pth')
    args = parser.parse_args()
    results = check(weights=args.checkpoints)
    print('method seed val_forgetting test_accuracy test_reads')
    for row in results:
        print('{method} {seed} {validation_forgetting:.5f} {test_accuracy:.4f} {test_reads}'.format(**row))
    print('Checkpoint bytes checked.' if args.checkpoints else 'Checkpoint IDs only; model weights not checked.')
