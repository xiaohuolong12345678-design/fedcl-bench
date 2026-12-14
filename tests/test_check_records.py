import json
from pathlib import Path
import runpy
import shutil

import pytest


ROOT = Path(__file__).resolve().parents[1]
check = runpy.run_path(str(ROOT / 'pilot/check_records.py'))['check']


def test_public_recomputation():
    rows = check()
    assert [(r['method'], r['seed'], r['test_reads']) for r in rows] == [
        (method, seed, 2000) for seed in (0, 1) for method in ('naive', 'replay')]


@pytest.mark.parametrize('name,field,message', [
    ('test.json', 'ids', 'batch IDs'),
    ('test.json', 'correct', 'hit count'),
    ('validation.json', 'validation_matrix', 'validation matrix'),
    ('test_started.json', 'checkpoint_sha256', 'checkpoint IDs'),
    ('verified.json', 'runs', 'summary'),
])
def test_records_reject_changes(tmp_path, name, field, message):
    pilot = tmp_path / 'pilot'
    shutil.copytree(ROOT / 'pilot', pilot)
    shutil.copytree(ROOT / 'src', tmp_path / 'src')
    path = next(pilot.rglob(name))
    record = json.loads(path.read_bytes())
    if field == 'ids':
        record['batches'][0]['ids'][0] = 'test:invalid'
    elif field == 'correct':
        record['batches'][0]['correct'] = -1
    else:
        record[field] = None
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match=message):
        check(pilot)
