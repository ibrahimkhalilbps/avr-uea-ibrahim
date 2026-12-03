"""Deterministic physical dataset split; originals are never modified."""
import csv
import hashlib
import random
import shutil
import tempfile
from collections import Counter
from pathlib import Path
import config as cfg
from avsr_core import find_dataset, clean_label_counts

PARTS = {'training': 12, 'validation': 4, 'testing': 4}

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def allocation(n):
    """Approximately 60/20/20, at least one independent clip per split."""
    if n < 3:
        raise ValueError('At least three recordings required per included class')
    held = max(1, int(n * .2 + .5))
    return {'training': n - 2*held, 'validation': held, 'testing': held}

def inventory(source):
    source = Path(source)
    pairs = find_dataset(source, allow_empty=True)
    counts = clean_label_counts(pairs)
    folders = sorted(p for p in source.iterdir() if p.is_dir() and not p.name.startswith('.')) if source.is_dir() else []
    report = []
    for folder in folders:
        label = folder.name.strip().casefold()
        n = counts.get(label, 0)
        report.append(dict(label=label, available=n, status='included' if n>=3 else 'excluded: fewer than 3 videos',
                           **(allocation(n) if n>=3 else dict.fromkeys(PARTS,0))))
    return pairs, report

def plan(source):
    source = Path(source)
    pairs, report = inventory(source)
    included = [r for r in report if r['status']=='included']
    if len(included) < 2:
        raise ValueError('Need at least two spoken names with at least three recordings each.')
    seen = set(); rows = []
    for r in included:
        label = r['label']
        paths = [p for p,l in pairs if l == label]
        random.Random(cfg.RANDOM_SEED).shuffle(paths)
        offset = 0
        for part in PARTS:
            n = r[part]
            for p in paths[offset:offset+n]:
                if p.stat().st_size == 0:
                    raise ValueError(f'Empty recording: {p}')
                h = digest(p)
                if h in seen:
                    raise ValueError(f'Duplicate recording bytes: {p}')
                seen.add(h)
                rows.append(dict(source_path=p.relative_to(source).as_posix(),label=label,split=part,
                    relative_path=(Path(part)/p.parent.name/p.name).as_posix(),sha256=h))
            offset += n
    return rows

def prepare(source=None, dest=None):
    source=Path(source or cfg.DATA_DIR); dest=Path(dest or cfg.SPLIT_DIR)
    if dest.exists():
        return verified_split(source,dest)
    rows=plan(source)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix='.split-') as tmp:
        staging=Path(tmp)/'prepared'; staging.mkdir()
        for r in rows:
            out=staging/r['relative_path'];out.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source/r['source_path'],out)
            if digest(out)!=r['sha256']: raise ValueError('Source changed during copying')
        with (staging/'split_manifest.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        staging.rename(dest)
    return verified_split(source,dest)

def verified_split(source=None,dest=None):
    source=Path(source or cfg.DATA_DIR);dest=Path(dest or cfg.SPLIT_DIR)
    manifest=dest/'split_manifest.csv'
    if not manifest.is_file():
        raise ValueError('Run 00_prepare_dataset.py first. If prepared already exists without a manifest, move it elsewhere.')
    expected=plan(source)
    with manifest.open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
    if rows!=expected:
        raise ValueError('Source dataset or manifest changed. Move data/prepared elsewhere and prepare again; retrain.')
    entries=[]
    for part in PARTS:
        pairs=find_dataset(dest/part)
        actual={p.relative_to(dest).as_posix():l for p,l in pairs}
        wanted={r['relative_path']:r['label'] for r in rows if r['split']==part}
        if actual!=wanted: raise ValueError(f'Unexpected or missing files in {part}')
    for r in rows:
        p=dest/r['relative_path']
        if digest(p)!=r['sha256']: raise ValueError(f'Changed prepared recording: {p}')
        entries.append((p,r['label'],r['split']))
    return entries
