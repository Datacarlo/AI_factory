"""I/O and collection paths shared by neural-network catalogues."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import yaml


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def write_yaml(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(yaml.safe_dump(value, sort_keys=False, allow_unicode=True))
    os.replace(temporary, path)


SNAPSHOTS = ('published', 'unpublished')


def recipe_snapshot(root: Path, recipe_path: Path, snapshot=None) -> str:
    """The published catalogue never implicitly opts into pending replacements."""
    if snapshot is None:
        pending = (root / 'catalog_unpublished').resolve()
        return 'unpublished' if recipe_path.resolve().is_relative_to(pending) else 'published'
    if snapshot not in SNAPSHOTS:
        raise ValueError(f'Unknown snapshot {snapshot}')
    return snapshot


def training_root(root: Path, family: str, snapshot: str, output_root=None) -> Path:
    base = (Path(output_root) if output_root is not None else
            root / 'work/learning' / family / snapshot).resolve()
    for name in ('catalog', 'catalog_unpublished', 'datasets', 'GANS', 'fast_pricers', 'notebooks'):
        protected = (root / name).resolve()
        if base.is_relative_to(protected) or protected.is_relative_to(base):
            raise ValueError(f'Training outputs must be separate from {protected}')
    return base


def export_path(base: Path, relative: Path) -> Path:
    target = base / relative
    if not target.resolve().is_relative_to(base.resolve()):
        raise ValueError(f'Output outside training directory: {relative}')
    return target


def run_path(base: Path, recipe: dict) -> Path:
    name = recipe['id']
    if not name or Path(name).name != name or name == '..':
        raise ValueError(f'Invalid training identifier: {name}')
    return export_path(base, Path('runs') / name)


def receipt_path(base: Path, recipe: dict) -> Path:
    path = Path(recipe['training'])
    if (path.parts[:1] not in (('catalog',), ('catalog_unpublished',)) or '..' in path.parts
            or path.name != 'training.py' or len(path.parts) < 3):
        raise ValueError('Expected a catalogue training path')
    return export_path(base, (Path('catalog') / path.relative_to(path.parts[0])).with_name('generation.yaml'))


def collection_path(root: Path, relative: str, collection: str, *, snapshot='published',
                    output=False, output_root=None) -> Path:
    """Read published or pending-on-published data. Flat downloads also work."""
    path = Path(relative)
    if (path.is_absolute() or '..' in path.parts or path.parts[:1] != (collection,)
            or len(path.parts) < 2 or path.parts[1] in SNAPSHOTS):
        raise ValueError(f'Expected a logical {collection}/... path')
    if snapshot not in SNAPSHOTS:
        raise ValueError(f'Unknown snapshot {snapshot}')
    suffix = Path(*path.parts[1:])
    collection = 'GANS' if collection == 'gan' else collection
    if output_root is not None:
        return export_path(Path(output_root), Path(collection) / suffix)
    if output:
        raise ValueError('Explicit export directory required')
    if snapshot == 'unpublished':
        candidate = root / collection / 'unpublished' / suffix
        if candidate.is_file():
            return candidate
    published = root / collection / 'published' / suffix
    return published if published.is_file() else root / collection / suffix


def dataset_leaf(root: Path, logical_path: str, snapshot: str) -> Path:
    suffix = Path(logical_path).relative_to('datasets')
    pending = root / 'catalog_unpublished' / suffix.with_suffix('')
    if (snapshot == 'unpublished' and (root / 'datasets/unpublished' / suffix).is_file()
            and (pending / 'recipe.yaml').is_file()):
        return pending
    return root / 'catalog' / suffix.with_suffix('')


def check_dataset_hash(root: Path, logical_path: str, snapshot: str, digest: str) -> None:
    receipt = dataset_leaf(root, logical_path, snapshot) / 'generation.yaml'
    if receipt.is_file():
        output = yaml.safe_load(receipt.read_text())['output']
        if output['path'] != logical_path or output['sha256'] != digest:
            raise ValueError(f'Dataset differs from {receipt}')


def repository_root(path: Path) -> Path:
    for parent in (path.resolve(), *path.resolve().parents):
        if (parent / 'learning').is_dir() and (parent / 'catalog').is_dir():
            return parent
    raise ValueError('Cannot locate repository above ' + str(path))
