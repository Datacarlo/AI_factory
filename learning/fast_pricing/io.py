"""Fast-pricer collection paths; shared I/O lives in learning.common."""
from pathlib import Path
from learning.common.io import collection_path, training_root, sha256, fingerprint, write_json, write_yaml


def repository_root(path: Path) -> Path:
    for parent in (path.resolve(), *path.resolve().parents):
        if (parent / 'learning/fast_pricing').is_dir():
            return parent
    raise ValueError('Cannot locate learning/fast_pricing above ' + str(path))


def dataset_path(root: Path, relative: str, *, snapshot='published') -> Path:
    return collection_path(root, relative, 'datasets', snapshot=snapshot)


def pricer_output_path(root: Path, relative: str, *, output_root=None, snapshot='published') -> Path:
    base = training_root(root, 'fast_pricing', snapshot, output_root)
    return collection_path(root, relative, 'fast_pricers', output_root=base)
