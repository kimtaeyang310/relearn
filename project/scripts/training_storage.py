"""Shared disk budget and checkpoint retention for model training."""
import errno
import os
from pathlib import Path
import shutil
import sqlite3

GIB = 2**30


class TrainingStorageError(RuntimeError):
    """A stopped run requires a manual restart after freeing space."""


def require_training_space(path, config, stage):
    minimum = config.get('minimum_free_disk_gib', 20) * GIB
    output = Path(path).resolve()
    while not output.exists():
        output = output.parent
    volumes = [('output', output)]
    windows_c = Path('C:/') if os.name == 'nt' else Path('/mnt/c')
    if os.name == 'nt' or 'microsoft' in os.uname().release.lower() or windows_c.is_mount():
        if not windows_c.is_mount():
            raise TrainingStorageError(f'{stage}: Windows C: free space is unavailable')
        volumes.append(('Windows C:', windows_c))
    for label, volume in volumes:
        try:
            free = shutil.disk_usage(volume).free
        except OSError as error:
            raise TrainingStorageError(f'{stage}: cannot check free space on {label} ({volume})') from error
        if free < minimum:
            raise TrainingStorageError(
                f'{stage}: {label} ({volume}) has {free/GIB:.1f} GiB free, requires {minimum/GIB:g} GiB'
            )


def storage_exhausted(error):
    while error is not None:
        if (isinstance(error, TrainingStorageError)
                or getattr(error, 'errno', None) in (errno.ENOSPC, errno.EDQUOT)
                or getattr(error, 'sqlite_errorcode', None) == sqlite3.SQLITE_FULL):
            return True
        error = error.__cause__ or error.__context__
    return False


def save_training_checkpoint(path, state, config):
    """Write a durable checkpoint before the caller can retire its predecessor."""
    import torch

    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    require_training_space(path.parent, config, 'checkpoint')
    temporary = path.with_suffix('.pt.tmp')
    stream = temporary.open('xb')
    try:
        with stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        if os.name != 'nt':
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    except RuntimeError:
        # PyTorch's archive writer can mask an underlying full-volume write.
        require_training_space(path.parent, config, 'checkpoint write')
        raise
    finally:
        temporary.unlink(missing_ok=True)


def register_checkpoint(output, records, latest, best, metric_name):
    """Publish checkpoint roles and validation provenance before pruning."""
    import json

    keep = {latest["file"]}
    if best is not None:
        keep.add(best["file"])
    index = output / "checkpoints.json"
    temporary = index.with_suffix(".json.tmp")
    metadata = {
        "selection_metric": metric_name,
        "latest": latest["file"],
        "best": best["file"] if best is not None else None,
        "checkpoints": [record | {"retained": record["file"] in keep} for record in records],
    }
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(metadata, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(index)
    except (OSError, ValueError):
        (output / latest["file"]).unlink(missing_ok=True)
        raise
    finally:
        temporary.unlink(missing_ok=True)
    for record in records:
        if record["file"] not in keep:
            (output / record["file"]).unlink(missing_ok=True)


def disk_stop(output, error):
    """Preserve registered checkpoints and report a manual stop."""
    import sys

    if not storage_exhausted(error):
        raise error
    message = f"STOPPED_DISK_SPACE: {error}. Free space before restarting manually."
    try:
        if output.is_dir():
            (output / "disk-stop.txt").write_text(message + "\n", encoding="utf-8")
    except OSError:
        pass
    print(message, file=sys.stderr, flush=True)
