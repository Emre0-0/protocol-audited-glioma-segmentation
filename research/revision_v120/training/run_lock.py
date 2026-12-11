"""Keep the two stand-alone training launchers from writing concurrently."""
import os
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def exclusive(root):
    folder = Path(root).resolve() / "round2_training"
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / "standalone_training.lock"
    try:
        handle = lock.open("x", encoding="ascii")
    except FileExistsError as exc:
        raise RuntimeError("Training slot in use. After an interruption, verify the recorded PID before removing the lock.") from exc
    try:
        with handle:
            handle.write(str(os.getpid()))
        yield
    finally:
        lock.unlink()
