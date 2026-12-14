from pathlib import Path

import joblib


def save_object(path: Path, obj: object) -> None:
    """Write a scikit-learn object with joblib. Promoted weights belong under ``models/champion/``."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, destination)


def load_object(path: Path) -> object:
    """Read a joblib object. The score job loads the promoted file from ``models/champion/``."""
    return joblib.load(Path(path))
