"""Restore locked comparators, including the previous credit model."""
import json

from ..credit import benchmark as previous


def restore(smoke=False):
    spec = json.loads((previous.ROOT / "lock.json").read_text(encoding="utf-8"))
    stamps = spec.pop("fits")
    if spec != previous.protocol(previous.ROOT):
        raise ValueError("Parent protocol mismatch")
    models = previous._fit(smoke=smoke)
    if not smoke and stamps != previous._stamps(models):
        raise ValueError("Parent credit signature mismatch")
    return models
