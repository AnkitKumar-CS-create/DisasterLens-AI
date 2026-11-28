"""Load tensor checkpoints and fingerprint the exact bytes used for inference."""

from hashlib import file_digest
from pathlib import Path

import torch


def load_checkpoint(path: Path) -> tuple[dict, str]:
    with Path(path).open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        checkpoint = torch.load(stream, map_location="cpu", weights_only=True)
    return checkpoint, digest
