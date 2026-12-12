import os
import subprocess
import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def recipes():
    """Exercise the actual entry points and resolve all Hydra interpolations."""
    configs = []
    for name in ("MARPO", "MARPO_wo_MACL"):
        output = subprocess.check_output(
            ["bash", str(ROOT / "scripts" / f"{name}.sh"), "--cfg", "job", "--resolve"],
            env={**os.environ, "PYTHON": sys.executable},
            text=True,
        )
        configs.append(OmegaConf.create(output))
    return configs


class ByteTokenizer:
    """Offline tokenizer with reversible multi-token labels and a zero pad ID."""

    pad_token_id = 0
    eos_token_id = 0

    def encode(self, text, **kwargs):
        return list(text.encode())

    def decode(self, ids, **kwargs):
        return bytes(int(i) for i in ids if i).decode(errors="replace")


@pytest.fixture
def tokenizer():
    return ByteTokenizer()
