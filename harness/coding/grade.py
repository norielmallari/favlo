"""Run the hidden suite against a workspace the model cannot edit."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

_CHECKS = Path(__file__).resolve().parent / "checks" / "test_ledger.py"
_ROOT = Path(__file__).resolve().parents[2]


def grade(workspace: Path) -> subprocess.CompletedProcess[str]:
    """Pytest on the hidden suite. Exit 0 is a pass."""
    env = os.environ.copy()
    env["CODING_WORKSPACE"] = str(workspace.resolve())
    return subprocess.run(
        ["uv", "run", "--project", str(_ROOT), "python", "-m", "pytest", str(_CHECKS), "-q", "--noconftest"],
        cwd=str(_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
