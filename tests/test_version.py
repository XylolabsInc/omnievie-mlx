import shutil
import subprocess
import tomllib
from importlib.metadata import version
from pathlib import Path

import omnievie_mlx

ROOT = Path(__file__).resolve().parents[1]


def test_version_has_one_source():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert "version" in project["project"]["dynamic"]
    assert project["tool"]["setuptools"]["dynamic"]["version"] == {
        "attr": "omnievie_mlx.__version__"
    }
    assert version("omnievie-mlx") == omnievie_mlx.__version__
    if (ROOT / ".git").exists() and shutil.which("git"):
        tag = subprocess.run(
            ["git", "-C", str(ROOT), "describe", "--tags", "--exact-match", "HEAD"],
            capture_output=True,
            text=True,
        )
        if tag.returncode == 0:
            assert tag.stdout.strip() == f"v{omnievie_mlx.__version__}"
