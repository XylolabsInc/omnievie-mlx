import os
import subprocess
import sys


def test_convert_cli_runs_once_as_main():
    env = {**os.environ, "COLUMNS": "80"}
    out = subprocess.run(
        [sys.executable, "-m", "omnievie_mlx.convert", "--help"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.startswith("usage: convert.py [-h] --hf HF --out OUT")
    assert "found in sys.modules" not in out.stderr
