"""The README quickstart runs as written and prints what the README says it prints."""

from __future__ import annotations

import re
import subprocess  # nosec B404
import sys
from pathlib import Path

README = Path(__file__).parents[1] / "README.md"


def test_the_quickstart_prints_what_the_readme_shows(tmp_path: Path) -> None:
    text = README.read_text(encoding="utf-8")
    code = re.search(r"## Quickstart\n\n```python\n(.*?)```", text, re.S)
    shown = re.search(r"\nprints\n\n```\n(.*?)```", text, re.S)
    assert code and shown
    script = tmp_path / "quickstart.py"
    script.write_text(code.group(1), encoding="utf-8")
    # A fresh interpreter, as a reader would run it: PluginLoader discovers every installed package.
    proc = subprocess.run(  # nosec B603
        [sys.executable, str(script)], capture_output=True, text=True, timeout=300, encoding="utf-8", cwd=tmp_path
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout == shown.group(1)
