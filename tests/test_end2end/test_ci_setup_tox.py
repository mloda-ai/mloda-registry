"""CI jobs install tox through one local composite action, so the uv pin and tox install live in one place.

Workflows and the action are read as text. ``verify-published.yaml`` installs before it checks out a release tag
(no such action exists there yet) and ``release.yaml`` pins an exact uv on purpose, so both keep inline installs.
"""

from __future__ import annotations

import re
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_WORKFLOWS = _REPO_ROOT / ".github" / "workflows"
_ACTION = _REPO_ROOT / ".github" / "actions" / "setup-tox" / "action.yml"
_ACTION_USES = "uses: ./.github/actions/setup-tox"

_SHARED_WORKFLOWS = ("ci.yaml", "package-integrity.yaml")
# verify-published installs before checking out a release tag; release pins an exact uv on purpose.
_INLINE_UV_RANGE_ALLOWED = {"verify-published.yaml"}
_INLINE_TOX_INSTALL_ALLOWED = {"verify-published.yaml", "release.yaml"}

_UV_RANGE_RE = re.compile(r"""uv(?P<range>>=\d+(?:\.\d+)*,<\d+(?:\.\d+)*)""")
_INLINE_UV_RANGE_RE = re.compile(r"""pip install\s+["']?uv\s*>=""")
_UV_EXACT_RE = re.compile(r"""pip install\s+["']?uv==(?P<version>\d+(?:\.\d+)*)""")
_TOX_INSTALL_RE = re.compile(r"uv tool install tox\b")
_CHECKOUT_RE = re.compile(r"^\s*(?:- )?uses:\s*actions/checkout@", re.MULTILINE)
_SETUP_PYTHON_RE = re.compile(r"^\s*(?:- )?uses:\s*actions/setup-python@", re.MULTILINE)
_SETUP_TOX_RE = re.compile(rf"^\s*(?:- )?{re.escape(_ACTION_USES)}\s*$", re.MULTILINE)
_TOX_RUN_RE = re.compile(r"^\s*(?:- )?run:\s*tox -e\b", re.MULTILINE)


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split("."))


def _jobs(workflow: str) -> dict[str, str]:
    """Job name to its text, only inside the top-level ``jobs:`` block."""
    text = (_WORKFLOWS / workflow).read_text(encoding="utf-8")
    header = re.search(r"^jobs:[ \t]*\n", text, re.MULTILINE)
    assert header is not None, f".github/workflows/{workflow} has no top-level 'jobs:' block"
    block = re.split(r"^\S", text[header.end() :], maxsplit=1, flags=re.MULTILINE)[0]
    parts = re.split(r"^  ([\w-]+):[ \t]*\n", block, flags=re.MULTILINE)
    return dict(zip(parts[1::2], parts[2::2]))


def _action_text() -> str:
    assert _ACTION.is_file(), f"{_ACTION.relative_to(_REPO_ROOT)} does not exist: add the setup-tox composite action"
    return _ACTION.read_text(encoding="utf-8")


def _action_range() -> str:
    ranges = _UV_RANGE_RE.findall(_action_text())
    assert len(ranges) == 1, f"the setup-tox action must pin uv exactly once as '>=X,<Y', found {ranges}"
    return str(ranges[0])


def _bounds(spec: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    match = re.fullmatch(r">=([\d.]+),<([\d.]+)", spec)
    assert match is not None, f"unparseable uv range {spec!r}"
    return _version(match.group(1)), _version(match.group(2))


def test_every_tox_job_installs_tox_through_the_action_between_checkout_and_tox() -> None:
    """Each tox job runs checkout, setup-python, the setup-tox action (it calls python), then its first tox run."""
    for workflow in _SHARED_WORKFLOWS:
        tox_jobs = {name: text for name, text in _jobs(workflow).items() if _TOX_RUN_RE.search(text)}
        assert tox_jobs, f".github/workflows/{workflow} has no job that runs 'tox -e'"
        for name, text in tox_jobs.items():
            where = f".github/workflows/{workflow} job '{name}'"
            checkout = _CHECKOUT_RE.search(text)
            python = _SETUP_PYTHON_RE.search(text)
            setup = _SETUP_TOX_RE.search(text)
            run = _TOX_RUN_RE.search(text)
            assert checkout is not None, f"{where} has no actions/checkout step"
            assert python is not None, f"{where} has no actions/setup-python step, which the setup-tox action needs"
            assert setup is not None, f"{where} must have a step '{_ACTION_USES}' instead of an inline install"
            assert run is not None
            assert checkout.start() < python.start() < setup.start() < run.start(), (
                f"{where} must order actions/checkout, actions/setup-python, '{_ACTION_USES}', first 'run: tox -e'"
            )


def test_no_workflow_installs_uv_or_tox_inline_outside_the_allowlist() -> None:
    """Inline uv ranges and tox installs are left only where the action cannot be used."""
    for path in sorted(_WORKFLOWS.glob("*.y*ml")):
        text = path.read_text(encoding="utf-8")
        if path.name not in _INLINE_UV_RANGE_ALLOWED:
            assert not _INLINE_UV_RANGE_RE.search(text), (
                f".github/workflows/{path.name} installs uv with an inline range: use '{_ACTION_USES}'"
            )
        if path.name not in _INLINE_TOX_INSTALL_ALLOWED:
            assert not _TOX_INSTALL_RE.search(text), (
                f".github/workflows/{path.name} runs 'uv tool install tox' inline: use '{_ACTION_USES}'"
            )


def test_action_pins_uv_range_installs_tox_and_exports_the_tool_bin() -> None:
    """The action holds the one uv range, the tox install and the PATH export."""
    text = _action_text()
    _action_range()
    assert "uv tool install tox --with tox-uv" in text, (
        "the setup-tox action must run 'uv tool install tox --with tox-uv'"
    )
    assert re.search(r"uv tool dir --bin\)?\"?\s*>>\s*\"?\$GITHUB_PATH", text), (
        'the setup-tox action must append "uv tool dir --bin" to $GITHUB_PATH'
    )


def test_verify_published_and_release_uv_pins_agree_with_the_action_range() -> None:
    """verify-published repeats the action's range; release's exact uv versions fall inside it."""
    spec = _action_range()
    verify = (_WORKFLOWS / "verify-published.yaml").read_text(encoding="utf-8")
    assert _UV_RANGE_RE.findall(verify) == [spec], (
        f".github/workflows/verify-published.yaml must install uv with the action's range {spec!r}, "
        f"has {_UV_RANGE_RE.findall(verify)}"
    )
    low, high = _bounds(spec)
    release = (_WORKFLOWS / "release.yaml").read_text(encoding="utf-8")
    exact = [_version(match.group("version")) for match in _UV_EXACT_RE.finditer(release)]
    assert exact, ".github/workflows/release.yaml has no 'pip install uv==X.Y.Z' pin"
    outside = [version for version in exact if not low <= version < high]
    assert not outside, f"release.yaml uv pins {outside} fall outside the action's range {spec!r}"
