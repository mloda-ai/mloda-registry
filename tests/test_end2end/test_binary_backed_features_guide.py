"""Doc-drift guard for ``docs/guides/feature-group-patterns/29-binary-backed-features.md``, for the tox.ini and
ci.yaml wiring of the real-wheel suite, and for the documented ``uv sync`` setup commands. Guide 29 is not among the
docs ``test_doc_guide_examples.py`` executes, so the checks are mostly grep-based; only the
``mloda-enterprise`` README quick-start snippet is executed."""

from __future__ import annotations

import configparser
import importlib.util
import os
import re
import shlex
import subprocess  # nosec
import sys
from pathlib import Path
from typing import Any

import pytest

from mloda.testing.binary_model.hash_reference import compute_expected_hash_column

_REPO_ROOT = Path(__file__).resolve().parents[2]
_GUIDE_PATH = _REPO_ROOT / "docs" / "guides" / "feature-group-patterns" / "29-binary-backed-features.md"
_TOX_INI = _REPO_ROOT / "tox.ini"
_CI_WORKFLOW = _REPO_ROOT / ".github" / "workflows" / "ci.yaml"
_README = _REPO_ROOT / "README.md"
_CONTRIBUTING = _REPO_ROOT / "CONTRIBUTING.md"
_CLAUDE_MD = _REPO_ROOT / "CLAUDE.md"
_PACKAGING_DOC = _REPO_ROOT / "docs" / "packaging.md"
_ENTERPRISE_README = _REPO_ROOT / "mloda" / "enterprise" / "README.md"
# AGENTS.md is a byte-identical copy of CLAUDE.md, covered by test_agent_guidance.py.
_SETUP_COMMAND_DOCS = (_README, _CONTRIBUTING, _CLAUDE_MD, _PACKAGING_DOC)
# The `real-wheel` job body: from its key line to the next job key or end of file.
_REAL_WHEEL_JOB_RE = re.compile(r"^  real-wheel:[^\n]*\n(?P<body>.*?)(?=^  [\w-]+:|\Z)", re.MULTILINE | re.DOTALL)


def test_complete_example_sets_binary_wheel_distribution() -> None:
    """The real ``BinaryExampleFeatureGroup`` sets ``BINARY_WHEEL_DISTRIBUTION`` (see
    ``mloda/enterprise/feature_groups/binary_example/binary_example_feature_group.py``); the
    guide's "Complete Example" code block must show it too, alongside ``BINARY_PLUGIN_ID``, or a
    reader copying the example ships a package with no version-pinned optional wheel dependency."""
    content = _GUIDE_PATH.read_text(encoding="utf-8")
    example_start = content.index("## Complete Example")
    remainder = content[example_start + len("## Complete Example") :]
    next_heading = remainder.find("\n## ")
    example = remainder if next_heading == -1 else remainder[:next_heading]
    assert "BINARY_PLUGIN_ID" in example, "fixture assumption: the Complete Example sets BINARY_PLUGIN_ID"
    assert "BINARY_WHEEL_DISTRIBUTION" in example, (
        "the Complete Example code block must also set BINARY_WHEEL_DISTRIBUTION, not just mention "
        "it elsewhere in the guide (e.g. the Key Characteristic table or Packaging Rules prose)"
    )


def _section(content: str, heading: str, boundary_markers: tuple[str, ...]) -> str:
    """The text of the section under ``heading``, up to the closest of ``boundary_markers``."""
    start = content.index(heading)
    remainder = content[start + len(heading) :]
    boundaries = [pos for pos in (remainder.find(marker) for marker in boundary_markers) if pos != -1]
    end = min(boundaries) if boundaries else -1
    return remainder if end == -1 else remainder[:end]


def test_packaging_rules_section_states_how_to_install_the_wheel() -> None:
    """The Packaging Rules section gives the plain install command for the wheel."""
    content = _GUIDE_PATH.read_text(encoding="utf-8")
    section = _section(content, "## Packaging Rules", ("\n## ",))
    assert "pip install mloda-example-binary" in section, (
        "the Packaging Rules section must contain `pip install mloda-example-binary`; section was:\n" + section
    )


def test_guide_shows_how_to_install_the_anonymizer_bundle_extra() -> None:
    """The paid-FeatureGroup section names the bundle extra that brings the wheel and pyarrow."""
    content = _GUIDE_PATH.read_text(encoding="utf-8")
    assert 'pip install "mloda-enterprise[anonymizer]"' in content


def test_against_the_real_wheel_section_shows_the_standalone_suite_command() -> None:
    """The "### Against the real wheel" section shows the command that runs the real-wheel suite on its own."""
    content = _GUIDE_PATH.read_text(encoding="utf-8")
    section = _section(content, "### Against the real wheel", ("\n## ", "\n### "))
    assert "pytest tests/test_binary_model_real" in section, (
        'the "Against the real wheel" section must contain `pytest tests/test_binary_model_real`; section was:\n'
        + section
    )


def test_against_the_real_wheel_section_shows_the_uv_install_command() -> None:
    """The "### Against the real wheel" section gives the uv form of the install, as the dev venv has no pip."""
    content = _GUIDE_PATH.read_text(encoding="utf-8")
    section = _section(content, "### Against the real wheel", ("\n## ", "\n### "))
    assert "uv pip install mloda-example-binary" in section, (
        'the "Against the real wheel" section must contain `uv pip install mloda-example-binary`; section was:\n'
        + section
    )


def test_real_wheel_tox_env_installs_the_wheel_and_probes_the_import() -> None:
    """The real-wheel env installs the wheel extra, probes the import first and runs the whole suite directory."""
    parser = configparser.ConfigParser(interpolation=None)
    parser.read(_TOX_INI, encoding="utf-8")
    assert parser.has_section("testenv:real-wheel"), (
        "tox.ini must define [testenv:real-wheel] to run tests/test_binary_model_real against the real wheel"
    )
    env = parser["testenv:real-wheel"]
    extras = re.split(r"[\s,]+", env.get("extras", ""))
    assert "wheel" in extras, f"[testenv:real-wheel] must install the `wheel` extra; extras were: {extras}"
    commands = env.get("commands", "").splitlines()
    probe = next((i for i, line in enumerate(commands) if "import example_binary" in line), None)
    run = next((i for i, line in enumerate(commands) if "pytest" in line), None)
    assert probe is not None, f"[testenv:real-wheel] must probe `import example_binary`; commands were: {commands}"
    assert run is not None and probe < run, (
        f"the `import example_binary` probe must run before the pytest line; commands were: {commands}"
    )
    tokens = shlex.split(commands[run])
    assert "tests/test_binary_model_real/" in tokens or "tests/test_binary_model_real" in tokens, (
        f"the pytest line must run the whole suite directory tests/test_binary_model_real/, not a single file; "
        f"pytest line was: {commands[run]}"
    )


def test_ci_runs_the_real_wheel_tox_env() -> None:
    """ci.yaml has a non-comment `run: tox -e real-wheel` line, so the job cannot be commented out unnoticed."""
    workflow = _CI_WORKFLOW.read_text(encoding="utf-8")
    assert re.search(r"^\s*(?:-\s+)?run:\s*tox -e real-wheel\s*$", workflow, re.MULTILINE), (
        "ci.yaml must have a non-comment step that runs `tox -e real-wheel`"
    )


def test_ci_real_wheel_job_covers_linux_macos_and_windows() -> None:
    """The real-wheel job in ci.yaml runs its matrix on ubuntu, macos and windows, so it cannot shrink."""
    workflow = _CI_WORKFLOW.read_text(encoding="utf-8")
    match = _REAL_WHEEL_JOB_RE.search(workflow)
    assert match is not None, "ci.yaml must define a top-level `real-wheel` job"
    job = match.group("body")
    assert re.search(r"^\s+runs-on:\s*\$\{\{\s*matrix\.os\s*\}\}[ \t]*(?:#.*)?$", job, re.MULTILINE), (
        "the `real-wheel` job must use `runs-on: ${{ matrix.os }}` so that its matrix `os` list is what runs"
    )
    os_list = re.search(r"^\s+os:\s*\[(?P<entries>[^\]]*)\]", job, re.MULTILINE)
    assert os_list is not None, "the `real-wheel` job matrix `os` must be a flow list, e.g. `os: [ubuntu-24.04, ...]`"
    raw_entries = re.sub(r"#[^\n]*", "", os_list.group("entries")).split(",")
    entries = [entry for entry in (raw.strip(" \t\r\n'\"") for raw in raw_entries) if entry]
    missing = [family for family in ("ubuntu", "macos", "windows") if not any(e.startswith(family) for e in entries)]
    assert not missing, f"the `real-wheel` matrix `os` list is missing platforms {missing}; entries found: {entries}"


def test_against_the_real_wheel_section_shows_the_tox_env_command() -> None:
    """The "### Against the real wheel" section shows the tox env that runs the real-wheel suite."""
    content = _GUIDE_PATH.read_text(encoding="utf-8")
    section = _section(content, "### Against the real wheel", ("\n## ", "\n### "))
    assert "tox -e real-wheel" in section, (
        'the "Against the real wheel" section must contain `tox -e real-wheel`; section was:\n' + section
    )


def test_against_the_real_wheel_section_shows_the_setup_command() -> None:
    """The "### Against the real wheel" section shows the dev setup command that keeps the real wheel out."""
    content = _GUIDE_PATH.read_text(encoding="utf-8")
    section = _section(content, "### Against the real wheel", ("\n## ", "\n### "))
    assert "uv sync --all-packages --extra dev" in section, (
        'the "Against the real wheel" section must contain `uv sync --all-packages --extra dev`; section was:\n'
        + section
    )


def test_every_binary_model_mixin_classvar_is_named_in_the_key_characteristic_table() -> None:
    """Every uppercase class attribute ``BinaryModelMixin`` declares (own annotations plus own
    ``vars()``) must appear in the "## Key Characteristic" table, so a new ``ClassVar`` forces a
    documentation update rather than going unmentioned."""
    from mloda.community.feature_groups.binary_model.mixin import BinaryModelMixin

    names = {name for name in BinaryModelMixin.__annotations__ if name.isupper()}
    names |= {name for name in vars(BinaryModelMixin) if name.isupper()}
    content = _GUIDE_PATH.read_text(encoding="utf-8")
    section = _section(content, "## Key Characteristic", ("\n## ",))
    missing = sorted(name for name in names if name not in section)
    assert not missing, f"Key Characteristic table is missing class attributes {missing}"


def test_binary_timeout_seconds_row_mentions_process_group_and_windows() -> None:
    """The ``BINARY_TIMEOUT_SECONDS`` row must spell out that termination covers the whole process
    group on POSIX but only the child on Windows (contract: Invocation)."""
    content = _GUIDE_PATH.read_text(encoding="utf-8")
    section = _section(content, "## Key Characteristic", ("\n## ",))
    timeout_line = next(
        (line for line in section.splitlines() if line.strip().startswith("| `BINARY_TIMEOUT_SECONDS`")), None
    )
    assert timeout_line is not None, "Key Characteristic table must have a `BINARY_TIMEOUT_SECONDS` row"
    assert "process group" in timeout_line, f"`BINARY_TIMEOUT_SECONDS` row must mention 'process group': {timeout_line}"
    assert "Windows" in timeout_line, f"`BINARY_TIMEOUT_SECONDS` row must mention 'Windows': {timeout_line}"


def test_documented_uv_sync_commands_use_the_gate_flags_not_all_extras() -> None:
    """Documented ``uv sync`` commands must use the gate's flags (``--all-packages --extra dev``): ``--all-extras``
    also installs the real ``mloda-example-binary`` wheel (the ``wheel`` extra), which the suites assume is absent."""
    for path in _SETUP_COMMAND_DOCS:
        name = path.relative_to(_REPO_ROOT).as_posix()
        lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
        commands = [line for line in lines if line.startswith("uv sync")]
        assert commands, f"{name} must document the dev setup as a line starting with `uv sync`"
        for command in commands:
            tokens = shlex.split(command)
            extras = [tokens[i + 1] for i, arg in enumerate(tokens[:-1]) if arg == "--extra"]
            assert "--all-extras" not in tokens, f"{name}: `{command}` uses `--all-extras`; use `--extra dev`"
            assert "--all-packages" in tokens, f"{name}: `{command}` lacks `--all-packages`"
            assert extras == ["dev"], f"{name}: `{command}` requests extras {extras}; expected exactly ['dev']"


def test_guide_does_not_point_at_the_private_wrapper_repo() -> None:
    """The public guide must not link to or mention the private wrapper repo."""
    content = _GUIDE_PATH.read_text(encoding="utf-8")
    assert "github.com/mloda-ai/mloda-binary-wrapper" not in content, "guide 29 links to the private wrapper repo"
    assert "private wrapper repo" not in content.lower(), "guide 29 mentions the 'private wrapper repo'"


def test_guide_documents_the_anonymizer_key_derivation() -> None:
    """The guide names the HKDF derivation and its ``anonymizer-rs-anon`` info label."""
    content = _GUIDE_PATH.read_text(encoding="utf-8")
    assert "HKDF" in content, "guide 29 must document the HKDF key derivation"
    assert "anonymizer-rs-anon" in content, "guide 29 must name the `anonymizer-rs-anon` derivation label"


def test_enterprise_readme_names_license_variables_and_has_no_relative_links() -> None:
    """The PyPI description exists, names both license variables and uses only absolute or anchor links."""
    assert _ENTERPRISE_README.is_file(), f"{_ENTERPRISE_README} must exist (PyPI description of mloda-enterprise)"
    content = _ENTERPRISE_README.read_text(encoding="utf-8")
    assert "MLODA_LICENSE_FILE" in content, "README must name MLODA_LICENSE_FILE"
    assert "MLODA_LICENSE_KEY" in content, "README must name MLODA_LICENSE_KEY"
    relative = [
        target
        for target in re.findall(r"\]\(([^)\s]*)", content)
        if not target.startswith(("http://", "https://", "#"))
    ]
    assert not relative, f"PyPI does not resolve relative links; found {relative}"


def test_enterprise_readme_quick_start_runs_up_to_the_license_or_wheel_check(tmp_path: Path) -> None:
    """The README python snippet runs up to the license check (wheel present) or the install hint (absent)."""
    assert _ENTERPRISE_README.is_file(), f"{_ENTERPRISE_README} must exist (PyPI description of mloda-enterprise)"
    match = re.search(r"```python\n(.*?)```", _ENTERPRISE_README.read_text(encoding="utf-8"), re.DOTALL)
    assert match is not None, "README must contain a ```python quick-start block"
    env = {**os.environ, "PII_KEY": "11" * 32}
    env.pop("MLODA_LICENSE_FILE", None)
    env.pop("MLODA_LICENSE_KEY", None)
    proc = subprocess.run(  # nosec
        [sys.executable, "-c", match.group(1)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        encoding="utf-8",
    )
    assert proc.returncode != 0, f"snippet should fail without a license or wheel; stdout:\n{proc.stdout}"
    if importlib.util.find_spec("anonymizer_binary") is not None:
        assert "LicenseMissingError" in proc.stderr, f"stderr was:\n{proc.stderr}"
    else:
        assert "BinaryNotInstalledError" in proc.stderr, f"stderr was:\n{proc.stderr}"
        assert "mloda-enterprise[anonymizer]" in proc.stderr, f"stderr was:\n{proc.stderr}"


def test_test_section_shows_the_shipped_hmac_fake_binary_for_anonymizer_subclasses() -> None:
    """The "## Test" section names the shipped hmac fake binary and how to launch it as the anonymizer binary."""
    content = _GUIDE_PATH.read_text(encoding="utf-8")
    section = _section(content, "## Test", ("\n## ",))
    for needle in (
        "mloda.testing.binary_model.hmac_fake_binary",
        '"--plugin-id"',
        '"anonymizer_binary"',
        "AnonymizerFeatureGroup",
        "FakeBinary",
        "FakeOperation",
        "simulated_binary.main",
    ):
        assert needle in section, f"the Test section must contain {needle}; section was:\n" + section


@pytest.mark.skipif(sys.platform == "win32", reason="the guide's fake wheel wraps the binary in a POSIX sh script")
def test_child_processes_snippet_fakes_the_wheel_for_the_production_class(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The guide's "### Child processes" helpers let a child run the production class against the simulated binary."""
    content = _GUIDE_PATH.read_text(encoding="utf-8")
    match = re.search(r"```python\n(.*?)```", _section(content, "### Child processes", ("\n## ", "\n### ")), re.DOTALL)
    assert match is not None, "the Child processes section must contain a ```python block"
    namespace: dict[str, Any] = {}
    exec(match.group(1), namespace)  # nosec
    monkeypatch.setenv("MLODA_LICENSE_FILE", str(tmp_path / "no-such-license"))
    namespace["write_fake_wheel"](tmp_path)
    env = namespace["child_environment"](tmp_path)
    assert "MLODA_LICENSE_FILE" not in env, "child_environment must drop MLODA_LICENSE_FILE"
    child = (
        "import pyarrow as pa\n"
        "from mloda.enterprise.feature_groups.binary_example.binary_example_feature_group import "
        "BinaryExampleFeatureGroup\n"
        "table = pa.table({'col_a': pa.array(['x', 'y', 'z'], pa.utf8())})\n"
        "result = BinaryExampleFeatureGroup.run_binary_model(table, ['col_a'], 'hash', {}, {'result': 'h'})\n"
        "print(result.column('h').to_pylist())\n"
    )
    proc = subprocess.run(  # nosec
        [sys.executable, "-c", child],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        encoding="utf-8",
    )
    expected = compute_expected_hash_column({"col_a": ["x", "y", "z"]}, ["col_a"], None)
    assert proc.returncode == 0, f"stderr was:\n{proc.stderr}"
    assert proc.stdout.strip() == str(expected), f"stdout was:\n{proc.stdout}"


def test_paid_featuregroup_snippet_builds_the_feature_and_credential(monkeypatch: pytest.MonkeyPatch) -> None:
    """The "From the example to a paid FeatureGroup" python block runs on its own and names the key handle."""
    content = _GUIDE_PATH.read_text(encoding="utf-8")
    section = _section(content, "## From the example to a paid FeatureGroup", ("\n## ",))
    match = re.search(r"```python\n(.*?)```", section, re.DOTALL)
    assert match is not None, "the paid-FeatureGroup section must contain a ```python block"
    monkeypatch.setenv("PII_KEY", "11" * 32)
    namespace: dict[str, Any] = {}
    exec(match.group(1), namespace)  # nosec
    assert "pii_key_handle" in namespace["feature"].options.group
    assert "pii-key" in namespace["access"].credentials
