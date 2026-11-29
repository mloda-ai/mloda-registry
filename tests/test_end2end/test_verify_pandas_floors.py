"""Tests that scripts/verify_pandas_floors.py runs each pandas suite at its declared pandas floor, and that the tox
env and the CI job run it."""

from __future__ import annotations

import re
import subprocess  # nosec
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from tests.ci_workflow import job_text, locked_version
from tests.recording_run import recording_run
from tests.script_loader import load_script, version_tuple
from tests.toml_loader import load_toml
from tests.tox_ini import tox_block, tox_deps

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "verify_pandas_floors.py"
_PACKAGES_CONFIG = _REPO_ROOT / "config" / "packages.toml"

_HELD_NUMPY = "1.26.4"


def _script() -> ModuleType:
    assert _SCRIPT_PATH.exists(), f"{_SCRIPT_PATH} is missing"
    return load_script("verify_pandas_floors", _SCRIPT_PATH)


def _fn(name: str) -> Callable[..., Any]:
    fn: Callable[..., Any] | None = getattr(_script(), name, None)
    assert callable(fn), f"verify_pandas_floors.{name} must be a callable"
    return fn


def _packages() -> dict[str, dict[str, Any]]:
    packages: dict[str, dict[str, Any]] = load_toml(_PACKAGES_CONFIG)["packages"]
    return packages


def _entry(*requirements: str) -> dict[str, Any]:
    return {"path": "x", "optional_dependencies": {"pandas": list(requirements)}}


def _pandas_leaves() -> list[tuple[str, dict[str, Any]]]:
    script = _script()
    return [(n, e) for n, e in script.leaf_packages(_packages()) if "pandas" in e.get("optional_dependencies", {})]


def _flat(command: list[str]) -> str:
    return " ".join(command)


def test_pandas_specifier_reads_only_the_pandas_requirement() -> None:
    specifier = _fn("pandas_specifier")
    assert specifier(_entry("pandas")) == ""
    assert specifier(_entry("pandas>=2.1")) == ">=2.1"
    assert specifier(_entry("pyarrow>=14", "pandas>=2")) == ">=2"
    assert specifier(_entry("pandas", "pyarrow")) == ""


def test_pandas_specifier_is_none_without_a_pandas_extra() -> None:
    assert _fn("pandas_specifier")({"path": "x", "optional_dependencies": {"polars": ["polars"]}}) is None
    assert _fn("pandas_specifier")({"path": "x"}) is None


@pytest.mark.parametrize("requirement", ["pandas<3", "pandas~=2.1", "pandas!=2.0", "pandas>=2,<3"])
def test_pandas_specifier_rejects_anything_but_bare_or_a_single_floor(requirement: str) -> None:
    with pytest.raises(ValueError):
        _fn("pandas_specifier")(_entry(requirement))


def test_pandas_specifier_rejects_a_pandas_extra_without_a_pandas_requirement() -> None:
    with pytest.raises(ValueError):
        _fn("pandas_specifier")(_entry("pyarrow>=14"))


def test_floor_groups_put_each_pandas_leaf_in_the_group_of_its_declared_specifier() -> None:
    script = _script()
    groups = script.floor_groups(_packages())

    leaves = _pandas_leaves()
    assert leaves
    for name, entry in leaves:
        tests_dir = str(_REPO_ROOT / entry["path"] / "tests")
        homes = [spec for spec, dirs in groups.items() if tests_dir in {str(d) for d in dirs}]
        assert homes == [script.pandas_specifier(entry)], name
    assert sum(len(dirs) for dirs in groups.values()) == len(leaves)


def test_floor_groups_list_bare_first_then_ascending_floors() -> None:
    specs = list(_fn("floor_groups")(_packages()))

    assert specs[0] == ""
    floors = [version_tuple(spec[2:]) for spec in specs[1:]]
    assert floors == sorted(floors)
    assert len(set(specs)) == len(specs)


def test_floor_groups_reject_a_leaf_without_a_pandas_suite_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    script = _script()
    leaf = tmp_path / "base" / "leaf"
    (leaf / "tests").mkdir(parents=True)
    (leaf / "manifest.py").write_text("")
    (leaf / "tests" / "test_polars.py").write_text("")
    for scope in (vars(script), script.leaf_packages.__globals__):
        monkeypatch.setitem(scope, "REPO_ROOT", tmp_path)
    config = {
        "mloda-community-data-operations": {"path": "base"},
        "leaf": {"path": "base/leaf", "optional_dependencies": {"pandas": ["pandas"]}},
    }

    with pytest.raises(ValueError):
        script.floor_groups(config)


def test_install_commands_pin_pandas_for_a_floor_and_hold_numpy() -> None:
    commands = [_flat(c) for c in _fn("install_commands")(">=2.1", _HELD_NUMPY)]

    assert len(commands) == 1
    assert commands[0].startswith("uv pip install")
    assert "--python " + sys.executable in commands[0]
    assert "pandas==2.1" in commands[0] and f"numpy=={_HELD_NUMPY}" in commands[0]
    assert "--only-binary :all:" in commands[0]


def test_install_commands_uninstall_then_resolve_lowest_for_bare() -> None:
    commands = [_flat(c) for c in _fn("install_commands")("", _HELD_NUMPY)]

    assert len(commands) == 2
    assert commands[0].startswith("uv pip uninstall") and "pandas" in commands[0]
    assert "--python " + sys.executable in commands[0]
    assert commands[1].startswith("uv pip install")
    assert "--resolution lowest-direct" in commands[1] and "--only-binary :all:" in commands[1]
    assert "pandas" in commands[1] and f"numpy=={_HELD_NUMPY}" in commands[1]
    assert "pandas==" not in commands[1]


def _version_run(
    calls: list[tuple[list[str], dict[str, Any]]], version: str, fail_on: str | None = None
) -> Callable[..., subprocess.CompletedProcess[str]]:
    inner = recording_run(calls, fail_on=fail_on)

    def fake_run(command: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        result = inner(command, *args, **kwargs)
        if result.returncode == 0 and "pandas.__version__" in _flat(command):
            return subprocess.CompletedProcess(command, 0, version + "\n", "")
        return result

    return fake_run


def test_verify_group_installs_from_an_isolated_cwd_then_runs_pytest_from_the_repo_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    script = _script()
    calls: list[tuple[list[str], dict[str, Any]]] = []
    monkeypatch.setenv("PYTEST_WORKERS", "3")
    monkeypatch.setattr(subprocess, "run", _version_run(calls, "2.1"))
    suite = str(tmp_path / "leaf" / "tests")

    assert script.verify_group(">=2.1", [suite]) is None

    install = next(k for c, k in calls if _flat(c).startswith("uv pip install"))
    assert Path(install["cwd"]) != _REPO_ROOT
    pytest_command, pytest_kwargs = next((c, k) for c, k in calls if "-m pytest" in _flat(c))
    assert Path(pytest_kwargs["cwd"]) == _REPO_ROOT
    assert "-n 3 --dist worksteal" in _flat(pytest_command)
    assert "python_files=test_pandas.py test_pandas_*.py" in " ".join(pytest_command)
    assert suite in pytest_command


def test_verify_group_fails_when_pandas_does_not_import(monkeypatch: pytest.MonkeyPatch) -> None:
    script = _script()
    calls: list[tuple[list[str], dict[str, Any]]] = []
    monkeypatch.setattr(subprocess, "run", recording_run(calls, fail_on="pandas.__version__"))

    error = script.verify_group(">=2.1", ["suite"])

    assert error is not None and "probe exploded" in error
    assert not any("-m pytest" in _flat(c) for c, _ in calls), "pytest must not run on a broken install"


def test_verify_group_fails_when_the_install_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    script = _script()
    calls: list[tuple[list[str], dict[str, Any]]] = []
    monkeypatch.setattr(subprocess, "run", recording_run(calls, fail_on="uv pip install"))

    error = script.verify_group(">=2.1", ["suite"])

    assert error is not None and "install" in error
    assert not any("-m pytest" in _flat(c) for c, _ in calls), "pytest must not run after a failed install"


def test_verify_group_fails_when_the_installed_version_is_not_the_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    script = _script()
    calls: list[tuple[list[str], dict[str, Any]]] = []
    monkeypatch.setattr(subprocess, "run", _version_run(calls, "2.2.3"))

    error = script.verify_group(">=2.1", ["suite"])

    assert error is not None and "2.1" in error and "2.2.3" in error
    assert not any("-m pytest" in _flat(c) for c, _ in calls)


def test_verify_group_reports_a_failing_pytest_run(monkeypatch: pytest.MonkeyPatch) -> None:
    script = _script()
    monkeypatch.setattr(subprocess, "run", _version_run([], "", fail_on="-m pytest"))

    assert script.verify_group("", ["suite"]) is not None


def test_main_runs_every_group_after_one_fails(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    script = _script()
    monkeypatch.setenv("TOX_ENV_NAME", "pandas-floors")
    expected = list(script.floor_groups(_packages()))
    assert len(expected) > 1
    ran: list[str] = []

    def fake_verify(specifier: str, dirs: Any) -> str | None:
        ran.append(specifier)
        return f"group {specifier} failed: boom" if specifier == expected[0] else None

    monkeypatch.setattr(script, "verify_group", fake_verify)

    assert script.main() == 1
    assert ran == expected
    assert "boom" in capsys.readouterr().out


def test_main_returns_zero_when_every_group_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    script = _script()
    monkeypatch.setenv("TOX_ENV_NAME", "pandas-floors")
    monkeypatch.setattr(script, "verify_group", lambda specifier, dirs: None)

    assert script.main() == 0


def test_main_refuses_to_run_outside_the_pandas_floors_tox_env(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    script = _script()
    ran: list[str] = []
    monkeypatch.delenv("TOX_ENV_NAME", raising=False)
    monkeypatch.setattr(script, "verify_group", lambda specifier, dirs: ran.append(specifier))

    assert script.main() == 1
    assert not ran
    assert "tox -e pandas-floors" in capsys.readouterr().out


def test_tox_env_runs_the_script_on_python311_with_exact_pins() -> None:
    block = tox_block("pandas-floors")
    assert re.search(r"^basepython\s*=\s*python3\.11$", block, re.MULTILINE)
    assert re.search(r"^runner\s*=\s*uv-venv-runner$", block, re.MULTILINE)
    assert re.search(r"^usedevelop\s*=\s*true$", block, re.MULTILINE)
    assert re.search(r"^ignore_errors\s*=\s*false$", block, re.MULTILINE)
    assert re.search(r"^extras\s*=\s*$", block, re.MULTILINE)
    assert re.search(r"^[^\n#]*python scripts/verify_pandas_floors\.py\s*$", block, re.MULTILINE)
    deps = tox_deps("pandas-floors")
    assert "numpy==1.26.4" in deps and "pyarrow==25.0.0" in deps
    for package in ("mloda", "pytest", "pytest-xdist", "pytz", "python-dateutil", "six", "tzdata"):
        assert f"{package}=={locked_version(package)}" in deps, package
    assert not any(dep.startswith("pandas") for dep in deps)


def test_ci_runs_the_pandas_floors_job_on_python311_outside_the_build_matrix() -> None:
    job = job_text("pandas-floors")
    assert re.search(r'python-version:\s*"3\.11"', job)
    assert re.search(r"^\s*run:\s*tox -e pandas-floors\s*$", job, re.MULTILINE)
    build = job_text("build")
    assert "pandas-floors" not in build
