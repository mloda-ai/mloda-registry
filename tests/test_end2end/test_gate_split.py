"""The gate env splits into a pytest part and a lint part that CI runs as parallel jobs.

Locally ``tox -e python3XX`` stays the whole gate: pytest, ``ruff format --check``, ``ruff check``,
``ruff check --preview --select PLW1514`` (unspecified-encoding), ``mypy --strict`` (once per target platform) and
``bandit``. The ``tests`` factor (``python3XX-tests``) selects only pytest and the ``lint`` factor
(``python3XX-lint``) only the lint steps, through tox 4 factor conditions on the shared ``[testenv]`` commands.
CI's ``build`` job runs both parts for every gate env, so the lint steps no longer sit on the critical path after
pytest.

tox.ini and ci.yaml are read as text (configparser for tox.ini, a small reader for the one matrix block),
and the factor conditions and the GitHub matrix are evaluated here rather than by running tox.
"""

from __future__ import annotations

import configparser
import itertools
import re
import shlex
from collections import Counter
from pathlib import Path

import pytest

from tests.toml_loader import load_toml
from tests.tox_ini import split_factor_condition
from tests.uv_lock import locked_version

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TOX_INI = _REPO_ROOT / "tox.ini"
_CI_WORKFLOW = _REPO_ROOT / ".github" / "workflows" / "ci.yaml"
_PACKAGES_TOML = _REPO_ROOT / "config" / "packages.toml"

_PYTEST = "pytest"
_MYPY_LINUX = "mypy --strict --platform linux"
_MYPY_WIN32 = "mypy --strict --platform win32"
_RUFF_ENCODING = "ruff check --preview --select PLW1514"
_LINT_STEPS = ("ruff format --check", "ruff check", _RUFF_ENCODING, _MYPY_LINUX, _MYPY_WIN32, "bandit")
_GATE_STEPS = (_PYTEST, *_LINT_STEPS)
_PARTS = ("tests", "lint")

_GATE_ENV = re.compile(r"python3\d+")
_MATRIX_EXPR = re.compile(r"\$\{\{\s*matrix\.(?P<key>[\w-]+)\s*\}\}")


def _tox() -> configparser.ConfigParser:
    parser = configparser.ConfigParser(interpolation=None)
    parser.read(_TOX_INI, encoding="utf-8")
    return parser


def _expand_env_name(name: str) -> list[str]:
    """Env names a (possibly generative) section name declares: "py3{11,12}-{a,b}" or "py3{11-12}"."""
    pieces = re.split(r"\{([^{}]*)\}", name)
    choices: list[list[str]] = []
    for index, piece in enumerate(pieces):
        if index % 2 == 0:
            choices.append([piece])
            continue
        alternatives: list[str] = []
        for item in (part.strip() for part in piece.split(",")):
            bounds = re.fullmatch(r"(\d+)-(\d+)", item)
            if bounds:
                alternatives.extend(str(n) for n in range(int(bounds.group(1)), int(bounds.group(2)) + 1))
            else:
                alternatives.append(item)
        choices.append(alternatives)
    return ["".join(combination) for combination in itertools.product(*choices)]


def _declared_envs() -> dict[str, str]:
    """Every env name tox.ini declares, mapped to the section that declares it."""
    declared: dict[str, str] = {}
    for section in _tox().sections():
        if section.startswith("testenv:"):
            for env in _expand_env_name(section.removeprefix("testenv:")):
                declared[env] = section
    return declared


def _gate_envs() -> list[str]:
    envs = sorted(env for env in _declared_envs() if _GATE_ENV.fullmatch(env))
    assert envs, "tox.ini declares no python3XX gate env"
    return envs


def _condition_holds(condition: str | None, factors: set[str]) -> bool:
    """tox 4 semantics: "," separates alternatives, "-" joins factors that must all hold, "!x" means x is absent."""
    if condition is None:
        return True
    return any(
        all(factor[1:] not in factors if factor.startswith("!") else factor in factors for factor in alt.split("-"))
        for alt in condition.split(",")
    )


def _step(command: str) -> str:
    """The gate step a command runs, or the raw command when it is none of them."""
    tokens = shlex.split(command)
    if tokens[:1] == ["pytest"] or (tokens[:2] == ["sh", "-c"] and re.search(r"\bpytest\b", tokens[2])):
        return _PYTEST
    if tokens[:2] == ["ruff", "format"] and "--check" in tokens:
        return "ruff format --check"
    if tokens[:2] == ["ruff", "check"] and "--preview" in tokens and "PLW1514" in tokens:
        return _RUFF_ENCODING
    if tokens[:2] == ["ruff", "check"]:
        return "ruff check"
    if tokens[:1] == ["mypy"] and "--strict" in tokens:
        platform = (
            tokens[tokens.index("--platform") + 1 : tokens.index("--platform") + 2] if "--platform" in tokens else []
        )
        if platform == ["linux"]:
            return _MYPY_LINUX
        if platform == ["win32"]:
            return _MYPY_WIN32
        return "mypy --strict"
    if tokens[:1] == ["bandit"]:
        return "bandit"
    return command


def _steps_run_by(env: str) -> list[str]:
    """The gate steps ``tox -e <env>`` runs, in order: its own commands, else the factor-filtered [testenv] ones."""
    parser = _tox()
    section = _declared_envs().get(env)
    own = section is not None and parser.has_option(section, "commands")
    commands = parser[section if own and section else "testenv"]["commands"]
    factors = set(env.split("-"))
    steps = []
    for line in commands.splitlines():
        if not line.strip():
            continue
        condition, command = split_factor_condition(line)
        if _condition_holds(condition, factors):
            steps.append(_step(command))
    return steps


def test_bare_gate_env_runs_every_gate_step() -> None:
    """``tox -e python3XX`` stays the full local gate."""
    for env in _gate_envs():
        assert Counter(_steps_run_by(env)) == Counter(_GATE_STEPS), (
            f"tox -e {env} must run each of {list(_GATE_STEPS)} exactly once, runs {_steps_run_by(env)}"
        )


def test_tests_factor_selects_only_pytest() -> None:
    """``tox -e python3XX-tests`` runs pytest and none of the lint steps."""
    for env in _gate_envs():
        steps = _steps_run_by(f"{env}-tests")
        assert steps == [_PYTEST], (
            f"tox -e {env}-tests must run only pytest, runs {steps}: prefix the lint lines of "
            "[testenv] commands with the factor condition '!tests: '"
        )


def test_lint_factor_selects_only_the_lint_steps() -> None:
    """``tox -e python3XX-lint`` runs every lint step and not pytest."""
    for env in _gate_envs():
        steps = _steps_run_by(f"{env}-lint")
        assert Counter(steps) == Counter(_LINT_STEPS), (
            f"tox -e {env}-lint must run each of {list(_LINT_STEPS)} exactly once, runs {steps}: prefix the "
            "pytest line of [testenv] commands with the factor condition '!lint: '"
        )


def test_split_parts_together_run_exactly_the_gate() -> None:
    """No gate step is lost or run twice when CI runs the two parts instead of the bare gate."""
    for env in _gate_envs():
        tests_steps = _steps_run_by(f"{env}-tests")
        lint_steps = _steps_run_by(f"{env}-lint")
        overlap = sorted(set(tests_steps) & set(lint_steps))
        assert not overlap, f"{env}-tests and {env}-lint both run {overlap}"
        assert Counter(tests_steps + lint_steps) == Counter(_steps_run_by(env)), (
            f"{env}-tests ({tests_steps}) plus {env}-lint ({lint_steps}) must run exactly what {env} runs "
            f"({_steps_run_by(env)})"
        )


def test_every_gate_env_declares_tests_and_lint_variants() -> None:
    """Each python3XX env has declared -tests and -lint envs, so ``tox -e python3XX-<part>`` resolves."""
    declared = _declared_envs()
    missing = [f"{env}-{part}" for env in _gate_envs() for part in _PARTS if f"{env}-{part}" not in declared]
    assert not missing, (
        f"tox.ini declares no {missing}: add a generative [testenv:python3{{11,...}}-{{tests,lint}}] section "
        "next to the per-version sections"
    )


def _job_text(name: str) -> str:
    """Text of the ci.yaml job ``name``, up to the next job."""
    match = re.search(
        rf"^  {name}:\n(.*?)(?=^  [\w-]+:\n|\Z)", _CI_WORKFLOW.read_text(encoding="utf-8"), re.MULTILINE | re.DOTALL
    )
    assert match is not None, f".github/workflows/ci.yaml has no '{name}' job"
    return match.group(1)


def _build_job() -> str:
    """Text of the ci.yaml ``build`` job, up to the next job."""
    return _job_text("build")


def _scalar(value: str) -> str:
    return value.strip().strip("\"'")


def _matrix_combinations() -> list[dict[str, str]]:
    """The build job's matrix combinations, expanded like GitHub does (axes product, then include).

    Reads only the subset the build matrix uses: axes as flow lists ("key: [a, b]") or block lists, and an
    ``include`` list of flat mappings.
    """
    job = _build_job()
    header = re.search(r"^(?P<indent>[ \t]*)matrix:[ \t]*\n", job, re.MULTILINE)
    assert header is not None, "the ci.yaml build job has no strategy matrix"
    lines: list[str] = []
    for line in job[header.end() :].splitlines():
        if not line.strip() or line.strip().startswith("#"):
            continue
        if len(line) - len(line.lstrip()) <= len(header.group("indent")):
            break
        lines.append(line)

    key_indent = len(lines[0]) - len(lines[0].lstrip())
    axes: dict[str, list[str]] = {}
    include: list[dict[str, str]] = []
    current = ""
    for line in lines:
        stripped = line.strip()
        if len(line) - len(line.lstrip()) == key_indent:
            current, _, value = stripped.partition(":")
            if current == "exclude":
                pytest.fail("the ci.yaml build matrix uses 'exclude', which this test's matrix reader does not model")
            if current != "include":
                axes[current] = [_scalar(item) for item in value.strip().strip("[]").split(",") if item.strip()]
        elif current == "include":
            if stripped.startswith("- "):
                include.append({})
                stripped = stripped[2:]
            key, _, value = stripped.partition(":")
            include[-1][key.strip()] = _scalar(value)
        else:
            axes[current].append(_scalar(stripped.removeprefix("- ")))

    if not axes:
        return [dict(entry) for entry in include]
    combinations = [dict(zip(axes, values)) for values in itertools.product(*axes.values())]
    originals = [dict(combination) for combination in combinations]
    for entry in include:
        # An include entry extends every original combination it does not overwrite, else it adds its own.
        targets = [
            combination
            for combination, original in zip(combinations, originals)
            if all(original.get(key, value) == value for key, value in entry.items())
        ]
        for combination in targets:
            combination.update(entry)
        if not targets:
            combinations.append(dict(entry))
    return combinations


def _tox_run_template() -> str:
    runs = re.findall(r"^\s*run:\s*tox -e (.+?)\s*$", _build_job(), re.MULTILINE)
    assert len(runs) == 1, f"expected one 'run: tox -e ...' step in the ci.yaml build job, found {runs}"
    return str(runs[0])


def _render(template: str, combination: dict[str, str]) -> str:
    missing = sorted({key for key in _MATRIX_EXPR.findall(template) if key not in combination})
    assert not missing, f"the build matrix combination {combination} has no {missing}"
    return _MATRIX_EXPR.sub(lambda match: combination[match.group("key")], template)


def test_ci_build_run_step_appends_the_part_factor() -> None:
    """The build job runs one part per job: ``tox -e <toxenv>-<part>``."""
    template = _tox_run_template()
    assert re.fullmatch(r"\$\{\{\s*matrix\.toxenv\s*\}\}-\$\{\{\s*matrix\.part\s*\}\}", template), (
        f"the ci.yaml build job runs 'tox -e {template}', expected 'tox -e ${{{{ matrix.toxenv }}}}-${{{{ matrix.part }}}}'"
    )


def test_ci_build_matrix_runs_both_parts_of_every_gate_env() -> None:
    """Every python3XX env in tox.ini runs as a tests job and a lint job, each exactly once."""
    template = _tox_run_template()
    combinations = _matrix_combinations()
    parts = [combination.get("part") for combination in combinations]
    assert all(part in _PARTS for part in parts), (
        f"every build matrix combination needs a 'part' in {list(_PARTS)}, got {parts}: add 'part: [tests, lint]'"
    )
    ran = sorted(_render(template, combination) for combination in combinations)
    expected = sorted(f"{env}-{part}" for env in _gate_envs() for part in _PARTS)
    assert ran == expected, f"the ci.yaml build job runs tox envs {ran}, expected {expected}"


def test_ci_build_matrix_python_version_matches_toxenv() -> None:
    """Each build job sets up the interpreter its toxenv names (python312 on 3.12)."""
    for combination in _matrix_combinations():
        toxenv = combination.get("toxenv", "")
        assert _GATE_ENV.fullmatch(toxenv), f"build matrix combination {combination} has no python3XX toxenv"
        expected = f"3.{toxenv.removeprefix('python3')}"
        assert combination.get("python-version") == expected, (
            f"build matrix combination {combination} must set python-version {expected!r} for {toxenv}"
        )


def test_ci_build_keeps_pytest_workers() -> None:
    """The tests part keeps its pytest-xdist worker count in CI."""
    assert re.search(r"^\s*PYTEST_WORKERS:\s*\S", _build_job(), re.MULTILINE), (
        "the ci.yaml build job no longer sets PYTEST_WORKERS for tox"
    )


def test_duckdb1_env_runs_every_gate_step() -> None:
    """``tox -e duckdb1`` inherits the [testenv] commands and runs the whole gate once."""
    assert Counter(_steps_run_by("duckdb1")) == Counter(_GATE_STEPS), (
        f"tox -e duckdb1 must run each of {list(_GATE_STEPS)} exactly once, runs {_steps_run_by('duckdb1')}"
    )


def test_duckdb1_env_installs_duckdb_1_and_asserts_the_major() -> None:
    """``commands_pre`` pins an exact duckdb 1.x, then asserts the installed major is 1."""
    section = _declared_envs().get("duckdb1")
    assert section is not None, "tox.ini declares no duckdb1 env"
    pre = [line.strip() for line in _tox()[section]["commands_pre"].splitlines() if line.strip()]
    installs = [index for index, line in enumerate(pre) if re.search(r"duckdb==1\.\d+\.\d+", line)]
    checks = [index for index, line in enumerate(pre) if "duckdb.__version__.startswith('1.')" in line]
    assert installs and checks, f"duckdb1 commands_pre must pin 'duckdb==1.x.y' and assert the major, has {pre}"
    assert installs[0] < checks[0], f"duckdb1 commands_pre must install duckdb before asserting its major: {pre}"


def test_ci_has_a_duckdb1_job_outside_the_build_matrix() -> None:
    """A separate ci.yaml job runs ``tox -e duckdb1``; the build job never names it."""
    assert re.search(r"^\s*run:\s*tox -e duckdb1\s*$", _job_text("duckdb1"), re.MULTILINE), (
        "the ci.yaml duckdb1 job has no 'run: tox -e duckdb1' step"
    )
    assert "duckdb1" not in _build_job(), "the ci.yaml build job must not name duckdb1: it has its own job"


def test_no_pyarrow_env_syncs_without_pyarrow_and_fails_on_errors() -> None:
    """The no-pyarrow env installs the frozen workspace minus pyarrow and does not ignore errors."""
    section = _declared_envs().get("no-pyarrow")
    assert section is not None, "tox.ini declares no no-pyarrow env"
    env = _tox()[section]
    flags = env.get("uv_sync_flags", "").split()
    for flag in ("--frozen", "--all-packages"):
        assert flag in flags, f"no-pyarrow uv_sync_flags must contain {flag}, has {flags}"
    assert "--no-install-package pyarrow" in " ".join(flags), f"no-pyarrow must skip installing pyarrow: {flags}"
    assert env.get("ignore_errors", "").strip() == "false", "no-pyarrow must set 'ignore_errors = false'"


def test_no_pyarrow_env_asserts_pyarrow_absent_then_runs_the_python_dict_suites() -> None:
    """The commands check pyarrow is missing, then run the test_python_dict.py and test_python_dict_*.py files."""
    section = _declared_envs().get("no-pyarrow")
    assert section is not None, "tox.ini declares no no-pyarrow env"
    commands = [line.strip() for line in _tox()[section].get("commands", "").splitlines() if line.strip()]
    checks = [i for i, line in enumerate(commands) if "find_spec(" in line and "pyarrow" in line and "is None" in line]
    runs = [
        i
        for i, line in enumerate(commands)
        if "pytest" in line
        and '-o "python_files=test_python_dict.py test_python_dict_*.py"' in line
        and "mloda/community/feature_groups/data_operations" in line
    ]
    assert checks and runs, (
        f"no-pyarrow commands need a find_spec('pyarrow') is None check and a pytest run: {commands}"
    )
    assert checks[0] < runs[0], f"no-pyarrow must assert pyarrow is absent before running pytest: {commands}"


def test_ci_has_a_no_pyarrow_job_outside_the_build_matrix() -> None:
    """A separate ci.yaml job runs ``tox -e no-pyarrow``; the build job never names it."""
    assert re.search(r"^\s*run:\s*tox -e no-pyarrow\s*$", _job_text("no-pyarrow"), re.MULTILINE), (
        "the ci.yaml no-pyarrow job has no 'run: tox -e no-pyarrow' step"
    )
    assert "no-pyarrow" not in _build_job(), "the ci.yaml build job must not name no-pyarrow: it has its own job"


_PYARROW_FLOOR = re.compile(r"pyarrow>=(\d+(?:\.\d+)*)")


def _data_operations_pyarrow_floor() -> str:
    """The lowest ``pyarrow>=`` floor the data-operation packages declare (binary-model extras need newer Arrow)."""
    packages = load_toml(_PACKAGES_TOML)["packages"]
    floors: set[tuple[int, ...]] = set()
    for package in packages.values():
        if "/data_operations" not in package.get("path", ""):
            continue
        requirements = [dep for deps in package.get("optional_dependencies", {}).values() for dep in deps]
        for requirement in requirements:
            match = _PYARROW_FLOOR.fullmatch(requirement)
            if match:
                floors.add(tuple(int(part) for part in match.group(1).split(".")))
    assert floors, "config/packages.toml declares no pyarrow floor for the data-operation packages"
    return ".".join(str(part) for part in min(floors))


def _pyarrow14_section() -> configparser.SectionProxy:
    section = _declared_envs().get("pyarrow14")
    assert section is not None, "tox.ini declares no pyarrow14 env"
    return _tox()[section]


def _pyarrow14_deps() -> dict[str, str]:
    """``deps`` of the pyarrow14 env as ``name -> specifier text`` (``==1.2`` gives ``{"name": "==1.2"}``)."""
    deps: dict[str, str] = {}
    for line in _pyarrow14_section().get("deps", "").splitlines():
        if line.strip():
            match = re.fullmatch(r"([A-Za-z0-9_.-]+)\s*(.*)", line.strip())
            assert match is not None, f"unparseable pyarrow14 dep {line!r}"
            deps[match.group(1)] = match.group(2)
    return deps


def _pyarrow14_commands_pre() -> list[str]:
    return [line.strip() for line in _pyarrow14_section().get("commands_pre", "").splitlines() if line.strip()]


def _uv_option_values(tokens: list[str], option: str) -> list[str]:
    return [tokens[i + 1] for i, token in enumerate(tokens[:-1]) if token == option]


def _pyarrow14_uv_line(prefix: tuple[str, ...]) -> tuple[int, list[str]]:
    """Index and shlex tokens of the one ``commands_pre`` line that starts with ``prefix``."""
    pre = _pyarrow14_commands_pre()
    found = [(i, shlex.split(line)) for i, line in enumerate(pre) if tuple(shlex.split(line)[: len(prefix)]) == prefix]
    assert len(found) == 1, f"pyarrow14 commands_pre needs exactly one '{' '.join(prefix)}' line, has {pre}"
    return found[0]


def test_pyarrow14_env_pins_the_declared_pyarrow_floor() -> None:
    """``deps`` pins pyarrow exactly to the lowest floor the data-operation packages declare."""
    floor = _data_operations_pyarrow_floor()
    assert _pyarrow14_deps().get("pyarrow") == f"=={floor}", (
        f"pyarrow14 must pin 'pyarrow=={floor}', has {_pyarrow14_deps().get('pyarrow')!r}"
    )


def test_pyarrow14_env_installs_only_pyarrow_and_numpy_through_tox() -> None:
    """tox installs just the two deliberate deviations, each pinned with ``==``, and not the package itself."""
    deps = _pyarrow14_deps()
    assert set(deps) == {"pyarrow", "numpy"}, f"pyarrow14 deps must name only pyarrow and numpy, has {sorted(deps)}"
    unpinned = {name: spec for name, spec in deps.items() if not re.fullmatch(r"==\d[\w.]*", spec)}
    assert not unpinned, f"pyarrow14 must pin '<name>==x.y.z', has {unpinned}"
    assert _pyarrow14_section().get("skip_install", "").strip() == "true", "pyarrow14 must set 'skip_install = true'"


def test_pyarrow14_env_installs_under_constraints_exported_from_uv_lock() -> None:
    """``commands_pre`` exports the whole lock, then makes the only install, with ``-c`` on that file."""
    export_index, export = _pyarrow14_uv_line(("uv", "export"))
    install_index, install = _pyarrow14_uv_line(("uv", "pip", "install"))
    pre = _pyarrow14_commands_pre()
    assert export_index < install_index, f"pyarrow14 must export the lock before installing: {pre}"
    commands = [line.strip() for line in _pyarrow14_section().get("commands", "").splitlines() if line.strip()]
    late = [line for line in commands if shlex.split(line)[:3] == ["uv", "pip", "install"]]
    assert not late, f"pyarrow14 commands must not install outside the lock constraints: {late}"
    for flag in ("--frozen", "--all-packages", "--all-extras", "--no-emit-workspace"):
        assert flag in export, f"pyarrow14 'uv export' must pass {flag}: {pre[export_index]}"
    assert "--no-hashes" not in export, f"pyarrow14 'uv export' must keep hashes: {pre[export_index]}"
    assert set(_uv_option_values(export, "--no-emit-package")) == set(_pyarrow14_deps()), (
        f"pyarrow14 'uv export' must drop exactly the packages named in deps {sorted(_pyarrow14_deps())}: "
        f"{pre[export_index]}"
    )
    outputs = _uv_option_values(export, "-o")
    assert len(outputs) == 1, f"pyarrow14 'uv export' needs one '-o <file>': {pre[export_index]}"
    assert _uv_option_values(install, "-c") == outputs, (
        f"pyarrow14 'uv pip install' must pass '-c {outputs[0]}': {pre[install_index]}"
    )


def test_pyarrow14_constrained_install_names_only_locked_packages_without_versions() -> None:
    """The install line pins nothing itself and names only locked packages."""
    install_index, install = _pyarrow14_uv_line(("uv", "pip", "install"))
    line = _pyarrow14_commands_pre()[install_index]
    assert _uv_option_values(install, "-e") == ["."], (
        f"pyarrow14 'uv pip install' must install the workspace with '-e .': {line}"
    )
    tokens = install[3:]
    names: list[str] = []
    skip = False
    for token in tokens:
        if skip:
            skip = False
        elif token in ("--python", "-c", "-e"):
            skip = True
        else:
            names.append(token)
    bare = [name for name in names if re.fullmatch(r"[A-Za-z0-9_.-]+", name)]
    assert names and bare == names, f"pyarrow14 'uv pip install' must name bare packages only, has {names}"
    assert set(names) == {"pytest", "pytest-xdist", "pytz", "tzdata"}, (
        f"pyarrow14 'uv pip install' must install exactly pytest, pytest-xdist, pytz and tzdata, has {names}"
    )
    for name in names:
        locked_version(name)


def test_pyarrow14_downloads_the_timezone_database_after_install_and_points_pytest_at_it() -> None:
    """commands_pre runs scripts/pyarrow_tzdb.py on a directory after the install, and setenv exports that directory."""
    install_index, _ = _pyarrow14_uv_line(("uv", "pip", "install"))
    pre = _pyarrow14_commands_pre()
    found = [
        (i, shlex.split(line))
        for i, line in enumerate(pre)
        if shlex.split(line)[:2] == ["python", "scripts/pyarrow_tzdb.py"]
    ]
    assert len(found) == 1, (
        f"pyarrow14 commands_pre needs exactly one 'python scripts/pyarrow_tzdb.py <dir>' line, has {pre}"
    )
    index, tokens = found[0]
    assert index > install_index, f"pyarrow14 must run pyarrow_tzdb.py after the install: {pre}"
    assert len(tokens) == 3, f"pyarrow14 pyarrow_tzdb.py line takes exactly one directory: {pre[index]}"
    setenv = {}
    for line in _pyarrow14_section().get("setenv", "").splitlines():
        if "=" in line:
            key, _, value = line.partition("=")
            setenv[key.strip()] = value.strip()
    assert setenv.get("MLODA_PYARROW_TZDB") == tokens[2], (
        f"pyarrow14 setenv MLODA_PYARROW_TZDB must equal the pyarrow_tzdb.py directory {tokens[2]!r}, has {setenv}"
    )


def test_pyarrow14_env_asserts_the_pyarrow_version_before_pytest() -> None:
    """The commands assert the installed pyarrow version, then run pytest."""
    commands = [line.strip() for line in _pyarrow14_section().get("commands", "").splitlines() if line.strip()]
    floor = _data_operations_pyarrow_floor()
    checks = [i for i, line in enumerate(commands) if "pyarrow.__version__" in line and f"'{floor}'" in line]
    runs = [i for i, line in enumerate(commands) if line.startswith("pytest")]
    assert checks and runs, f"pyarrow14 commands need a pyarrow.__version__ == '{floor}' check and a pytest run"
    assert checks[0] < runs[0], f"pyarrow14 must assert the pyarrow version before pytest: {commands}"


def test_pyarrow14_env_fails_on_errors() -> None:
    assert _pyarrow14_section().get("ignore_errors", "").strip() == "false", (
        "pyarrow14 must set 'ignore_errors = false'"
    )


def test_ci_has_a_pyarrow14_job_outside_the_build_matrix() -> None:
    """A separate ci.yaml job runs ``tox -e pyarrow14``; the build job never names it."""
    assert re.search(r"^\s*run:\s*tox -e pyarrow14\s*$", _job_text("pyarrow14"), re.MULTILINE), (
        "the ci.yaml pyarrow14 job has no 'run: tox -e pyarrow14' step"
    )
    assert "pyarrow14" not in _build_job(), "the ci.yaml build job must not name pyarrow14: it has its own job"


_OTEL_ENVS = ("otel130", "otel137")
_OTEL_SUITES = (
    "mloda/community/extenders/otel",
    "mloda/community/extenders/shared",
    "mloda/testing/tests/test_extenders.py",
    "mloda/testing/tests/test_extenders_otel.py",
    "tests/test_end2end/test_otel_child_bootstrap_multiprocessing.py",
    "tests/test_end2end/test_openlineage_trace_link.py",
    "tests/test_end2end/test_openlineage_sdk_defaults_multiprocessing.py",
)
_OTEL_AUDIT_SUITE = "mloda/enterprise/extenders/audit"


def _declared_floor(requirements: list[str], name: str) -> str:
    """The ``name>=`` floor among ``requirements`` as a three-part release ("1.30" gives "1.30.0")."""
    floors = [match.group(1) for dep in requirements if (match := re.match(rf"{re.escape(name)}>=([\d.]+)", dep))]
    assert len(floors) == 1, f"expected one '{name}>=' requirement in config/packages.toml, has {requirements}"
    parts = floors[0].split(".")
    return ".".join(parts + ["0"] * (3 - len(parts)))


def _otel_minimums(env: str) -> dict[str, str]:
    """The opentelemetry versions ``env`` must pin, from config/packages.toml."""
    packages = load_toml(_PACKAGES_TOML)["packages"]
    if env == "otel130":
        api = _declared_floor(packages["mloda-community-otel"]["dependencies"], "opentelemetry-api")
        sdk = _declared_floor(packages["mloda-testing"]["optional_dependencies"]["otel"], "opentelemetry-sdk")
    else:
        api = _declared_floor(packages["mloda-enterprise"]["optional_dependencies"]["otel"], "opentelemetry-api")
        sdk = api
    return {"opentelemetry-api": api, "opentelemetry-sdk": sdk}


def _otel_section(env: str) -> configparser.SectionProxy:
    section = _declared_envs().get(env)
    assert section is not None, f"tox.ini declares no {env} env: add [testenv:otel{{130,137}}]"
    return _tox()[section]


def _otel_lines(env: str, option: str) -> list[str]:
    """Lines of ``option`` that ``tox -e <env>`` runs: continuations joined, factor conditions applied."""
    text = re.sub(r"\\\n\s*", " ", _otel_section(env).get(option, ""))
    conditioned = [split_factor_condition(line) for line in text.splitlines() if line.strip()]
    return [command for condition, command in conditioned if _condition_holds(condition, set(env.split("-")))]


@pytest.mark.parametrize("env", _OTEL_ENVS)
def test_otel_env_installs_the_declared_minimums_reproducibly(env: str) -> None:
    """The one ``uv pip install`` line pins api and sdk to their floors, with a fixed ``--exclude-newer`` date."""
    pre = _otel_lines(env, "commands_pre")
    installs = [tokens for line in pre if (tokens := shlex.split(line))[:3] == ["uv", "pip", "install"]]
    assert len(installs) == 1, f"{env} commands_pre needs exactly one 'uv pip install' line, has {pre}"
    for name, version in _otel_minimums(env).items():
        assert f"{name}=={version}" in installs[0], f"{env} must pin '{name}=={version}', has {installs[0]}"
    dates = _uv_option_values(installs[0], "--exclude-newer")
    assert len(dates) == 1 and re.fullmatch(r"\d{4}-\d{2}-\d{2}", dates[0]), (
        f"{env} 'uv pip install' needs one '--exclude-newer YYYY-MM-DD', has {installs[0]}"
    )


@pytest.mark.parametrize("env", _OTEL_ENVS)
def test_otel_env_asserts_the_installed_versions_before_pytest(env: str) -> None:
    """The commands check the installed versions through importlib.metadata, then run pytest."""
    commands = _otel_lines(env, "commands")
    versions = _otel_minimums(env).values()
    checks = [
        i
        for i, line in enumerate(commands)
        if line.startswith("python -c")
        and "importlib.metadata" in line
        and "assert" in line
        and all(version in line for version in versions)
    ]
    runs = [i for i, line in enumerate(commands) if _step(line) == _PYTEST]
    assert checks and runs, f"{env} commands need an importlib.metadata check of {list(versions)} and a pytest run"
    assert checks[0] < runs[0], f"{env} must assert the installed versions before pytest: {commands}"


@pytest.mark.parametrize("env", _OTEL_ENVS)
def test_otel_env_runs_the_opentelemetry_suites_and_fails_on_errors(env: str) -> None:
    """pytest covers every OpenTelemetry suite; the audit suite only on otel137, its floor being higher."""
    assert _otel_section(env).get("ignore_errors", "").strip() == "false", f"{env} must set 'ignore_errors = false'"
    absent = [path for path in (*_OTEL_SUITES, _OTEL_AUDIT_SUITE) if not (_REPO_ROOT / path).exists()]
    assert not absent, f"listed suites no longer exist in the repo: {absent}"
    targets = [
        token
        for line in _otel_lines(env, "commands")
        if _step(line) == _PYTEST
        for token in shlex.split(line)[1:]
        if not token.startswith("-")
    ]
    covered = {
        path for path in (*_OTEL_SUITES, _OTEL_AUDIT_SUITE) if any(Path(path).is_relative_to(t) for t in targets)
    }
    expected = set(_OTEL_SUITES) | ({_OTEL_AUDIT_SUITE} if env == "otel137" else set())
    assert covered == expected, (
        f"{env} pytest lines miss {sorted(expected - covered)} and must not run {sorted(covered - expected)}"
    )


def test_ci_has_an_otel_minimum_job_outside_the_build_matrix() -> None:
    """A separate ci.yaml job runs both otel envs; the build job never names them."""
    assert re.search(r"^\s*run:\s*tox -e otel130,otel137\s*$", _job_text("otel-minimum"), re.MULTILINE), (
        "the ci.yaml otel-minimum job has no 'run: tox -e otel130,otel137' step"
    )
    named = [env for env in _OTEL_ENVS if env in _build_job()]
    assert not named, f"the ci.yaml build job must not name {named}: they have their own job"
