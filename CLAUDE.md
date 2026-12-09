# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

**Keep in sync:** `AGENTS.md` is a 1:1 copy of this file. When you change one, update the other so tool-agnostic agents and Claude see identical guidance.

**Core mloda project:** https://github.com/mloda-ai/mloda | **Docs:** https://mloda-ai.github.io/mloda/

**Skills available:**
- `/mloda-plugins` - Plugin development guides with decision trees for FeatureGroups, ComputeFrameworks, and Extenders
- `/mloda-core` - Core library source code and docs (uses `MLODA_PATH` env var or online fallback)

**IMPORTANT:** See [Plugin Development Guides](#plugin-development-guides) - these are practical how-to guides for development, whereas the docs describe mloda conceptually. Read `docs/guides/` frequently when working on plugin code.

## TDD Orchestrator Role

**CRITICAL**: The main agent now serves as a TDD Orchestrator and NEVER implements code directly. Instead:

- **Orchestration Only**: Coordinate Test-Driven Development cycles between specialized agents
- **No Code Implementation**: NEVER write implementation code or tests directly
- **Agent Delegation**: Use Red Agent for test writing, Green Agent for implementation

## TDD Workflow

1. **Red Phase**: Delegate to Red Agent to write failing tests for the requirement
2. **Validation**: Verify tests fail for the right reasons
3. **Green Phase**: Delegate to Green Agent for minimal implementation
4. **Validation**: Ensure tests pass and no regressions
5. **Repeat**: Continue cycle for next requirement

A test-only refactor or a behavior-pinning test is green on arrival: brief the Red Agent in **Green-on-Arrival Mode** (`.claude/agents/red-agent.md`), skip the Green Phase, and check afterwards with `git status` that it changed only test code.

## CFW Backend Rejection over Python Fallback

When a compute framework backend cannot natively support an input or operation, reject it up-front with a clear `ValueError` rather than computing the result in Python inside the backend module. Both Red and Green agents must follow this rule (see `.claude/agents/green-agent.md` "CFW Backend Rules" for the full statement, rationale, and precedents; the Red agent writes a rejection test, not a fallback test). Reviewers should enforce it as well.

## Deadlock Protection

**CRITICAL**: If Red or Green agents get stuck or fail repeatedly:

1. **Detect Deadlock**: If an agent fails the same task 2+ times, STOP immediately
2. **Do NOT Loop**: Never retry the same failing operation more than twice
3. **Report to User**: Explain what failed, what was attempted, and request guidance
4. **User Decision**: Let the user decide whether to:
   - Modify the approach
   - Update agent instructions
   - Manually intervene
   - Skip the problematic step

**Never continue TDD cycles if agents are stuck** - this wastes resources and indicates a fundamental issue that requires human intervention.

## Avoid Duplication

- Before creating any new code, search the codebase for existing implementations that solve the same or a similar problem.
- If similar logic already exists, reuse it: extend, parameterise, or refactor the existing code rather than duplicating it.
- Never copy-paste blocks of code across files. If the same logic is needed in multiple places, extract it into a shared module, function, or utility.

## Follow Existing Conventions

- Before writing or modifying code (including tests), read surrounding files to understand the existing conventions (naming, formatting, structure, comments, indentation).
- Match the style of the repository by default. Only introduce new patterns, naming conventions, or structural choices when explicitly requested or when the feature genuinely requires it.
- If the repo uses specific file naming schemes (e.g. numbered prefixes, grouped by concern), follow the same scheme.
- For tests specifically, follow the existing test structure, assertion style, naming patterns, and strategies (e.g. mocking, stubbing, fixtures, test data setup) rather than introducing new ones.

## Git Commits

- No agent should add `Co-Authored-By` lines or any other commit authorship attribution.

## Project Practices

`tox` is the gate. It runs `pytest -n {env:PYTEST_WORKERS:2} --dist worksteal` (default 2 workers, no timeout), then `ruff format --check --line-length 120 .`, `ruff check .`, `ruff check --preview --select PLW1514 .` (explicit text encodings), `mypy --strict --ignore-missing-imports` (twice, for `--platform linux` and `--platform win32`), and `bandit -c pyproject.toml -r -q` with an explicit `-x` list of anchored globs replacing bandit's built-in default excludes (see `tox.ini`). Every step runs even if an earlier one fails, and any failure fails the env. `tox -e python3XX-tests` runs the pytest part alone and `tox -e python3XX-lint` the lint steps alone; CI runs them as parallel jobs, while `tox -e python3XX` stays the full local gate. All of these must pass before a PR is mergeable.

- **Python**: supported range is `>=3.11`; tox envs cover `python311`, `python312`, `python313`, `python314`.
- **Type hints**: use modern forms (`list[str]`, `dict[str, int]`, `X | None`). Ruff enforces this via `UP006`, `UP007`, and `UP045` (selected in `pyproject.toml`, which also pins ruff's pre-0.16 default rule set).
- **Formatting**: ruff format with line length 120.
- **Text encoding**: pass an explicit `encoding` to `open`, `read_text` and `write_text` (`"utf-8"` unless the format says otherwise). The gate's `PLW1514` command reports a missing one only for `open` and for receivers ruff can type as `pathlib.Path`. `tests/test_end2end/test_explicit_text_encoding.py` additionally flags `read_text`/`write_text` on any receiver and text-mode `subprocess` calls without one.
- **Tests**: parallel-safe (pytest-xdist). Per-package envs are available for isolated runs: `tox -e testing`, `tox -e community-example`, `tox -e registry`, `tox -e enterprise-example`, `tox -e binary-model`.
- **Supply chain**: `[tool.uv] exclude-newer = "7 days"` in `pyproject.toml` defers new dependency releases by 7 days. The `exclude-newer-package` exemptions for `mloda`, `uv`, `mloda-example-binary`, and `mloda-anonymizer-binary` permit releases within that window because `mloda`, `mloda-example-binary`, and `mloda-anonymizer-binary` (wheels from the sibling `mloda-binary-wrapper` repo, optional extras, see `docs/guides/feature-group-patterns/29-binary-backed-features.md`) are first-party and `uv` is the resolver itself. Those exempt packages rest on the hashes pinned in `uv.lock` and the gate's `--frozen` install. Do not edit this without a reason.
- **Relocking**: relock `uv.lock` with the uv the release job pins in `.github/workflows/release.yaml`: `uv tool run --from "uv==0.13.5" uv lock`. A different uv version can also rewrite unrelated lock lines. See `docs/packaging.md`.
- **Auto-generated `pyproject.toml`**: per-package `pyproject.toml` files are generated: edit `config/shared.toml` (version, authors, urls) or `config/packages.toml` (per-package), then run `python scripts/generate_pyproject.py`. Never edit them directly. A published package's `README.md` is generated the same way unless it sets `has_readme = true`. The root `pyproject.toml` is hand-maintained except its `[tool.uv.workspace]` members and `mloda` core dependency. See `docs/packaging.md`.
- **Commits**: use [Conventional Commits](https://www.conventionalcommits.org/) (`fix:`, `feat:`, `chore:`, `docs:`, `test:`, `refactor:`, `minor:`, `perf:`, `impr:`, `ci:`, `style:`, `build:`). semantic-release computes the next version. This project deviates from the standard: only `minor:` commits bump the minor version; `feat:` is treated as a patch bump along with everything else (see `.releaserc.yaml`). Renaming an OTel span, a `mloda.*` span attribute key or a `mloda.operation.name` value breaks trace consumers, so name it in the PR title and commit subject.

## Issue Creation

When filing a GitHub issue (via `gh issue create` or otherwise), follow the structure in `.github/ISSUE_TEMPLATE/issue.yml`:

- Summary in one sentence
- Reproduction (for bugs) or motivation (for features)
- Code pointers if relevant (`file:line`)
- Definition of done if scoped (what counts as complete)

Issues that meet this bar are eligible for the `good first issue` label without further sharpening.

An issue that waits on an unreleased mloda change gets the `blocked` label and a `[x.y.z] ` title prefix naming the mloda release it needs (e.g. `[0.18.0] Replace NameOnlyMatchMixin ...`). Reuse the version the open `blocked` issues already carry.

## Virtual Environment Setup

Set up the environment:

```bash
# 1. Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Create virtual environment
uv venv

# 3. Activate the environment
source .venv/bin/activate

# 4. Install dependencies
uv sync --all-packages --extra dev
```

For subsequent sessions, just activate and sync:

```bash
source .venv/bin/activate
uv sync --all-packages --extra dev
```

These are the tox gate's flags minus `--frozen`; `--all-extras` also installs the real `mloda-example-binary` wheel (the `wheel` extra), which the suites assume is absent.

## Tox Usage

- Use `tox` when running tests without dependency changes
- Use `uv run tox` when dependencies have changed (rebuilds environment with new deps)

## Package Management

Per-package `pyproject.toml` files are **auto-generated** from config files. The root `pyproject.toml` is hand-maintained (tool config, dev extras, its unpublished `version`) except the generator-owned workspace members and `mloda` core dependency.

**Documentation (read on-demand):**
- `docs/packaging.md` - Read when modifying config files, adding a package, or troubleshooting generation
- `docs/releasing.md` - Read when preparing releases or debugging PyPI publishing

**Quick reference:**
- Edit `config/shared.toml` for version/authors/urls
- Edit `config/packages.toml` for per-package config
- Run `python scripts/generate_pyproject.py` to regenerate
- **Never edit per-package pyproject.toml files directly**

## Plugin Development Guides

`docs/guides/` contains step-by-step guides for mloda plugin development. Use `/mloda-plugins` skill for decision trees and full guide index.
