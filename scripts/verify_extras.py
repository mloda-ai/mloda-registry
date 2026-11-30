#!/usr/bin/env python3
"""Install each internal extra and prove it gates exactly its members' imports, and each third-party extra
imports and registers its plugins.

Internal extras are the non-dev extras of published packages whose members are configured package
keys. ``{published_children}`` expands as the generator does; the shared default extras from
config/shared.toml declare only ``dev``, which is skipped, so they are never merged here.

Third-party extras (bundle extras naming non-configured distributions) are installed too: each named
distribution must be present and each binary wheel must register a feature group whose binary exists.

Jobs run concurrently through a bounded thread pool: one bare install per owning package (its
extras' members combined), then one gated install per extra.

Run: python scripts/verify_extras.py <version>
Exit code: 1 if any member imports without its extra or fails to import with it, or any third-party extra
fails to install or probe, 0 otherwise.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import re
import runpy
import subprocess  # nosec
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

# The dev extra is tooling, never shipped code.
DEV_EXTRA = "dev"

# Modules only the extra makes importable; no configured package path or entry point reaches them.
EXTRA_ONLY_IMPORTS: dict[tuple[str, str], tuple[str, ...]] = {
    ("mloda-enterprise", "ed25519"): (
        "mloda.enterprise.licensing.license_token",
        "mloda.enterprise.licensing.testing.license_vectors",
    )
}

# Not a plain import: this script is also loaded by file path in tests, where scripts/ is not on sys.path.
_load_sibling: Callable[[str], ModuleType] = runpy.run_path(str(REPO_ROOT / "scripts" / "script_loader.py"))[
    "load_sibling"
]


def internal_extra_members(packages: dict[str, dict[str, Any]]) -> list[tuple[str, str, list[str]]]:
    """(package, extra, members) per non-dev extra of a published package with configured members, in config
    order. A member is parsed from the requirement string (e.g. 'mloda-community-otel=={version}'), not
    required to be a bare package name."""
    gen = _load_sibling("generate_pyproject")
    expand: Callable[[dict[str, Any], dict[str, dict[str, Any]]], dict[str, list[str]]] = gen.expand_published_children
    sibling_name: Callable[[str, dict[str, dict[str, Any]], dict[str, str]], str | None] = gen.sibling_dependency_name
    normalize: Callable[[str], str] = gen.normalize_package_name

    # Built once, not per package: the normalized name lookup sibling_dependency_name would otherwise
    # rebuild on every call.
    configured = {normalize(name): name for name in packages}

    entries: list[tuple[str, str, list[str]]] = []
    for pkg_name, pkg_config in packages.items():
        if pkg_config.get("published") is not True:
            continue
        expanded = expand(pkg_config, packages)
        for extra, deps in expanded.items():
            if extra == DEV_EXTRA:
                continue
            # In list order (unlike sibling_dependency_names, which sorts).
            members = [name for name in (sibling_name(dep, packages, configured) for dep in deps) if name is not None]
            if members:
                entries.append((pkg_name, extra, members))
    return entries


def external_bundle_extras(packages: dict[str, dict[str, Any]]) -> list[tuple[str, str, list[str], list[str]]]:
    """(bundle, extra, external distributions, binary wheel distributions) per non-dev extra of a published
    entry_point_bundle naming a non-configured distribution, in config order. Binary wheels are the external
    names in the ``wheel`` extra of a nested leaf the bundle ships (nested, not owned)."""
    gen = _load_sibling("generate_pyproject")
    normalize: Callable[[str], str] = gen.normalize_package_name
    dep_name: Callable[[str], str | None] = gen.normalize_dependency_name
    configured = {normalize(name) for name in packages}

    entries: list[tuple[str, str, list[str], list[str]]] = []
    for pkg_name, pkg_config in packages.items():
        if pkg_config.get("published") is not True or not pkg_config.get("entry_point_bundle"):
            continue
        shipped = gen.bundle_shipped_names(pkg_config, packages)
        wheel_names = {
            dep_name(dep.split(";", 1)[0])
            for leaf in shipped
            for dep in packages[leaf].get("optional_dependencies", {}).get("wheel", [])
        }
        for extra, deps in gen.expand_published_children(pkg_config, packages).items():
            if extra == DEV_EXTRA:
                continue
            external = [
                match.group(1)
                for dep in deps
                if (match := gen.DEP_NAME_RE.match(dep.split(";", 1)[0]))
                and normalize(match.group(1)) not in configured
            ]
            if external:
                binaries = [n for n in external if normalize(n) in wheel_names]
                entries.append((pkg_name, extra, external, binaries))
    return entries


def external_extra_probe(distributions: list[str], binary_distributions: list[str]) -> str:
    """Python program run in the install's venv: every distribution is installed and its modules import, every
    plugin entry point loads, every binary wheel's feature group points at an existing binary. Failures exit
    non-zero with one message naming the distribution or entry point."""
    return f"""\
import importlib
import importlib.metadata as md
import re
import sys


def norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()


for d in {distributions!r}:
    dist = md.distribution(d)
    top_level = dist.read_text("top_level.txt")
    if top_level:
        modules = set(top_level.split())
    else:
        modules = {{f.parts[0] if len(f.parts) > 1 else f.stem for f in dist.files or [] if f.suffix == ".py"}}
    if not modules:
        sys.exit(f"distribution {{d}} provides no top-level module")
    for module in sorted(modules):
        try:
            importlib.import_module(module)
        except Exception as exc:
            sys.exit(f"distribution {{d}}: import {{module}} failed: {{exc!r}}")

classes = []
for group in ("mloda.feature_groups", "mloda.extenders", "mloda.compute_frameworks"):
    for entry_point in md.entry_points(group=group):
        try:
            loaded = entry_point.load()
        except Exception as exc:
            sys.exit(f"entry point {{group}}:{{entry_point.name}} failed to load: {{exc!r}}")
        if group == "mloda.feature_groups":
            classes.extend(loaded)

for d in {binary_distributions!r}:
    matches = [c for c in classes if norm(getattr(c, "BINARY_WHEEL_DISTRIBUTION", "")) == norm(d)]
    if not matches:
        sys.exit(f"no feature group for binary wheel {{d}}")
    plugin = importlib.import_module(matches[0].BINARY_PLUGIN_ID)
    if not plugin.binary_path().exists():
        sys.exit(f"binary missing for {{d}}")
"""


def verification_jobs(
    entries: list[tuple[str, str, list[str]]], version: str
) -> list[tuple[str, str, bool, list[str]]]:
    """(owner, specifier, expect_import, members) install jobs, deduplicated per owning package: one bare
    job (the union of that package's extras' members, first-appearance order), then one gated job per
    extra, both in entry order. A package installs bare exactly once, however many extras it has. Each
    job carries its owning package, so a caller never has to re-derive it by parsing the specifier."""
    bare_members: dict[str, list[str]] = {}
    gated_jobs: dict[str, list[tuple[str, str, list[str]]]] = {}
    for package, extra, members in entries:
        seen = bare_members.setdefault(package, [])
        for member in members:
            if member not in seen:
                seen.append(member)
        gated_jobs.setdefault(package, []).append((package, extra, members))

    jobs: list[tuple[str, str, bool, list[str]]] = []
    for package, members in bare_members.items():
        jobs.append((package, f"{package}=={version}", False, members))
        for _, extra, extra_members in gated_jobs[package]:
            jobs.append((package, f"{package}[{extra}]=={version}", True, extra_members))
    return jobs


def external_verification_jobs(
    external_entries: list[tuple[str, str, list[str], list[str]]],
    packages: dict[str, dict[str, Any]],
    version: str,
    surface: Callable[[str], tuple[str, ...]],
    extra_imports: dict[tuple[str, str], tuple[str, ...]] = EXTRA_ONLY_IMPORTS,
) -> list[tuple[str, tuple[str, ...], list[str], list[str]]]:
    """(specifier, imports, names, binaries) jobs per external entry, adding the extra's own imports."""
    return [
        (
            f"{bundle}[{extra}]=={version}",
            surface(str(packages[bundle]["path"])) + extra_imports.get((bundle, extra), ()),
            names,
            binaries,
        )
        for bundle, extra, names, binaries in external_entries
    ]


_verify_common = _load_sibling("verify_common")
install: Callable[[list[str], str], str | None] = _verify_common.install
venv_dir: Callable[[str], Path] = _verify_common.venv_dir
_venv_python: Callable[[Path], Path] = _verify_common.venv_python


def _install_and_probe(
    specifier: str,
    owner_modules: tuple[str, ...],
    expect_import: bool,
    member_modules: dict[str, str],
    tmpdir: str,
) -> tuple[list[str], list[str]]:
    """Install one specifier into a fresh venv, probe the owner's surface, then check every member.

    Prints nothing, so callers running several of these concurrently control all output themselves.
    Returns (messages, errors).
    """
    venv = venv_dir(tmpdir)
    failure = install([specifier], tmpdir)
    if failure is not None:
        return [], [f"{specifier}: {failure}"]

    messages: list[str] = []
    errors: list[str] = []
    # The owning package itself must import with and without its extra.
    for module in owner_modules:
        command = [str(_venv_python(venv)), "-c", f"import {module}"]
        result = subprocess.run(command, capture_output=True, text=True, cwd=tmpdir, encoding="utf-8")  # nosec
        if result.returncode != 0:
            errors.append(f"{specifier}: import {module} failed:\n{result.stderr[-500:]}")
        else:
            messages.append(f"  ✓ base package OK: {module}")
    for member, module in member_modules.items():
        command = [str(_venv_python(venv)), "-c", f"import {module}"]
        result = subprocess.run(command, capture_output=True, text=True, cwd=tmpdir, encoding="utf-8")  # nosec
        if expect_import:
            if result.returncode == 0:
                messages.append(f"  ✓ {member}: imports")
            else:
                errors.append(f"{specifier}: import {module} failed:\n{result.stderr[-500:]}")
        elif result.returncode == 0:
            errors.append(f"{specifier}: {member} ({module}) imports without the extra")
        elif _missing_module_covers(result.stderr, module):
            # Only a ModuleNotFoundError naming the member or a parent package of it proves the
            # member is absent; anything else (a SyntaxError, a crashed interpreter) is a real failure.
            messages.append(f"  ✓ {member}: correctly not installed")
        else:
            errors.append(
                f"{specifier}: import {module} failed, but not with ModuleNotFoundError for "
                f"{module}:\n{result.stderr[-500:]}"
            )
    return messages, errors


def _install_and_probe_external(
    specifier: str,
    owner_modules: tuple[str, ...],
    distributions: list[str],
    binary_distributions: list[str],
    tmpdir: str,
) -> tuple[list[str], list[str]]:
    """Install one third-party extra into a fresh venv, import the owner surface, then run the probe."""
    venv = venv_dir(tmpdir)
    failure = install([specifier], tmpdir)
    if failure is not None:
        return [], [f"{specifier}: {failure}"]

    python = str(_venv_python(venv))
    messages: list[str] = []
    errors: list[str] = []
    for module in owner_modules:
        result = subprocess.run(  # nosec
            [python, "-c", f"import {module}"], capture_output=True, text=True, cwd=tmpdir, encoding="utf-8"
        )
        if result.returncode != 0:
            errors.append(f"{specifier}: import {module} failed:\n{result.stderr[-500:]}")
        else:
            messages.append(f"  ✓ base package OK: {module}")
    probe = external_extra_probe(distributions, binary_distributions)
    result = subprocess.run([python, "-c", probe], capture_output=True, text=True, cwd=tmpdir, encoding="utf-8")  # nosec
    if result.returncode != 0:
        errors.append(f"{specifier}: probe failed:\n{result.stderr[-500:]}")
    else:
        messages.append(f"  ✓ installed: {', '.join(distributions)}")
    return messages, errors


def _missing_module_covers(stderr: str, module: str) -> bool:
    """True when stderr is a ModuleNotFoundError for module or one of its parent packages."""
    match = re.search(r"ModuleNotFoundError: No module named '([^']+)'", stderr)
    if match is None:
        return False
    missing = match.group(1)
    return module == missing or module.startswith(missing + ".")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify internal extras gate their members' imports and third-party extras install and load"
    )
    parser.add_argument("version", nargs="?", default="", help="Released version to install every package at")
    args = parser.parse_args()

    # tox renders an empty argument when MLODA_REGISTRY_VERSION is unset.
    if not args.version.strip():
        parser.error("version must not be empty (is MLODA_REGISTRY_VERSION set?)")

    # The reused published_packages helper resolves the config relative to cwd.
    os.chdir(REPO_ROOT)
    from published_packages import load_packages_config

    packages = load_packages_config()
    entries = internal_extra_members(packages)
    external_entries = external_bundle_extras(packages)

    # An empty set would silently verify nothing.
    if not entries:
        print("❌ config/packages.toml declares no internal extras")
        return 1
    if not external_entries:
        print("❌ config/packages.toml declares no third-party bundle extras")
        return 1

    # The single derivation point for import surfaces lives in verify_published_imports.
    surface: Callable[[str], tuple[str, ...]] = _load_sibling("verify_published_imports").import_surface
    max_workers: int = _load_sibling("verify_independent_installs").MAX_WORKERS

    jobs = verification_jobs(entries, args.version)
    external_jobs = external_verification_jobs(external_entries, packages, args.version, surface)
    workers = min(len(jobs) + len(external_jobs), max_workers)
    print(f"\nInstalling {len(jobs) + len(external_jobs)} jobs at {args.version}, {workers} at a time...")

    def _run(job: tuple[str, str, bool, list[str]]) -> tuple[list[str], list[str]]:
        package, specifier, expect_import, members = job
        owner_modules = surface(str(packages[package]["path"]))
        member_modules = {member: str(packages[member]["path"]).replace("/", ".") for member in members}
        with tempfile.TemporaryDirectory() as tmpdir:
            return _install_and_probe(specifier, owner_modules, expect_import, member_modules, tmpdir)

    def _run_external(job: tuple[str, tuple[str, ...], list[str], list[str]]) -> tuple[list[str], list[str]]:
        specifier, owner_modules, names, binaries = job
        with tempfile.TemporaryDirectory() as tmpdir:
            return _install_and_probe_external(specifier, owner_modules, names, binaries, tmpdir)

    errors: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        # map() preserves job order, so per-job output stays deterministic.
        internal_results = executor.map(_run, jobs)
        external_results = executor.map(_run_external, external_jobs)
        for specifier, (messages, job_errors) in [
            *zip((job[1] for job in jobs), internal_results),
            *zip((job[0] for job in external_jobs), external_results),
        ]:
            print(f"\nInstalling {specifier}...")
            for message in messages:
                print(message)
            errors.extend(job_errors)

    if errors:
        print("\n❌ Errors:")
        for error in errors:
            print(f"  - {error}")
        return 1

    print(f"\n✅ internal extras gate their members and third-party extras install at {args.version}")
    return 0


if __name__ == "__main__":
    runpy.run_path(str(REPO_ROOT / "scripts" / "script_loader.py"))["use_utf8"]()
    sys.exit(main())
