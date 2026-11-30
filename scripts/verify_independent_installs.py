#!/usr/bin/env python3
"""Install each published distribution into its own venv and probe its full import surface,
running the install-and-probe cycles concurrently through a bounded thread pool. An
entry_point_bundle's probe also covers every nested package it ships or pulls in via its own
``dependencies``, since a bare install carries that code; a nested package it owns only through
an extra has no code in a bare install, so its surface is probed through its own distribution
instead. Other wheels probe only their own. One more job imports the license test kit, which ships
in the mloda-enterprise wheel.

Run: python scripts/verify_independent_installs.py <version>
Exit code: 1 if any distribution fails to install or import on its own, 0 otherwise.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import runpy
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

# Installs are network-bound; bounding the pool keeps runner memory and uv cache-lock contention in check.
MAX_WORKERS = 8

# The kit ships in the mloda-enterprise wheel but imports mloda.testing and pytest, so its job needs both distributions.
LICENSE_KIT_PATH = "mloda/enterprise/licensing/testing"
# The requirements the license kit job installs; the dependency-direction gate reads them too.
LICENSE_KIT_REQUIREMENTS: tuple[str, ...] = ("mloda-enterprise[ed25519]", "mloda-testing[binary-model]")

# Not a plain import: this script is also loaded by file path in tests, where scripts/ is not on sys.path.
_load_sibling: Callable[[str], ModuleType] = runpy.run_path(str(REPO_ROOT / "scripts" / "script_loader.py"))[
    "load_sibling"
]
install_and_probe: Callable[[list[str], str], str | None] = _load_sibling("verify_common").install_and_probe


def independent_distributions(packages: dict[str, dict[str, Any]]) -> list[str]:
    """Every distribution flagged 'published = true' in config order; each installs and imports on its own."""
    published: Callable[[dict[str, dict[str, Any]]], list[str]] = _load_sibling("published_packages").published_packages
    names: list[str] = published(packages)
    return names


def probe_modules(name: str, packages: dict[str, dict[str, Any]]) -> list[str]:
    """The distribution's own import surface (root plus base/manifest modules). An entry_point_bundle
    also ships every nested configured package's code in its wheel, or pulls it in via its own
    ``dependencies``, so its probe adds their surfaces too, in config order; a nested package the
    bundle owns only through an extra has no code in a bare install (its own distribution probes it
    instead); a plain wheel excludes its nested packages, so it probes only its own."""
    # The single derivation point for import surfaces lives in verify_published_imports.
    surface: Callable[[str], tuple[str, ...]] = _load_sibling("verify_published_imports").import_surface
    gen = _load_sibling("generate_pyproject")
    sibling_names: Callable[[list[str], dict[str, dict[str, Any]]], list[str]] = gen.sibling_dependency_names
    owned_names: Callable[[dict[str, Any], dict[str, dict[str, Any]]], list[str]] = gen.bundle_owned_names
    pkg_config = packages[name]
    path = str(pkg_config["path"]).rstrip("/")
    modules = list(surface(path))
    if pkg_config.get("entry_point_bundle") is not True:
        return modules
    dependency_owned = set(sibling_names(pkg_config.get("dependencies", []), packages))
    extra_only_owned = set(owned_names(pkg_config, packages)) - dependency_owned
    prefix = path + "/"
    for nested_name, nested_config in packages.items():
        if nested_name in extra_only_owned:
            continue
        nested = str(nested_config["path"]).rstrip("/")
        if nested.startswith(prefix):
            modules.extend(surface(nested))
    return modules


def verify_distribution(name: str, version: str, modules: list[str]) -> str | None:
    """Install one distribution into its own venv and probe its import surface; returns an error
    message, or None on success. Runs the whole cycle in its own temporary directory; prints nothing,
    so callers running several of these concurrently control all output themselves."""
    # One import statement per probed module: the distribution's own surface plus its nested ones.
    imports = "\n".join(f"import {module}" for module in modules)
    error = install_and_probe([f"{name}=={version}"], imports)
    return None if error is None else f"{name}: {error}"


def kit_jobs(version: str) -> list[tuple[tuple[str, ...], str]]:
    """(requirements, probe source) per kit job: bare, per gating extra, then the license kit."""
    kit_modules = _load_sibling("kit_modules")
    by_gate: dict[str | None, list[str]] = kit_modules.kit_modules()

    def absent(*packages: str) -> str:
        return "".join(f'assert find_spec("{package}") is None, "{package} must be absent"\n' for package in packages)

    import_line = "from importlib.util import find_spec\n"
    header = import_line + absent("mloda.community", "mloda.enterprise")
    # The binary-model extra legitimately ships mloda.community but never mloda.enterprise.
    binary_model_header = import_line + absent("mloda.enterprise")
    bare = header + "\n".join(f"import {m}" for m in by_gate.get(None, []))
    jobs: list[tuple[tuple[str, ...], str]] = [((f"mloda-testing=={version}",), bare)]
    for gate in sorted(g for g in by_gate if g is not None):
        imports = "\n".join(f"import {m}" for m in by_gate[gate])
        jobs.append(
            (
                (f"mloda-testing[{gate}]=={version}",),
                (binary_model_header if gate == "binary-model" else header) + imports,
            )
        )
    license_modules = sorted(kit_modules.shipped_modules(REPO_ROOT / LICENSE_KIT_PATH, LICENSE_KIT_PATH).values())
    # An empty set would silently verify nothing.
    if not license_modules:
        raise ValueError(f"no module found under LICENSE_KIT_PATH {LICENSE_KIT_PATH!r}")
    jobs.append(
        (
            tuple(f"{requirement}=={version}" for requirement in LICENSE_KIT_REQUIREMENTS),
            "\n".join(f"import {m}" for m in license_modules),
        )
    )
    return jobs


def main() -> int:
    parser = argparse.ArgumentParser(description="Install each published distribution into its own venv")
    parser.add_argument("version", nargs="?", default="", help="Released version to install every distribution at")
    args = parser.parse_args()

    # tox renders an empty argument when MLODA_REGISTRY_VERSION is unset.
    if not args.version.strip():
        parser.error("version must not be empty (is MLODA_REGISTRY_VERSION set?)")

    # The reused published_packages helper resolves the config relative to cwd.
    os.chdir(REPO_ROOT)
    from published_packages import load_packages_config

    packages = load_packages_config()
    names = independent_distributions(packages)

    # An empty set would silently verify nothing.
    if not names:
        print("❌ config/packages.toml declares no published packages")
        return 1

    modules_by_name = {name: probe_modules(name, packages) for name in names}
    kit = kit_jobs(args.version)
    workers = min(len(names) + len(kit), MAX_WORKERS)
    print(f"\nInstalling {len(names)} distributions + {len(kit)} kit jobs at {args.version}, {workers} at a time...")

    def _verify(name: str) -> str | None:
        return verify_distribution(name, args.version, modules_by_name[name])

    def _verify_kit(job: tuple[tuple[str, ...], str]) -> str | None:
        error = install_and_probe(list(job[0]), job[1])
        return None if error is None else f"{' '.join(job[0])}: {error}"

    errors: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        kit_results = executor.map(_verify_kit, kit)
        # map() preserves config order, so per-distribution output stays deterministic.
        for name, error in zip(names, executor.map(_verify, names)):
            if error is None:
                print(f"  ✓ {name}: import surface loads ({len(modules_by_name[name])} modules)")
            else:
                print(f"  ✗ {name}: failed")
                errors.append(error)
        for (requirements, _), kit_error in zip(kit, kit_results):
            spec = " ".join(requirements)
            if kit_error is None:
                print(f"  ✓ {spec}: kit modules load")
            else:
                print(f"  ✗ {spec}: failed")
                errors.append(kit_error)

    if errors:
        print("\n❌ Errors:")
        for error in errors:
            print(f"  - {error}")
        return 1

    print(f"\n✅ every published distribution installs and its import surface loads independently at {args.version}")
    return 0


if __name__ == "__main__":
    runpy.run_path(str(REPO_ROOT / "scripts" / "script_loader.py"))["use_utf8"]()
    sys.exit(main())
