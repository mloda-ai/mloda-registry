# Packaging

Per-package `pyproject.toml` files are auto-generated from `config/`. Never edit them directly.
The root `pyproject.toml` is hand-maintained, except the workspace members and the `mloda`
core dependency, which the generator owns and marks with a comment.
For how those packages reach PyPI, see [Releasing](releasing.md).

```bash
python scripts/generate_pyproject.py          # Generate all
python scripts/generate_pyproject.py --check  # CI validation (tox -e check-generated)
```

## Architecture

```text
config/
├── shared.toml       # version, authors, urls, defaults
└── packages.toml     # per-package: description, deps, path
         │
         ▼
scripts/generate_pyproject.py
         │
         ├──► mloda/*/pyproject.toml
         ├──► mloda/*/README.md (published packages without has_readme)
         └──► pyproject.toml (workspace members + mloda core dependency)
```

`--check` fails if any generated file has drifted, including the root
`pyproject.toml`'s `mloda` entry, which the generator rewrites from
`core_dependency`. `.github/dependabot.yml` excludes `mloda` from
uv-ecosystem updates for the same reason: its floor moves through
`config/shared.toml`, not a version-bump PR.

## Config files

### shared.toml

Single source for values every package shares. `core_dependency` is substituted
into any `{core_dependency}` placeholder in `packages.toml`, so the mloda floor
is declared once. The `[build-system]` setuptools floor tracks the PEP 639 SPDX
`license` string the generator emits (accepted only from setuptools 77.0.1 on),
so it cannot be lowered without changing that form. The root `pyproject.toml`
keeps its own, higher, independent setuptools floor: it is the dev-only
workspace package, is never published, declares no `license`, and that floor
is Dependabot-managed.

```toml
# Illustrative values; see config/shared.toml for the current ones.
[project]
version = "0.4.0"
requires-python = ">=3.11,<3.15"
authors = [{ name = "Tom Kaltofen", email = "info@mloda.ai" }]
keywords = ["mloda", "mloda-plugin"]
# No License classifier: the SPDX license string is emitted.
classifiers = ["Intended Audience :: Developers", "Operating System :: OS Independent"]

[defaults]
license = "Apache-2.0"
core_dependency = "mloda>=0.11.0,<0.12.0"
optional_dependencies = { dev = ["mloda-testing[pyarrow]", "pytest>=9.0.3"] }
```

Keywords are the shared base followed by each package's own, deduplicated. Classifiers are the shared ones, plus `Typing :: Typed` for `py_typed` packages and for packages whose path sits under a `py_typed` package they depend on (directly or transitively, extras excluded). There is no `License ::` classifier because the SPDX `license` is emitted. `tox -e check-classifiers` (run in CI) checks every generated classifier against `trove-classifiers`.

`[project.urls]` reaches every package unchanged, except `Documentation`, which a package's `guide` replaces.

### packages.toml

| Field | Required | Description |
|-------|----------|-------------|
| `description` | Yes | PyPI description |
| `path` | Yes | Package directory |
| `keywords` | No | PyPI search terms appended to the shared base; an unpublished package's terms reach PyPI only through its bundle, so name them there too |
| `authors` | No | Appended to the shared authors; each entry is `{ name, email? }` |
| `published` | No | `true` ships the distribution standalone on PyPI. Single source of the released set, read through `scripts/published_packages.py`. Must be a boolean. It governs the released set, and also wheel contents: a bundle must own (name in its own `dependencies` or a non-dev extra) every published package nested under its path, and ships only the unpublished rest |
| `dependencies` | By convention | Runtime deps; use `"{core_dependency}"` for the mloda floor, `"<sibling>>={version}"` for a sibling package (`"<sibling>~={version}"` when built on its private seams), or, for a package nested under an `entry_point_bundle`'s own path, `"<sibling>=={version}"` to own it (see [Sibling dependency floors](#sibling-dependency-floors)). The generator defaults it to empty rather than failing, but every package declares it |
| `optional_dependencies` | No | Merged with defaults. The entry `"{published_children}"` expands to every published package nested under this package's path, in config order; an `entry_point_bundle` cannot use it and names each package it owns instead, through a non-dev extra the same as through `dependencies`. A test-only third-party dependency goes in `dev` here; see [Add a test-only dependency](#add-a-test-only-dependency) |
| `has_readme` | No | `true` marks the package's `README.md` as hand-written: the generator leaves it alone and fails when it is missing or still the generated file. Its links must be absolute, because PyPI resolves no relative ones, and a `<Repository>/blob/main/<path>#<anchor>` link (inline, bare or autolinked) must name a file of the repository and, for a markdown file, a heading of it (`tox -e lint-docs` checks). Without it a published package's `README.md` is generated |
| `guide` | No | Repo-relative path of the package's guide, with an optional `#anchor`. Becomes its `Documentation` URL (`<Repository>/blob/main/<guide>`), also in a generated README; without it the shared `Documentation` URL applies. `tox -e lint-docs` checks that the file and the anchor exist and, for a data-operation package, that the root README's Plugins table links the same guide |
| `workspace_deps` | No | Marks a meta-package whose deps are workspace siblings. Mutually exclusive with `py_typed`; unused today |
| `entry_point_groups` | No | List of mloda entry-point groups the package's `manifest.py` populates (`mloda.feature_groups`, `mloda.compute_frameworks`, `mloda.extenders`) |
| `entry_point_bundle` | No | `true` on bundle packages (`mloda-community`, `mloda-enterprise`); aggregates the entry points of every nested plugin package under its path it does not own. An owned package declares its own entry points in its own generated pyproject instead. Mutually exclusive with `entry_point_groups` |
| `py_typed` | No | `true` adds the dotted path to `packages` (what ships the marker) and emits `[tool.setuptools.package-data]` for it. Requires a committed `<path>/py.typed`. Mutually exclusive with `workspace_deps` |

For a `data_operations` leaf package, `optional_dependencies` must declare exactly the backend
extras its `manifest.py` registers, no more and no less. Its `pyarrow` and `polars` extras must use
core's own floors, and its `duckdb` and `sqlite` extras must mirror core's same-named extras exactly
(both pull in `pyarrow`): `tests/test_end2end/test_backend_optional_dependencies.py` derives the
expected set from each manifest, reads core's extras from its installed metadata, and fails the
build on drift. A leaf may raise its `polars` floor above core's only through
`_POLARS_FLOOR_OVERRIDES` in that same test (today `mloda-community-frame-aggregate`, `>=1.38`,
because its time window's `rolling_*_by` rejects null values on older polars).
Every leaf's `pandas` extra requires `pandas>=3`, the one `_PANDAS_FLOOR` in that same test, because CI
runs pandas 3 only and on pandas 2 min and max over an object string or date column holding None raise.
A leaf's `pandas` extra may also carry `pyarrow` only through `_PANDAS_EXTRA_DEPS` in that same
test (today `mloda-community-string`).

A marker declares its whole subtree typed, including third-party distributions installed into it: on a namespace portion (`mloda/community`, `mloda/enterprise`) that is the entire namespace, on a shared base package (`mloda/community/feature_groups/data_operations`, `mloda/community/feature_groups/example`) it is everything published from below that base. mypy returns at the first `py.typed` on the module path, so those leaf packages need no flag of their own. The sibling dependency floor below already keeps the leaf at or above the release that first shipped the marker.

### Sibling dependency floors

A dependency on another package of the same `packages` table (a sibling, in-repo
dependency) is written `"<sibling>>={version}"`. The generator expands `{version}` to
`[project].version` in `shared.toml` and rejects a sibling dependency written without
the placeholder. Every release regenerates `pyproject.toml`, so a leaf always requires
the base built from the same commit. The mloda core floor (`core_dependency`) is
unaffected: it stays a real, hand-set minimum in `shared.toml`.

The same rule covers `optional_dependencies`: a sibling entry there may also be listed
bare, as `"{published_children}"` expands to. The generator refuses any dependency string
left carrying an unexpanded placeholder after expansion. `{version}` is only accepted in
the spellings `"<sibling>[extras]>={version}"` and `"<sibling>[extras]~={version}"`, for a name that
normalizes to a configured sibling package; any other use of `{version}` fails generation. `~=` is for a
dependent built on a sibling's private seams (enterprise lineage on community OpenLineage); it accepts only
patch releases of the minor it was built with. The `~=` pin binds only through the extra, so install
enterprise lineage as `mloda-enterprise[openlineage]`; otherwise a community OpenLineage of another major.minor
leaves the lineage extender unregistered and makes importing it raise ImportError. The pin only holds if a seam
change ships as a `minor:` commit; any other type (`fix:`, `feat:`, `refactor:`, even with a `!` breaking
marker) is a patch release, which `~=` admits. A PR that changes the seam tables in
`mloda/testing/extenders/openlineage.py` needs a `minor:` title and commit, checked by
`scripts/check_seam_release_type.py`. The `compute_<op>` callback signature of a data-operation group's loop is likewise a seam between the group and the `mloda-testing` references, so changing one ships as a `minor:` commit.

Public names need no bound: `mloda-enterprise` keeps `"mloda-community-extenders-shared>={version}"`
because its runtime code uses only public names from it and subclasses none of its classes
(`tests/test_end2end/test_dependency_direction.py` guards this). A `~=` there would also cap the `mloda-community` bundle, which pins that package exactly. Subclassing a class built for it (`BinaryModelMixin`, through its public ClassVars and `run_binary_model`) counts as public use, so `mloda-community-binary-model` is also a `>=` floor.

A floor runs one way: a base release makes no compatibility promise to leaves released before it.
An older leaf installed against a newer base is unsupported; it may fail to import or stop
registering as a FeatureGroup.

Naming a nested sibling in an `entry_point_bundle`'s own `dependencies` or a non-dev extra owns that
sibling: the bundle excludes its code from its own wheel, since the sibling's own distribution ships
it instead. Such a requirement must then be spelled exactly `"<sibling>[extras]=={version}"`, with no
environment marker, so the bundle pins the code it excludes to the exact version it releases in
lockstep with, on every platform alike; a bare name, a `">={version}"` floor, or a marker are all
rejected there. This exact-operator spelling is required only for a sibling nested under the bundle's
own path, and only in `dependencies` or a non-dev extra; everywhere else `"=={version}"` stays
rejected like any other hand-written floor.

The generator rejects a config that breaks ownership:

- a published package nested under a bundle that the bundle does not own
- a nested package named in a bundle's `dev` extra, which never ships and so cannot own anything
- an unowned package nested under a package the bundle owns only through an extra, since a bare
  install would ship it without its parent
- a published package that names an unpublished one in its `dependencies` or a non-dev extra: the
  name either fails to resolve or resolves to a stale release whose files a bundle also ships

**Generator infers:**

- `license` from path (`mloda/enterprise/*` → proprietary, else default), and with it `license-files` and
  the license copies: Apache packages get `LICENSE` and `NOTICE` copied from the root `LICENSE-APACHE` and
  `NOTICE.md`, enterprise packages `LICENSE` copied from `mloda/enterprise/LICENSE`. The copies are generated
  files (hand edits are overwritten) and are committed, because setuptools resolves `license-files` only
  inside the package directory (`package-dir` does not move it, a `..` pattern is refused at the floor);
  `--check` reports a missing or differing copy like a stale `pyproject.toml`
- `README.md` for every published package without `has_readme`: name, description, install line, extras, the
  bundle that also installs it and its project links. It is generated and committed like the license copies, and
  `--check` reports a missing or stale one. It carries no version, because the release commit takes only the
  `pyproject.toml` files. A hand-written `README.md` in its place fails generation until the package sets
  `has_readme = true`, and so does a generated one left behind by a package that no longer generates it
- `packages` from filesystem (scans for `__init__.py`, excludes `tests/`, `build/`, etc.)
- wheel boundaries from the layout: a nested package stays out of its parent's wheel,
  published or not; an `entry_point_bundle` ships all nested code except the own wheel
  packages of each package it owns (named in its own `dependencies` or a non-dev extra),
  so an unowned package nested under one it owns through `dependencies` still ships in the
  bundle wheel

Package discovery uses `/` separators when matching configured paths, preventing Windows
backslashes from bypassing nested-package exclusions and placing a separately packaged child
in its parent's wheel.

**Default dev deps skipped for:** `mloda-testing`, `mloda-community`, `mloda-enterprise`

`mloda-enterprise` declares its own `dev`, which carries `cryptography`, `mloda-testing[binary-model]` and `pytest` for the tests under `mloda/enterprise/tests/`. A bundle skips only the shared default dev deps and may name `mloda-testing` in its own `dev`.

`mloda-testing` exposes pyarrow as an extra, and every other package's default dev extra installs `mloda-testing[pyarrow]`.

## Package hierarchy

### Bundled packages

`mloda-community` and `mloda-enterprise` include all sub-package code directly, except a nested
package they own: named in the bundle's own `dependencies` or a non-dev extra, pinned exactly
`"<name>=={version}"` (all packages release in lockstep at one version). An owned package's own
wheel ships it instead of the bundle's, and its own generated pyproject declares its own entry
points, so each shipped path keeps exactly one published owner (`pip install mloda-community
mloda-community-aggregation` then `pip uninstall mloda-community-aggregation` must never delete
files the bundle still needs). An unpublished nested package ships inside the bundle wheel; a
published one the bundle does not name fails generation. Either bundle may ship such bundle-only
packages (the enterprise plugins are, a community plugin may be). A nested plugin that imports a
sibling outside the bundle's path (`mloda-enterprise-audit` uses
`mloda-community-extenders-shared`) needs that sibling in the bundle's own `dependencies` too, at
the ordinary `">={version}"` floor: it is not nested, so it cannot be owned.

Uninstalling one owned package (`pip uninstall mloda-community-aggregation`) removes only its own
files; the bundle still needs it, so `pip check` then reports the missing dependency. Uninstalling
the bundle itself (`pip uninstall mloda-community`) leaves every package it owns installed, since pip
does not remove a dependency's dependencies; their entry points still register.

```text
mloda-community (bundled)
  └── ships: mloda.community   (the namespace's own files)

every feature group, extender and the experimental german-ledger and eforms is owned by its own
published distribution (example, example-a, binary-model, data_operations and its plugin leaves,
extenders shared, otel, openlineage, german-ledger, eforms, ...) and excluded from the wheel
```

A plugin whose runtime dependency is heavy, or that is experimental, sits behind a bundle extra
instead of a hard dependency (today `mloda-community[otel]`, `mloda-community[openlineage]`,
`mloda-community[german-ledger]` and `mloda-community[eforms]`, or all four via `mloda-community[all]`; also
`mloda-enterprise[ed25519]`, `mloda-enterprise[otel]` and `mloda-enterprise[openlineage]`, though
the audit plugin still loads without the first two). The four community extras are also
how the bundle owns `mloda-community-otel`, `mloda-community-openlineage` and the experimental
`mloda-community-german-ledger` and `mloda-community-eforms`: each extra pins the leaf exactly, and the leaf's own `dependencies`
carry the third-party pin, so a bare `mloda-community` install ships none of them; each installs, and
is probed, only through its own distribution or the matching extra. Every extra member that
declares entry points must be skipped by PluginLoader when that dependency is missing (a
`mloda.optional_dependencies` marker, or a core default optional root such as german-ledger's and eforms'
`pyarrow`), so entry-point loading of the rest of the bundle stays intact. The config steps are in
[Add an optional runtime dependency to a bundle-only plugin](#add-an-optional-runtime-dependency-to-a-bundle-only-plugin).

Moving a dependency behind an extra changes existing installs: when the dependency is missing,
PluginLoader skips the entry point with a WARNING, and discovery never registers the extender.
A direct import of the manifest module now raises instead of degrading.

When the dependency is missing, accessing the extender name on the package (`OtelExtender`,
`OpenLineageExtender`) raises `ModuleNotFoundError` through the package's lazy `__getattr__`, so
`hasattr(pkg, "OtelExtender")` raises rather than returning `False`. Probe with
`importlib.util.find_spec("mloda.community.extenders.otel")` (respectively `...openlineage`) for
whether the extender itself is installed at all, since a bare `mloda-community` install has neither
module regardless of what third-party packages happen to be present; `find_spec("opentelemetry.trace")`
or `find_spec("openlineage.client")` only tells you whether that one dependency is present, not
whether the extender module is.

### Individual packages

Aggregation uses optional dependencies to avoid a circular dependency: the base
does not require its children, the children require the base.

```toml
[packages.mloda-community-example]
description = "Example community FeatureGroup plugin for mloda"
dependencies = ["{core_dependency}"]
path = "mloda/community/feature_groups/example"
published = true
optional_dependencies = { all = ["{published_children}"] }
entry_point_groups = ["mloda.feature_groups"]
py_typed = true
```

| Command | Result |
|---------|--------|
| `pip install mloda-community` | All community plugins (bundled) |
| `pip install mloda-community[otel]` | The bundle plus `mloda-community-otel` (owned by the bundle, so a bare install skips it) |
| `pip install mloda-community[openlineage]` | The bundle plus `mloda-community-openlineage` (owned by the bundle, so a bare install skips it) |
| `pip install mloda-community[german-ledger]` | The bundle plus `mloda-community-german-ledger` (owned by the bundle, so a bare install skips it) |
| `pip install mloda-community[eforms]` | The bundle plus `mloda-community-eforms` (owned by the bundle, so a bare install skips it) |
| `pip install mloda-community[all]` | The bundle plus both extenders, german-ledger and eforms: `[all]` installs every optional capability of the bundle |
| `pip install mloda-enterprise[ed25519]` | The bundle plus the dependency of the Ed25519 manifest signer and the license token module |
| `pip install mloda-enterprise[otel]` | The bundle plus the OTel audit log sink's dependency |
| `pip install mloda-enterprise[openlineage]` | The bundle plus the OpenLineage emitter the lineage facets extender builds on |
| `pip install mloda-enterprise[anonymizer]` | The bundle plus the anonymizer wheel (`mloda-anonymizer-binary`) and pyarrow |
| `pip install mloda-community-binary-model` | The binary-model mixin only, the base for binary-backed FeatureGroups |
| `pip install mloda-community-example` | Base example only |
| `pip install mloda-community-example[all]` | Base + its published variants |
| `pip install mloda-community-example-a` | Variant A + base |

The base's `all` extra uses `{published_children}`, so it can only name published variants.

### Experimental packages

An experimental package lives under `mloda/community/feature_groups/experimental/<name>/` (today
`mloda-community-german-ledger` and `mloda-community-eforms`; unrelated to core's `mloda_plugins.feature_group.experimental`).

- **No stability guarantee.** Its import path, API and outputs may change in any release, including
  a patch release. The repository version makes no promise for it.
- **Extra-only.** It is published as its own distribution, owned by `mloda-community` through an
  extra named after it and through `[all]`; a bare `mloda-community` install carries none of its code.
- **Leaving the tier.** Once a maintainer agrees its API is stable and none of its tests is skipped
  in CI (for example behind an environment variable), a
  `minor:` PR moves it out of `experimental/` to its permanent path, the one import-path change.

## Entry points

mloda discovers installed plugins through the entry-point groups
`mloda.feature_groups`, `mloda.compute_frameworks`, and `mloda.extenders`. Each
plugin package ships a `manifest.py` listing the package's concrete plugin classes
under a per-group attribute:

| Group | Attribute | Base type |
|-------|-----------|-----------|
| `mloda.feature_groups` | `FEATURE_GROUPS` | `FeatureGroup` |
| `mloda.compute_frameworks` | `COMPUTE_FRAMEWORKS` | `ComputeFramework` |
| `mloda.extenders` | `EXTENDERS` | `Extender` |
| `mloda.optional_dependencies` | `OPTIONAL_DEPENDENCIES` | n/a (tuple of import roots) |

Conventions:

- One `manifest.py` per plugin package. It lists concrete classes only, never the
  shared base class in `base.py` / `*_base.py` (those are non-abstract and would
  wrongly register).
- The generator emits `[project.entry-points."<group>"]` tables whose entry name is
  the distribution label and whose value is the canonical
  `<dotted.package.path>.manifest:<ATTR>` target, e.g.
  `mloda-community-ffill = "mloda.community.feature_groups.data_operations.row_preserving.ffill.manifest:FEATURE_GROUPS"`.
- Bundle packages set `entry_point_bundle = true` and aggregate the entry points of
  every nested plugin package under their path they do not own; an owned package
  declares its own entry points in its own generated pyproject instead (see
  [Bundled packages](#bundled-packages)).
- `mloda.optional_dependencies` is a companion marker group, not a plugin group: it
  declares a package's optional import roots for `PluginLoader` to consult when the
  manifest import fails. Its target is the sibling `_optional_dependencies.py`, not
  `manifest.py`, because it must import without the optional dependency the manifest needs. The
  package `__init__.py` therefore imports nothing from the optional dependency (both
  extender packages re-export their extender lazily through a module `__getattr__`).

## UV workspace sources

The generator adds `mloda-testing = { workspace = true }` only for top-level packages
(depth <= 2) that receive default dev deps, plus one such entry for each sibling in a
top-level package's runtime `dependencies` or extras (uv will not lock without it). Nested
packages cannot use workspace sources due to uv resolution limits; they get dev deps
but rely on root workspace resolution.

## Common workflows

### Bump version

```bash
vim config/shared.toml                  # Change version
python scripts/generate_pyproject.py    # Regenerate
```

### Add a new package

1. Add to `config/packages.toml` (description, dependencies, path; for a plugin
   package also `entry_point_groups = ["mloda.feature_groups" | ...]`), above the
   `# --- Bundles ---` marker and after every published package it depends on:
   `scripts/published_packages.py` rejects a config that is not dependency-first.
2. Create `<path>/__init__.py` before generating; for a plugin package, also create `<path>/manifest.py` listing the concrete classes. The generator also writes the package's license copies (`LICENSE`, plus `NOTICE` for Apache packages) and, for a published package without `has_readme`, its `README.md`; commit them with the `pyproject.toml`.
3. If it should ship standalone on PyPI, set `published = true` and add the name to
   `_EXPECTED_PUBLISHED` in `tests/test_end2end/test_published_set_single_source.py`;
   otherwise add it to `_BUNDLE_ONLY` there. The gate checks both lists against config, in
   config order. The `verify-published` env derives every configured package's import surface
   from `config/packages.toml` (`scripts/verify_published_imports.py`), so it needs no edit.
   A new package reaches PyPI at the next release. The weekly verification checks out the release
   tag, so only a local run of that env from main fails for it until then.
   If the package is nested under an `entry_point_bundle`'s own path (`mloda-community` or
   `mloda-enterprise`), the bundle must also own it: add `"<name>=={version}"` to the bundle's
   own `dependencies` or a non-dev extra (see [Bundled packages](#bundled-packages)), or
   generation fails.
4. Regenerate, relock (see [Add a test-only dependency](#add-a-test-only-dependency)) and sync:

```bash
python scripts/generate_pyproject.py
uv tool run --from "uv==0.13.5" uv lock
uv sync --frozen --all-packages --extra dev
```

### Add a test-only dependency

Declare it in the package's `optional_dependencies.dev` in `config/packages.toml`,
regenerate, then relock and commit `uv.lock`:

```bash
uv tool run --from "uv==0.13.5" uv lock
```

Right after an mloda release, add `--refresh` if the new version is not found.

Relock with exactly the uv the release job pins in `.github/workflows/release.yaml`, since
that job rewrites `uv.lock` on every release: an older or newer uv can also rewrite unrelated
lock lines, and the next release commit flips them back. tox syncs every workspace
member's `dev` extra (`--all-packages` plus `extras = dev`), so root
`pyproject.toml` never repeats the entry; but it installs the lock with
`--frozen`, so a dependency missing from `uv.lock` is not installed.

### Add an optional runtime dependency to a bundle-only plugin

For a plugin that ships only inside `mloda-community` or `mloda-enterprise` (today `cryptography`
behind `mloda-enterprise[ed25519]` and `opentelemetry-api` behind `mloda-enterprise[otel]`, both
used by `mloda-enterprise-audit`; `cryptography` also by the license token module,
`mloda.enterprise.licensing.license_token`, which has no entry points and requires the extra on
import). A plugin with entry points must load without the dependency; one without may require it on
import:

1. Add the extra to the bundle's `optional_dependencies` in `config/packages.toml`. For
   `mloda-community`, also add it to the `all` extra.
2. Add the same specifier to the leaf's `optional_dependencies.dev`, repeating the default `dev`
   entries (a package's `dev` replaces them). Not its `dependencies`: a bundle install never reads them.
3. Regenerate, relock and commit `uv.lock`, as in
   [Add a test-only dependency](#add-a-test-only-dependency).
4. If a test imports the dependency, add its import name to `REQUIRED_TEST_DEPENDENCIES` in
   `tests/test_end2end/test_dev_dependencies.py`.
5. Add the install row to the README and to the install table under
   [Individual packages](#individual-packages).
6. If a module without entry points requires a third-party extra on import, add it to
   `EXTRA_ONLY_IMPORTS` in `scripts/verify_extras.py`, so release verification imports it with the extra.
   A module under `mloda/enterprise/licensing/testing/` that also imports `mloda.testing` needs no entry, because
   `scripts/verify_independent_installs.py` imports every module there with both distributions installed;
   the dependency-direction gate also checks that each third-party import there, and in the in-repo modules it
   reaches through module-level imports, is declared by those two requirements.
   It also checks that each in-repo module the kit reaches ships in a distribution they install.

Keep the floor in the bundle extra and in the leaf `dev` entry equal. `test_bundle_extra_floor_matches_leaf_extra_entry`
enforces that pair for every nested leaf the bundle wheel ships (owned leaves ship their own wheel and are skipped).

The dependency can also be a first-party sibling (`mloda-community-openlineage` behind
`mloda-enterprise[openlineage]`). Spell its floor `{version}` in both places
(`test_bundle_extra_sibling_floor_matches_leaf_dev_entry` enforces the pair); the generator adds the
bundle's workspace source. PluginLoader re-raises a missing module under the entry point's own
top-level package (`mloda`) unless the leaf declares the sibling's package as an optional root
(mloda >= 0.20, see [Optional Backends](guides/04-create-plugin-package.md#optional-backends));
otherwise its manifest must catch the missing sibling itself.

A published community leaf goes behind a bundle extra the same way, spelled `"<leaf>=={version}"`
(as `mloda-community-otel`, `mloda-community-openlineage`, `mloda-community-german-ledger` and `mloda-community-eforms` do): the
extra both owns the leaf (see
[Bundled packages](#bundled-packages)) and gates its third-party dependency.

### Add a variant to an existing plugin

Same as [Add a new package](#add-a-new-package), plus add the variant to the parent's `optional_dependencies.all`,
which only takes a variant with `published = true`.
If that extra is `["{published_children}"]`, do not edit it: set `published = true`
on the variant instead, and the placeholder picks it up.
