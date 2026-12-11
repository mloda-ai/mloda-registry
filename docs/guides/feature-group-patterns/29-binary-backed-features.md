# Pattern 29: Binary-Backed Features

Run a compiled binary (a model shipped as a wheel, usually license-gated) as the compute step of a FeatureGroup.

**What**: A FeatureGroup that sends selected columns to an external executable over Arrow IPC and attaches the returned columns.
**When**: The model is a black box built outside Python (Rust, C++), and the vendor gates it with a license.
**Why**: One mixin owns the process envelope (binary resolution, minimal environment, transport, error mapping), so a plugin only declares options and maps the result.
**Where**: Mixin in `mloda.community.feature_groups.binary_model` (Apache-2.0); the template for a paid plugin in `mloda.enterprise.feature_groups.binary_example`.
**How**: Subclass `BinaryModelMixin` next to `FeatureGroup`, set `BINARY_PLUGIN_ID` and `BINARY_WHEEL_DISTRIBUTION`, call `run_binary_model()` from `calculate_feature()`.

## Key Characteristic

| Class attribute | Meaning |
|-----------------|---------|
| `BINARY_PLUGIN_ID` | Import package of the wheel that ships the binary (`from <id> import binary_path`); also the id the license entitles |
| `BINARY_WHEEL_DISTRIBUTION` | The wheel's PyPI distribution name, distinct from `BINARY_PLUGIN_ID` (the import name); used in `packages.toml` |
| `BINARY_INSTALL_EXTRA` | Optional; the bundle extra that brings the wheel (e.g. `mloda-enterprise[anonymizer]`), named in the missing-wheel error. Leave unset when the wheel is installed directly |
| `BINARY_COMMAND_OVERRIDE` | Explicit argv prefix or path used instead of the wheel; tests point it at the simulated binary. No environment variable can redirect the binary. Only argv[0] is stat-ed for the capability cache key, so a program named later in the override (e.g. `[sys.executable, "-m", "pkg"]`) is cached per process; call `clear_capability_cache()` (from `mloda.community.feature_groups.binary_model.binary`) after it changes |
| `LICENSE_FILE_OVERRIDE`, `LICENSE_KEY_OVERRIDE` | Values for `MLODA_LICENSE_FILE` / `MLODA_LICENSE_KEY` in the binary's environment; unset, the caller's own values are forwarded, an empty string suppresses that forwarding, and a non-empty value for either stops both caller variables being forwarded |
| `BINARY_TIMEOUT_SECONDS` | Wall-clock limit per `run` invocation, probes excluded; on timeout the whole process group is terminated on POSIX, only the child on Windows, and `BinaryTerminatedError` raised |
| `BINARY_PROBE_TIMEOUT_SECONDS` | Wall-clock limit per probe (each of `--version` and `--capabilities`, default 60s); on timeout the whole process group is terminated on POSIX, only the child on Windows, and `BinaryNotRunnableError` raised |
| `FILE_TRANSPORT_THRESHOLD_BYTES` | Inputs above it travel through `--input` / `--output` files instead of stdin / stdout |
| `MAX_BATCH_BYTES` | Upper bound per record batch sent to the binary; oversized batches are split until they fit, keeping `utf8` arrays clear of the 2 GiB offset limit |
| `MAX_BATCH_ROWS` | Upper bound on rows per record batch; keeps a binary's output arrays clear of the offset limit when it writes more bytes per row than it reads |

`license_source()` returns the name of the source the binary will read (`MLODA_LICENSE_FILE`, `MLODA_LICENSE_KEY`, `LICENSE_FILE_OVERRIDE` or `LICENSE_KEY_OVERRIDE`), or `None` when none is set; it never returns the value. It does not see a fallback added in an overridden `binary_environment`, so a plugin checks it for `None` to decide when its own fallback applies instead of repeating the precedence.

`LicenseMissingError` and `LicenseInvalidError` (both `LicenseError`) also carry `reason`, the binary's optional non-empty string `reason` field (codes 2 and 3) when it sends one, else the message without its source prefix (equal to `message` when the binary words the prefix differently), and `source`, the names `license_source()` returns, or `None` when `binary_environment` adds or replaces the license.

The wheel is imported inside the call, never at module level of the FeatureGroup or its `manifest.py`: mloda's plugin loader aborts discovery on a `ModuleNotFoundError` it does not know as optional, and a missing wheel must only fail the call.

## Complete Example

```python
import json
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import pyarrow as pa
from mloda.provider import ComputeFramework, FeatureGroup, FeatureSet, property_spec
from mloda.user import Feature, FeatureName, Options
from mloda.user.pyarrow import PyArrowTable

from mloda.community.feature_groups.binary_model.errors import BinaryUsageError
from mloda.community.feature_groups.binary_model.mixin import BinaryModelMixin


def _is_column_list(value: object) -> bool:
    return isinstance(value, (list, tuple)) and bool(value) and all(isinstance(v, str) and v for v in value)


def _is_parameters_mapping(value: object) -> bool:
    return isinstance(value, dict) and all(isinstance(key, str) for key in value)


class BinaryExampleFeatureGroup(BinaryModelMixin, FeatureGroup):
    """Keyed hash of the configured columns, computed by the ``example_binary`` wheel."""

    BINARY_PLUGIN_ID = "example_binary"
    BINARY_WHEEL_DISTRIBUTION = "mloda-example-binary"
    OUTPUT_KEY = "result"
    OPERATION = "binary_operation"
    INPUT_COLUMNS = "binary_input_columns"
    PARAMETERS = "binary_parameters"

    PROPERTY_MAPPING: ClassVar = {
        OPERATION: property_spec("Operation the binary runs", strict=True, allowed_values={"hash": "Keyed hash"}),
        INPUT_COLUMNS: property_spec(
            "Frame columns sent to the binary, in operation order", match_guard=_is_column_list
        ),
        PARAMETERS: property_spec(
            "Operation parameters passed through unchanged", default=None, match_guard=_is_parameters_mapping
        ),
    }

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PyArrowTable}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature.not_typed(name) for name in options.get(self.INPUT_COLUMNS)}

    @classmethod
    def match_feature_group_criteria(
        cls, feature_name: FeatureName | str, options: Options, data_access_collection: Any = None
    ) -> bool:
        if options is None or options.get(cls.OPERATION) != "hash":
            return False
        if not _is_column_list(options.get(cls.INPUT_COLUMNS)):
            return False
        parameters = options.get(cls.PARAMETERS)
        return parameters is None or _is_parameters_mapping(parameters)

    @classmethod
    def calculate_feature(cls, data: pa.Table, features: FeatureSet) -> pa.Table:
        runs: dict[tuple[str, tuple[str, ...], str], pa.ChunkedArray] = {}  # identical options share one binary run
        for feature in features.features:
            columns: Sequence[str] = feature.options.get(cls.INPUT_COLUMNS)
            parameters: Mapping[str, Any] = feature.options.get(cls.PARAMETERS) or {}
            operation = feature.options.get(cls.OPERATION)
            key = (operation, tuple(columns), json.dumps(parameters, default=repr))
            if key not in runs:
                result = cls.run_binary_model(data, columns, operation, parameters, {cls.OUTPUT_KEY: feature.name})
                runs[key] = result.column(feature.name)
            elif feature.name in data.column_names:
                raise BinaryUsageError(
                    f"output_columns written names collide with existing table columns: {[feature.name]}"
                )
            data = data.append_column(feature.name, runs[key])
        return data
```

The feature name becomes the written output column, so one class serves any number of hashed features (features with identical options share one binary run):

```python
from mloda.user import Feature, Options

feature = Feature(
    "customer_hash", Options(context={"binary_operation": "hash", "binary_input_columns": ["first_name", "last_name"]})
)
```

## What `run_binary_model()` Does

Before the binary runs, in this order: resolves and probes the binary (`--version`, `--capabilities`; a missing wheel or a path that does not exist is `BinaryNotInstalledError`; a wrong `contract`, an empty `BINARY_COMMAND_OVERRIDE`, a non-executable path or a failed probe is `BinaryNotRunnableError`), rejects a bare string for `input_columns`, an input column absent from the frame or a written name that collides with any frame column (`BinaryUsageError`), an operation the binary does not list or a column type outside `int64`, `float64`, `utf8`, `boolean` (`UnsupportedError`), and a single string cell of 2 GiB or more (`DataError`). Nothing is ever computed in Python instead. From `mloda-community-binary-model` 0.12.0 (earlier releases reject any list column with `UnsupportedError`), a single `list`/`large_list` column of utf8 values is flattened, sent as `utf8`, and each output re-nested to the input's shape (null rows and empty lists kept); a list column mixed with other input columns, or with non-string values, is `UnsupportedError`, and one with no elements returns empty-shaped list outputs (`large_string` values when the frame uses `large_string` anywhere, else `utf8`), whatever type the operation would return, without starting the binary: only the usage checks run, no probe, license, operation or column-type check.

Then it projects the frame to the input columns, strips Arrow metadata, casts `large_string` and `string_view` to `utf8`, writes the config to a file in a private per-invocation directory under `<temp>/mloda-binary-<uid>/` (`<temp>/mloda-binary-<user>/` on Windows, where the parent and each invocation directory are created owner-only, and an existing parent that is a junction, not a directory, not owned by the user, or writable by another user is refused with `UnsafeInvocationDirectoryError`: delete it so it is recreated), runs the binary with a minimal environment (the two license variables, `PATH`, a fixed `C.UTF-8` locale, and `SYSTEMROOT` on Windows), and verifies the answer: output column set, types, row count and array contents (for example invalid UTF-8), else `OutputContractError`. `utf8` outputs are cast back to `large_string` when the frame uses it. The directory is removed on every exit path, and a directory left behind by a killed process is removed by a later run.

| Raised | Exit code | Meaning |
|--------|-----------|---------|
| `BinaryNotInstalledError` | none | The binary is not there (wheel or file missing) |
| `BinaryNotRunnableError` | none | The binary is there but could not be probed, spawned or given a directory |
| `UnsafeInvocationDirectoryError` | none | The invocation parent directory was refused |
| `BinaryUsageError` | 1 | Bad flags, paths or config |
| `LicenseMissingError` | 2 | No license source set |
| `LicenseInvalidError` | 3 | License unreadable, expired or not entitled to `BINARY_PLUGIN_ID` |
| `UnsupportedError` | 4 | Operation or column type the binary does not support |
| `DataError` | 5 | Malformed input or schema mismatch |
| `BinaryInternalError` | 6 | The binary crashed or reported an internal error |
| `BinaryTerminatedError` | 6 | The mixin terminated it (timeout) |
| `OutputContractError` | 6 | Exit 0 but the output broke the contract |

The first three subclass `BinaryUnavailableError`. All are `ValueError` subclasses carrying `code` and `message`. `run_binary_model(..., timeout=)` replaces `BINARY_TIMEOUT_SECONDS` and `BINARY_PROBE_TIMEOUT_SECONDS` for that call only; it bounds each process, not the whole call. The binary's `--version` and exit code are logged at debug level; the config (which may carry secrets) never is. Stderr from a successful run is logged at WARNING, bounded, so a binary must never write cell values or parameter values there.

The license never influences matching. A binary-backed FeatureGroup matches on its name and options alone; without a usable license the feature still resolves and the run fails with `LicenseMissingError` or `LicenseInvalidError`, after the grace window's WARNING. It never yields to another FeatureGroup: mloda matches once at prepare and never re-matches, two matching groups are a `Multiple feature groups found` error, and a quiet change of implementation would change the tokens a data user joins on without anyone deciding it. A steward who wants a different group while the paid one is unavailable disables it on purpose, with `PluginCollector.disabled_feature_groups({BinaryExampleFeatureGroup})` or a [domain](19-domain.md), and records the change. Only `BinaryNotInstalledError` may be handled by degrading, never by swapping in another implementation; `UnsafeInvocationDirectoryError` and `BinaryNotRunnableError` fail closed.

## Test

Point the class at the simulated binary from `mloda-testing[binary-model]` and give it the simulated license:

```python
import sys

from mloda.testing.binary_model.simulated_binary import simulated_license


class StubExample(BinaryExampleFeatureGroup):
    BINARY_COMMAND_OVERRIDE = [sys.executable, "-m", "mloda.testing.binary_model.simulated_binary"]
    LICENSE_KEY_OVERRIDE = simulated_license("example_binary")
```

A subclass that matches the same features takes over its parent wherever its module is imported ([matching process](https://github.com/mloda-ai/mloda/blob/0.23.0/docs/docs/in_depth/feature-group-matching.md#matching-process)); an entry point imports it in every environment that installs the package. Keep stubs in test modules and name the class a test means with `PluginCollector.enabled_feature_groups`. This also matters because the `mloda-enterprise` bundle, wherever it is installed, registers its FeatureGroups through entry points: a copy of the Complete Example would otherwise match alongside the real group (`Multiple feature groups found`).

Other license states come from the same function: `simulated_license(plugin_id, "expired")` and `simulated_license(plugin_id, "in_grace")`.

The simulated license is not a license: only the simulated binary and fakes built on it accept it. Signed test tokens (signed with a published test key) are in `mloda.enterprise.licensing.testing.license_vectors`, the token-verifying fake is `mloda.enterprise.licensing.testing.licensed_binary`, and `LicenseTokenConformanceMixin` is in `mloda.enterprise.licensing.testing.conformance`. A host for a token-verifying binary is `class TestX(HashOperationConformanceMixin, LicenseTokenConformanceMixin, BinaryModelConformanceBase)` with its own `binary_cmd`; the mixin goes before the base, and it also replaces the base's valid, expired, other-plugin and in-grace fixtures with test-signed tokens, so a binary built with production keys only overrides those as well as the token fixtures. They are for binaries that verify tokens and need `mloda-testing[binary-model]` plus `mloda-enterprise[ed25519]`. Real issuance signs and verifies with `mloda.enterprise.licensing.license_token`, and the private signing key stays out of every repo and CI.

Expected values come from `mloda.testing.binary_model.hash_reference.compute_expected_hash_column`. Cover the three levels of the [testing guide](10-testing-guide.md); at level 3 pass `compute_frameworks=[PyArrowTable]` and `PluginCollector.enabled_feature_groups({StubExample, ApiDataFG})` (the `api_data` reader must stay enabled alongside your class). The production class without an override must raise `BinaryNotInstalledError`, and a run without a license `LicenseMissingError`.

For diagnostics after a non-zero exit, catch `BinaryModelError` from
`mloda.community.feature_groups.binary_model.errors`; in a test using
`with pytest.raises(BinaryModelError) as excinfo:`, read `excinfo.value.stderr_excerpt`.
It is `str | None`: the last five non-blank lines found in stderr's last 64 KiB,
capped at 1024 UTF-8 bytes, or `None` when no diagnostics are captured. It defaults to
`None` on directly constructed errors. This failure excerpt is not automatically
included in the exception message, exception notes or logs.

For `AnonymizerFeatureGroup` subclasses, `mloda-testing[binary-model]` also ships an `hmac_sha256` fake; `--plugin-id` makes it answer as `anonymizer_binary` (an argument, not an env var: the mixin passes the binary a minimal environment):

```python
import sys

from mloda.enterprise.feature_groups.anonymizer.anonymizer_feature_group import AnonymizerFeatureGroup
from mloda.testing.binary_model.simulated_binary import simulated_license


class StubAnonymizer(AnonymizerFeatureGroup):
    BINARY_COMMAND_OVERRIDE = [
        sys.executable,
        "-m",
        "mloda.testing.binary_model.hmac_fake_binary",
        "--plugin-id",
        "anonymizer_binary",
    ]
    LICENSE_KEY_OVERRIDE = simulated_license("anonymizer_binary")
```

Expected values come from `mloda.testing.binary_model.hmac_sha256_reference.compute_expected_hmac_sha256_column`. It accepts the simulated license.

To fake a binary with another operation, build a `FakeBinary` of `FakeOperation`s and call `simulated_binary.main(binary)` from your own module's `__main__`. A `validate` raises `FakeUsageError` for a usage error, and its message goes to stderr as-is, so it must not carry parameter values; `hmac_fake_binary` is the worked example. A fake with its own license format passes `check_license` to `FakeBinary`, a function of the license text and the plugin id that raises `FakeLicenseError` with a reason to reject (the reason must never carry the license text) and returns True when the license is accepted inside its grace window; `mloda.enterprise.licensing.testing.licensed_binary` is the worked example.

### Child processes

`BINARY_COMMAND_OVERRIDE` and the license overrides are class attributes, so a process the test starts (a CLI, a server, a `multiprocessing` spawn worker) runs the production class and imports the wheel. Fake the wheel instead: a `<BINARY_PLUGIN_ID>` package whose `binary_path()` returns an executable running the simulated binary (one path, not an argv, so a wrapper script; POSIX only):

```python
import os
import shlex
import subprocess
import sys
from pathlib import Path

from mloda.testing.binary_model.simulated_binary import simulated_license


def write_fake_wheel(root: Path) -> None:
    package = root / "example_binary"
    package.mkdir()
    wrapper = package / "simulated"
    python = shlex.quote(sys.executable)
    wrapper.write_text(f'#!/bin/sh\nexec {python} -m mloda.testing.binary_model.simulated_binary "$@"\n')
    wrapper.chmod(0o755)
    (package / "__init__.py").write_text(
        "from pathlib import Path\n\n\ndef binary_path() -> Path:\n    return Path(__file__).with_name('simulated')\n"
    )


def child_environment(root: Path) -> dict[str, str]:
    env = {**os.environ, "MLODA_LICENSE_KEY": simulated_license("example_binary")}
    env.pop("MLODA_LICENSE_FILE", None)  # the binary reads the file first
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(root), env.get("PYTHONPATH")]))
    return env


def test_cli(tmp_path: Path) -> None:
    write_fake_wheel(tmp_path)
    subprocess.run([sys.executable, "-m", "my_plugin.cli"], env=child_environment(tmp_path), check=True)
```

Limits: a `multiprocessing` spawn or forkserver worker (forkserver is the Linux default from Python 3.14) takes its `sys.path` from the parent, so also call `monkeypatch.syspath_prepend(str(tmp_path))` in the parent; a `python -I` or `-E` child ignores `PYTHONPATH` and cannot be faked this way.

### Against the real wheel

The stub above stays the fast-tests path; a suite that needs the actual compiled binary points the production class at it directly, no `BINARY_COMMAND_OVERRIDE`. The shared test-signed license (`valid_license_token` from `mloda.enterprise.licensing.testing.license_vectors`) is accepted only by a test-key build:

```python
from mloda.enterprise.licensing.testing.license_vectors import valid_license_token


class RealWheelExample(BinaryExampleFeatureGroup):
    LICENSE_KEY_OVERRIDE = valid_license_token(["example_binary"])
```

See `tests/test_binary_model_real/` for the full suite.

In the checkout, `uv pip install mloda-example-binary` gives the release build from PyPI (the dev venv has no `pip`, and re-running the documented `uv sync --all-packages --extra dev` removes the wheel again; `--all-extras` would install it through the `wheel` extra). It trusts only production keys, so it rejects the shared test-signed license vectors (`mloda.enterprise.licensing.testing.license_vectors`) as an unknown key id. Run the suite on its own, in the dev environment, with `pytest tests/test_binary_model_real/`. Against the release build it covers the version and capabilities probes and both license error paths; the end-to-end test skips. That test needs a test-key build, made by the wheel's maintainers. Test-key wheels are never published, because they accept a publicly known signing key.

Keep the rest of the repo's suite out of a run that has the wheel: it assumes the wheel is absent, and two guards fail loudly if the wheel is installed by accident. Running only `tests/test_binary_model_real/` never hits them.

The full expired/in-grace/valid license state machine is covered against the real compiled binary in the wheel's own CI across platforms, so it is not duplicated here. The plain `tox` gate never installs the wheel, so the suite is skipped there; the `real-wheel` CI job installs the release wheel from `uv.lock` and runs the suite; `tox -e real-wheel` reproduces that locally in its own environment, leaving the dev `.venv` untouched. The job covers the platforms the wheel's CI runs natively: Linux x86_64, macOS Intel and Windows x86_64. Linux aarch64 is left out because the wheel's CI only smoke-tests it under emulation, and macOS Apple silicon is left out because GitHub's hosted arm64 macOS runners are often unavailable. The probe's own logic is covered unconditionally against the token-verifying simulated binary (`licensed_binary`) by `tests/test_binary_model_real/test_probe_classification.py`. The skipped end-to-end test is a decision, not a gap: CI holds no production license and no access to the wheel's sources, so no secret can leak. The wheel's CI covers a valid license with a test-key build, and a production-license run is a manual check when a production key is issued.

## Packaging Rules

- `mloda-testing[binary-model]` (the stub, the HMAC fake, Arrow helpers) is a `dev` extra only; nothing under `mloda/community/` or `mloda/enterprise/` imports `mloda.testing` at runtime. The one shipped (non-test) directory that imports it, `mloda/enterprise/licensing/testing/`, is test tooling.
- The contract rules (constants, line parsing) live in `mloda.community.feature_groups.binary_model.contract`; output stream reading and verification live in the mixin. `mloda-testing[binary-model]` depends on the published `mloda-community-binary-model` to import them, since the kit checks what the mixin accepts; never the reverse. The mixin's own tests import the kit and the kit imports the mixin, a test-time loop only, never a distribution cycle: the kit's `binary-model` extra brings only the mixin package. Binary FeatureGroup authors can depend on `mloda-community-binary-model` (plus its `pyarrow` extra) alone.
- The wheel is never a hard dependency of the plugin package; without it the call rejects, discovery still works.
- CRLF line endings in `--version` and `--capabilities` output (and in stderr error lines) are accepted.
- A binary that implements the contract is verified with `mloda.testing.binary_model.conformance.BinaryModelConformanceBase`, the same kit the simulated binary passes. A binary may send an optional non-empty string `"reason"` (same byte cap as `message`) with codes 2 and 3 so `LicenseError.reason` does not depend on its message prefix; the kit treats a null or empty one as absent and fails a non-string or oversized one. The kit is a core `ConformanceSuite`: a misspelled hook name fails at class creation with `HookError`, and redefining or skip-marking a kit test needs a `switched_off = {"<test>": Cause.<X>}` entry (`from mloda.provider import Cause`), else `SwitchedOffError`. A shared intermediate host base must be declared `suite_base=True`, a class or module skip mark needs every kit test declared `Cause.ENVIRONMENT` in `switched_off`, and a helper name close to a hook name raises `HookError`, so rename it. The mixin may send zero-row record batches between non-empty ones, and a binary must accept them without changing the result; the kit checks this. An operation limited to one input column must set `max_input_columns = 1` (otherwise the kit's schema checks stop at the config stage), and one with required parameters overrides `required_parameters()`. A binary without `utf8` overrides `default_input_schema()` and `default_input_rows()` with advertised types, and a kit check fails fast when they use an unadvertised type. An `hmac_sha256` binary also mixes in `HmacSha256OperationConformanceMixin`; its expected values come from `mloda.testing.binary_model.hmac_sha256_reference`. The conformance kit covers the contract; `LicenseTokenConformanceMixin` adds the signed-token checks (a tampered signature, a missing `plugins` claim, a token that is not yet valid, an unknown key id, and the claim-format checks: timestamps without seconds or in compact form, an unpadded `max_release_date`, a non-integer `v`), which a binary with production keys only overrides like the other token fixtures.
- The wheel's distribution (`BINARY_WHEEL_DISTRIBUTION`) is declared under `optional_dependencies` with a version range whose floor excludes every wheel release that trusts no production license key, never under `dependencies` or `dev`; install it with `pip install mloda-example-binary`.
- The `wheel` extra lives on each binary leaf (`mloda-enterprise-binary-example`, `mloda-enterprise-anonymizer`), which ship inside the `mloda-enterprise` bundle. The bundle re-exports only the anonymizer's wheel (`mloda-enterprise[anonymizer]`); the example's wheel is installed directly.
- Contract versions: the mixin accepts exactly the contract version its `--capabilities` check was written for. A contract bump ships as a new wheel minor (each leaf's `wheel` extra and the bundle extra cap the minor) together with a mixin release that accepts the new and the previous contract; the extras' ranges move only after that release. Dropping the previous contract is a breaking mixin change, since leaves and the bundle depend on the mixin without an upper bound.

## From the example to a paid FeatureGroup

`AnonymizerFeatureGroup` (`mloda-enterprise-anonymizer`) pseudonymizes one utf8 column with keyed HMAC-SHA256 through the `anonymizer_binary` wheel (`PyArrowTable` only). Each token is 64 lowercase hex characters; nulls stay null.

| Option | Meaning |
|--------|---------|
| `pseudonymization_algorithm` | Strict; only `hmac_sha256` |
| `pii_key_handle` | Credential handle whose `key` field holds the key (64 hex characters); a group option |
| `in_features` | The single source column |

Register `Credential(key=...)` under the handle in the `DataAccessCollection` (see [Secrets](11-options.md#secrets)). Errors never echo the key. A malformed key is rejected before the binary runs. A key with leading or trailing whitespace is refused too, so strip one read from a file: `Credential(key=Path("pii.key").read_text().strip())`. The license comes from `MLODA_LICENSE_FILE` or `MLODA_LICENSE_KEY`, as for any binary FeatureGroup.

```python
import os

from mloda.user import Credential, DataAccessCollection, Feature, Options

feature = Feature(
    "pseudonymized_email",
    Options(
        group={"pii_key_handle": "pii-key"},
        context={"pseudonymization_algorithm": "hmac_sha256", "in_features": "email"},
    ),
)
access = DataAccessCollection(
    credentials={"pii-key": Credential(key=os.environ["PII_KEY"])}
)  # pass as data_access_collection=
```

The string form `email__hmac_sha256_pseudonymized` works with `pii_key_handle` in the group options. `pip install "mloda-enterprise[anonymizer]"` brings the wheel and pyarrow.

The key is the raw 32-byte HMAC key (64 hex); the binary does no key derivation. To get the same tokens as the `anonymizer-rs` tool, pass the key it derives from its master key file (HKDF-SHA256, no salt, info `anonymizer-rs-anon`, over the file's raw bytes); hex-encoding a 32-byte master key file itself passes the format check but its tokens never match.

```python
import hashlib, hmac, pathlib

master = pathlib.Path("master.key").read_bytes()
prk = hmac.new(bytes(32), master, hashlib.sha256).digest()
print(hmac.new(prk, b"anonymizer-rs-anon\x01", hashlib.sha256).hexdigest())
```

A master key of 32 bytes `0x11` gives `14dd3905a43d3e02b42887fea94185e3881af0b62c8d5f6a7ccf470df9446477`.

## Combines With

- **Pattern 9 (Framework-specific)**: the transport is Arrow, so restrict to `PyArrowTable` (Polars is Arrow-backed too)
- **Pattern 11 (Options)**: the operation and its columns are `context` options; the feature name is the output
