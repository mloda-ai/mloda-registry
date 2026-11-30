"""Simulated binary: a pure-Python CLI stand-in for a future Rust-compiled binary model.

Run as ``python -m mloda.testing.binary_model.simulated_binary`` by this repository's own tests
and, later, external consumers (wrapper repos, binary vendors, consumer FeatureGroup repos)
exercising ``conformance.py`` against their own binary: ``--version``, ``--capabilities``,
``run --config <path> [--input <path>] [--output <path>]``, the license gate, config validation,
and the Arrow IPC data path.
"""

from __future__ import annotations

import io
import json
import os
import struct
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, get_args

if TYPE_CHECKING:
    # Imported inside the run-path functions so --version and --capabilities skip the pyarrow import.
    import pyarrow as pa

from mloda.testing.binary_model import (
    COLUMN_TYPES,
    CONTRACT_VERSION,
    DATA_ERROR,
    INTERNAL_ERROR,
    IPC_END_OF_STREAM_MARKER,
    LICENSE_INVALID,
    LICENSE_MISSING,
    MESSAGE_MAX_BYTES,
    UNSUPPORTED,
    USAGE_ERROR,
)
from mloda.testing.binary_model.hash_reference import compute_expected_hash_column

PLUGIN_ID = "example_binary"
VERSION = "1.0.0"
RESERVED_INTERNAL_ERROR_OPERATION = "_conformance_internal_error"

_REQUIRED_CONFIG_KEYS = frozenset({"input_columns", "operation", "parameters", "output_columns"})


def _classify_column_type(arrow_type: pa.DataType) -> str | None:
    """Map an Arrow type to this contract's type vocabulary, or ``None`` if it is outside it
    (contract: Capabilities). Only bare ``pa.string()`` counts as this contract's ``utf8``:
    ``pa.large_string()`` and ``pa.string_view()`` are distinct Arrow types outside the
    vocabulary, not accepted as an alias for it."""
    import pyarrow as pa

    if pa.types.is_int64(arrow_type):
        return "int64"
    if pa.types.is_float64(arrow_type):
        return "float64"
    if pa.types.is_boolean(arrow_type):
        return "boolean"
    if pa.types.is_string(arrow_type):
        return "utf8"
    return None


# ---------------------------------------------------------------------------
# Compressed record batch detection: pyarrow's stream reader transparently decompresses lz4/zstd
# bodies (verified against pyarrow 25) instead of rejecting them, and its Python API doesn't expose
# ``RecordBatch.compression``, so this walks the IPC message's raw flatbuffer metadata by hand.
# ---------------------------------------------------------------------------

# org.apache.arrow.flatbuf.MessageHeader union tag for a RecordBatch message (stable wire format).
_MESSAGE_HEADER_RECORD_BATCH = 3


def _fb_bounds_check(buf: bytes, pos: int, width: int) -> None:
    """Guard against a negative or out-of-range flatbuffer offset: ``struct.unpack_from`` accepts a
    negative offset silently instead of raising, a latent hazard even though pyarrow's own verifier
    makes it unreachable today; turns any future gap into a data error (code 5), not a crash."""
    if not (0 <= pos <= len(buf) - width):
        raise _CliError(
            DATA_ERROR, "malformed input: flatbuffer offset out of range while scanning for compressed record batches"
        )


def _fb_u32(buf: bytes, pos: int) -> int:
    _fb_bounds_check(buf, pos, 4)
    value: int = struct.unpack_from("<I", buf, pos)[0]
    return value


def _fb_i32(buf: bytes, pos: int) -> int:
    _fb_bounds_check(buf, pos, 4)
    value: int = struct.unpack_from("<i", buf, pos)[0]
    return value


def _fb_u16(buf: bytes, pos: int) -> int:
    _fb_bounds_check(buf, pos, 2)
    value: int = struct.unpack_from("<H", buf, pos)[0]
    return value


def _fb_field_slot(buf: bytes, table_pos: int, field_index: int) -> int:
    """The vtable-declared byte offset of ``field_index`` within the table at ``table_pos``, or 0
    if absent. Flatbuffers: a table's first 4 bytes are a signed offset to its vtable, which starts
    with its own size and the table's size (2 bytes each), then one 2-byte offset per field."""
    soffset = _fb_i32(buf, table_pos)
    vtable_pos = table_pos - soffset
    vtable_size = _fb_u16(buf, vtable_pos)
    slot = 4 + field_index * 2
    if slot >= vtable_size:
        return 0
    return _fb_u16(buf, vtable_pos + slot)


def _fb_offset_field(buf: bytes, table_pos: int, field_index: int) -> int | None:
    """Follow a table/vector/string offset field to its absolute position, or ``None`` if the
    field is absent."""
    slot = _fb_field_slot(buf, table_pos, field_index)
    if slot == 0:
        return None
    field_pos = table_pos + slot
    return field_pos + _fb_u32(buf, field_pos)


def _fb_scalar_u8_field(buf: bytes, table_pos: int, field_index: int) -> int:
    slot = _fb_field_slot(buf, table_pos, field_index)
    if slot == 0:
        return 0
    field_pos = table_pos + slot
    _fb_bounds_check(buf, field_pos, 1)
    return buf[field_pos]


def _message_metadata_is_compressed_record_batch(metadata: bytes) -> bool:
    """Whether an Arrow IPC message's flatbuffer metadata describes a compressed record batch:
    ``Message.header_type`` (field 1) must be RecordBatch, whose ``compression`` field (field 3 of
    the RecordBatch table reached via field 2), if present, means compressed (contract: Data)."""
    buf = bytes(metadata)
    message_pos = _fb_u32(buf, 0)
    header_type = _fb_scalar_u8_field(buf, message_pos, 1)
    if header_type != _MESSAGE_HEADER_RECORD_BATCH:
        return False
    record_batch_pos = _fb_offset_field(buf, message_pos, 2)
    if record_batch_pos is None:
        return False
    return _fb_offset_field(buf, record_batch_pos, 3) is not None


def _truncate_message(text: str, max_bytes: int = MESSAGE_MAX_BYTES) -> str:
    """Bound ``text`` to at most ``max_bytes`` UTF-8 bytes, cutting only on a UTF-8 character
    boundary (contract: Data handling)."""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    suffix = "...(truncated)"
    budget = max_bytes - len(suffix.encode("utf-8"))
    if budget <= 0:
        return encoded[:max_bytes].decode("utf-8", errors="ignore")
    return encoded[:budget].decode("utf-8", errors="ignore") + suffix


class _CliError(Exception):
    """Carries the exit code and stderr message for one contract error class. ``message`` is
    always run through ``_truncate_message`` so every error path respects the 1024-byte cap, since
    several messages interpolate caller-controlled data whose length is not otherwise bounded."""

    def __init__(self, code: int, message: str, reason: str | None = None) -> None:
        message = _truncate_message(message)
        super().__init__(message)
        self.code = code
        self.message = message
        self.reason = _truncate_message(reason) if reason else None


class _ReservedConformanceInternalError(Exception):
    """Raised by the reserved conformance-only operation to deliberately reach ``main()``'s generic
    catch-all, so the code-6 message has the same shape as any other unexpected exception, rather
    than a hand-written message that bypasses it (contract: Data handling, Errors, Conformance)."""


SimulatedLicenseState = Literal["valid", "expired", "in_grace"]

_SIMULATED_LICENSE_PREFIX = "simulated-license"
_SIMULATED_LICENSE_STATES = frozenset(get_args(SimulatedLicenseState))


def simulated_license(plugin_id: str, state: SimulatedLicenseState = "valid") -> str:
    """The text of a simulated license for ``plugin_id`` in ``state``. Not a real license."""
    return f"{_SIMULATED_LICENSE_PREFIX}:{plugin_id}:{state}"


class FakeLicenseError(Exception):
    """Raised by a license check to reject a license; ``str(exc)`` is the reported reason.
    Never put the license text in it."""


def check_simulated_license(text: str, plugin_id: str) -> bool:
    """The default ``FakeBinary.check_license``: accepts ``simulated_license(plugin_id, ...)``.
    Returns True when accepted inside grace, False when plainly accepted; raises ``FakeLicenseError``
    with a fixed reason otherwise."""
    parts = text.split(":")
    if len(parts) != 3 or parts[0] != _SIMULATED_LICENSE_PREFIX or parts[2] not in _SIMULATED_LICENSE_STATES:
        raise FakeLicenseError("not a simulated license")
    if parts[1] != plugin_id:
        raise FakeLicenseError("license does not cover this plugin")
    if parts[2] == "expired":
        raise FakeLicenseError("license expired")
    return parts[2] == "in_grace"


class FakeUsageError(Exception):
    """Raised by a ``FakeOperation.validate``; reported as a usage error (code 1) with its message.
    The message reaches stderr verbatim, so never put parameter values in it."""


@dataclass(frozen=True)
class FakeOperation:
    """One operation a fake binary runs (contract: Capabilities, Configuration). ``validate`` gets the
    config after the structure and unsupported-operation checks and raises ``FakeUsageError`` for a usage
    error; ``compute`` returns columns under the config's written output names."""

    name: str
    outputs: tuple[str, ...]
    compute: Callable[[pa.Table, dict[str, Any]], tuple[pa.Schema, list[pa.Array]]]
    validate: Callable[[dict[str, Any]], None] | None = None


@dataclass(frozen=True)
class FakeBinary:
    """A fake binary's identity and operations, passed to ``main``."""

    plugin_id: str
    operations: tuple[FakeOperation, ...]
    column_types: frozenset[str] = COLUMN_TYPES
    version: str = VERSION
    check_license: Callable[[str, str], bool] = check_simulated_license

    def __post_init__(self) -> None:
        names = [op.name for op in self.operations]
        if not names:
            raise ValueError("FakeBinary needs at least one operation")
        if len(set(names)) != len(names):
            raise ValueError("FakeBinary operation names must be unique")
        if RESERVED_INTERNAL_ERROR_OPERATION in names:
            raise ValueError(f"operation name {RESERVED_INTERNAL_ERROR_OPERATION!r} is reserved")


@dataclass
class _RunArgs:
    config_path: Path
    input_path: Path | None
    output_path: Path | None


def _capabilities(binary: FakeBinary) -> dict[str, Any]:
    return {
        "contract": CONTRACT_VERSION,
        "plugin_id": binary.plugin_id,
        "operations": [op.name for op in binary.operations],
        "column_types": sorted(binary.column_types),
    }


def _parse_run_args(args: list[str]) -> _RunArgs:
    config_value: str | None = None
    input_value: str | None = None
    output_value: str | None = None
    seen_flags: set[str] = set()
    i = 0
    while i < len(args):
        arg = args[i]
        if arg in ("--config", "--input", "--output") and i + 1 < len(args):
            if arg in seen_flags:
                raise _CliError(USAGE_ERROR, f"{arg} specified more than once")
            seen_flags.add(arg)
            i += 1
            if arg == "--config":
                config_value = args[i]
            elif arg == "--input":
                input_value = args[i]
            else:
                output_value = args[i]
        else:
            raise _CliError(USAGE_ERROR, f"unrecognized run argument: {arg!r}")
        i += 1

    if config_value is None:
        raise _CliError(USAGE_ERROR, "run requires --config <path>")
    config_path = Path(config_value)
    if not config_path.is_file() or not os.access(config_path, os.R_OK):
        raise _CliError(USAGE_ERROR, f"--config path does not exist or is not readable: {config_value}")

    return _RunArgs(
        config_path=config_path,
        input_path=Path(input_value) if input_value is not None else None,
        output_path=Path(output_value) if output_value is not None else None,
    )


def _license_source() -> tuple[str, str]:
    """Return (source_name, license_text), the first of MLODA_LICENSE_FILE / MLODA_LICENSE_KEY set
    to a non-empty value (contract: License). Raises code 2 if neither is usable."""
    file_value = os.environ.get("MLODA_LICENSE_FILE", "")
    if file_value:
        path = Path(file_value)
        if not path.exists():
            raise _CliError(LICENSE_MISSING, f"MLODA_LICENSE_FILE {file_value}: not found", "not found")
        if not path.is_file():
            raise _CliError(
                LICENSE_INVALID, f"MLODA_LICENSE_FILE {file_value}: not a regular file", "not a regular file"
            )
        try:
            return "MLODA_LICENSE_FILE", path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            # UnicodeDecodeError isn't an OSError, but undecodable content is "set but unusable"
            # (contract: License), same as any other unreadable-content failure: code 3, not a crash.
            raise _CliError(
                LICENSE_INVALID, f"MLODA_LICENSE_FILE {file_value}: not readable ({exc})", f"not readable ({exc})"
            ) from exc

    key_value = os.environ.get("MLODA_LICENSE_KEY", "")
    if key_value:
        return "MLODA_LICENSE_KEY", key_value

    raise _CliError(LICENSE_MISSING, "no license source set (MLODA_LICENSE_FILE or MLODA_LICENSE_KEY)")


def _check_license(binary: FakeBinary) -> None:
    """Check the license text from the resolved source with ``binary.check_license`` (contract:
    License). A ``FakeLicenseError`` is code 3; a True return is accepted inside grace, with one
    free-form diagnostic line on stderr, never stdout, and the exit stays 0 (contract: Errors)."""
    source_name, text = _license_source()
    try:
        in_grace = binary.check_license(text.strip(), binary.plugin_id)
    except FakeLicenseError as exc:
        reason = str(exc)
        raise _CliError(LICENSE_INVALID, f"{source_name}: {reason}", reason) from exc
    if in_grace:
        print(f"{source_name}: license accepted inside its grace window", file=sys.stderr)


def _load_config(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        # UnicodeDecodeError isn't an OSError, but decode failure is a config parse failure like
        # malformed JSON: a usage error (code 1), not an uncaught crash (contract: Errors).
        raise _CliError(USAGE_ERROR, f"--config not readable: {exc}") from exc
    try:
        data = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise _CliError(USAGE_ERROR, f"--config is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise _CliError(USAGE_ERROR, "--config must be a JSON object")
    return data


def _validate_config_structure(config: dict[str, Any]) -> None:
    """Required/unknown keys, input_columns rules, output_columns uniqueness and collision with
    input_columns -- everything checked "with the document", before the operation is consulted
    (contract: Configuration, Errors)."""
    unknown = set(config) - _REQUIRED_CONFIG_KEYS
    if unknown:
        raise _CliError(USAGE_ERROR, f"unknown config keys: {sorted(unknown)}")
    missing = _REQUIRED_CONFIG_KEYS - set(config)
    if missing:
        raise _CliError(USAGE_ERROR, f"missing config keys: {sorted(missing)}")

    input_columns = config["input_columns"]
    if not isinstance(input_columns, list) or not all(isinstance(c, str) for c in input_columns):
        raise _CliError(USAGE_ERROR, "input_columns must be a list of strings")
    if not input_columns:
        raise _CliError(USAGE_ERROR, "input_columns must name at least one column")
    if len(set(input_columns)) != len(input_columns):
        raise _CliError(USAGE_ERROR, "input_columns must not contain duplicates")

    if not isinstance(config["operation"], str):
        raise _CliError(USAGE_ERROR, "operation must be a string")
    if not isinstance(config["parameters"], dict):
        raise _CliError(USAGE_ERROR, "parameters must be an object")

    output_columns = config["output_columns"]
    if not isinstance(output_columns, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in output_columns.items()
    ):
        raise _CliError(USAGE_ERROR, "output_columns must be an object of string to string")
    written_names = list(output_columns.values())
    if len(set(written_names)) != len(written_names):
        raise _CliError(USAGE_ERROR, "output_columns written names must be unique")
    if set(written_names) & set(input_columns):
        raise _CliError(USAGE_ERROR, "output_columns written names must not collide with input_columns")


def _lookup_operation(binary: FakeBinary, operation: str) -> FakeOperation | None:
    """The binary's operation, or ``None`` for the reserved conformance-only operation, which has no
    defined parameter shape or output list and bypasses those checks."""
    if operation == RESERVED_INTERNAL_ERROR_OPERATION:
        return None
    for candidate in binary.operations:
        if candidate.name == operation:
            return candidate
    raise _CliError(UNSUPPORTED, f"unsupported operation: {operation!r}")


def _validate_hash_parameters(config: dict[str, Any]) -> None:
    """The "hash" ``parameters`` validation (contract: Configuration, Errors): rejects any key
    beyond what it recognizes."""
    parameters = config["parameters"]
    unknown = set(parameters) - {"key"}
    if unknown:
        raise FakeUsageError(f"unknown hash parameters: {sorted(unknown)}")
    key = parameters.get("key")
    if key is not None and not isinstance(key, str):
        raise FakeUsageError("parameters.key must be a string")


def _check_output_columns_completeness(operation: FakeOperation, output_columns: dict[str, str]) -> None:
    expected = set(operation.outputs)
    actual = set(output_columns)
    if actual != expected:
        raise _CliError(
            USAGE_ERROR,
            f"output_columns must map exactly the operation's outputs {sorted(expected)}, got {sorted(actual)}",
        )


def _open_input_output(input_path: Path | None, output_path: Path | None) -> None:
    """Eagerly opens ``--input`` for reading and ``--output`` for writing, so a permissions problem
    or `--output` naming a directory fails here as a usage error, not an uncaught exception later
    (contract: Errors). Opening `--output` also truncates an existing file immediately (contract:
    Data handling -- an existing file is overwritten)."""
    if input_path is not None:
        if not input_path.is_file():
            raise _CliError(USAGE_ERROR, f"--input path does not exist: {input_path}")
        try:
            with input_path.open("rb"):
                pass
        except OSError as exc:
            raise _CliError(USAGE_ERROR, f"--input path is not readable: {exc}") from exc
    if output_path is not None:
        try:
            with output_path.open("wb"):
                pass
        except OSError as exc:
            raise _CliError(USAGE_ERROR, f"--output path is not creatable: {exc}") from exc


def _read_input_bytes(input_path: Path | None) -> bytes:
    if input_path is not None:
        return input_path.read_bytes()
    return sys.stdin.buffer.read()


def _open_ipc_stream_reader(source: pa.BufferReader) -> pa.RecordBatchReader:
    """Parse ``source`` as an Arrow IPC stream (not file/Feather format); anything malformed (zero
    bytes handled by the caller; garbage; the file format's ``ARROW1`` magic) fails pyarrow's own
    parsing, reported as a data error (contract: Data). A ``pa.BufferReader`` is used, not raw
    bytes, so its ``.tell()`` afterward reports bytes consumed, which
    ``_assert_no_trailing_data`` needs to detect trailing/concatenated data."""
    import pyarrow as pa

    try:
        return pa.ipc.open_stream(source)
    except pa.ArrowException as exc:
        raise _CliError(DATA_ERROR, f"input is not a valid Arrow IPC stream: {exc}") from exc


def _read_all_batches(reader: pa.RecordBatchReader) -> pa.Table:
    """Malformed record-batch data after a valid schema message fails here, not at
    ``open_stream()``, and is reported the same way: a data error (contract: Data)."""
    import pyarrow as pa

    try:
        table = reader.read_all()
        table.validate(full=True)
    except pa.ArrowException as exc:
        raise _CliError(DATA_ERROR, f"malformed record batch data: {exc}") from exc
    return table


def _assert_no_trailing_data(buffer_reader: pa.BufferReader, raw: bytes) -> None:
    """The whole input buffer must be consumed by the one logical IPC stream; leftover bytes (a
    concatenated stream, or trailing garbage) is a data error (contract: Data). Distinct from
    ``_assert_ends_with_eos_marker``: a truncated buffer's reader position also ends at
    ``len(raw)`` via physical EOF, so that failure is caught by the marker check first, before this
    one runs."""
    if buffer_reader.tell() != len(raw):
        raise _CliError(DATA_ERROR, "trailing data after the end of the Arrow IPC stream")


def _assert_ends_with_eos_marker(raw: bytes) -> None:
    """ "truncated" means end of file without the end-of-stream marker, not "no more batches"
    (contract: Data); checked on the raw trailing bytes since pyarrow's own reader accepts a
    stream without it."""
    if raw[-len(IPC_END_OF_STREAM_MARKER) :] != IPC_END_OF_STREAM_MARKER:
        raise _CliError(DATA_ERROR, "input stream is truncated: missing the end-of-stream marker")


def _assert_no_compressed_record_batch(raw: bytes) -> None:
    """Malformed message metadata encountered while sweeping the raw bytes for a compressed
    record-batch body must be reported the same way as any other malformed record-batch data: a
    data error (contract: Data), not an uncaught ``pa.ArrowException``."""
    import pyarrow as pa

    try:
        message_reader = pa.ipc.MessageReader.open_stream(pa.py_buffer(raw))
        while True:
            try:
                message = message_reader.read_next_message()
            except StopIteration:
                return
            if message.type == "record batch" and _message_metadata_is_compressed_record_batch(message.metadata):
                raise _CliError(DATA_ERROR, "input contains a compressed record batch body, which is not supported")
    except pa.ArrowException as exc:
        raise _CliError(DATA_ERROR, f"malformed input while scanning for compressed record batches: {exc}") from exc


def _validate_input_schema(schema: pa.Schema, input_columns: list[str], column_types: frozenset[str]) -> None:
    """The stream's schema must contain exactly ``input_columns``, in any order, without
    duplicates (data error); each field's type must then be from the vocabulary (unsupported
    error); presence errors precede type errors (contract: Data)."""
    names = list(schema.names)
    if len(set(names)) != len(names):
        raise _CliError(DATA_ERROR, f"input schema has duplicate field names: {names}")
    if set(names) != set(input_columns):
        raise _CliError(
            DATA_ERROR,
            f"input schema must contain exactly input_columns {sorted(input_columns)}, got {sorted(names)}",
        )
    for field in schema:
        if _classify_column_type(field.type) not in column_types:
            raise _CliError(UNSUPPORTED, f"column {field.name!r} has an unsupported type: {field.type!r}")


def _compute_hash_output(table: pa.Table, config: dict[str, Any]) -> tuple[pa.Schema, list[pa.Array]]:
    """Runs "hash" row by row, reading each row's values in ``input_columns`` order (not stream
    field order), producing the operation's single output column under its configured name, typed int64
    (contract: Data, Configuration). Uses ``compute_expected_hash_column`` -- the same algorithm
    ``HashOperationConformanceMixin`` computes expected values with, so the two can't drift. Builds
    a fresh output schema, so no input Arrow metadata is ever propagated to the output. Single-output
    operations only: it reads the one written name."""
    import pyarrow as pa

    from mloda.testing.binary_model.arrow_arrays import array_from_values

    input_columns = config["input_columns"]
    key: str | None = config["parameters"].get("key")
    written_name = next(iter(config["output_columns"].values()))
    columns = {name: table.column(name).to_pylist() for name in input_columns}
    values = compute_expected_hash_column(columns, input_columns, key)
    output_schema = pa.schema([pa.field(written_name, pa.int64())])
    return output_schema, [array_from_values(values, pa.int64())]


HASH_OPERATION = FakeOperation("hash", ("result",), _compute_hash_output, _validate_hash_parameters)
EXAMPLE_BINARY = FakeBinary(PLUGIN_ID, (HASH_OPERATION,))


def _build_ipc_stream_bytes(schema: pa.Schema, arrays: list[pa.Array]) -> bytes:
    """Write ``arrays`` (aligned to ``schema``) to Arrow IPC stream bytes, ending with the
    end-of-stream marker. Zero rows produces a schema-only stream (no record-batch message at all,
    not one with zero rows) (contract: Data -- a schema-only input yields a schema-only output)."""
    import pyarrow as pa

    num_rows = len(arrays[0]) if arrays else 0
    buf = io.BytesIO()
    with pa.ipc.new_stream(buf, schema) as writer:
        if num_rows > 0:
            writer.write_batch(pa.record_batch(arrays, schema=schema))
    return buf.getvalue()


def _write_output_bytes(data: bytes, output_path: Path | None) -> None:
    """Shared write path for both transports (contract: Invocation), so stdin/stdout and
    ``--input``/``--output`` behave identically."""
    if output_path is not None:
        output_path.write_bytes(data)
        return
    sys.stdout.buffer.write(data)
    sys.stdout.buffer.flush()


def _run_data_stage(
    binary: FakeBinary, operation: FakeOperation | None, raw: bytes, config: dict[str, Any], output_path: Path | None
) -> None:
    """Parse the input as an Arrow IPC stream and run the configured operation, writing the result
    to stdout or ``--output`` (contract: Data). Reads the whole input into memory first; a real
    Rust binary should stream batches instead (contract: Invocation), acceptable for this stub.
    """
    import pyarrow as pa

    if len(raw) == 0:
        raise _CliError(DATA_ERROR, "input is zero bytes, not an Arrow IPC stream")

    if operation is None:
        # Reserved conformance-only operation: reaches the data stage and deliberately fails via a
        # genuine, distinctly-named exception, letting it fall through to main()'s generic
        # catch-all -- the same path any other unexpected exception takes -- so the kit can
        # provoke code 6 on demand with that catch-all's own message shape (contract: Conformance).
        raise _ReservedConformanceInternalError("deliberate internal error for conformance testing")

    buffer_reader = pa.BufferReader(pa.py_buffer(raw))
    reader = _open_ipc_stream_reader(buffer_reader)
    _validate_input_schema(reader.schema, config["input_columns"], binary.column_types)
    _assert_ends_with_eos_marker(raw)
    _assert_no_compressed_record_batch(raw)
    table = _read_all_batches(reader)
    _assert_no_trailing_data(buffer_reader, raw)

    output_schema, output_arrays = operation.compute(table, config)
    _write_output_bytes(_build_ipc_stream_bytes(output_schema, output_arrays), output_path)


def _run_command(binary: FakeBinary, args: list[str]) -> int:
    run_args = _parse_run_args(args)
    _check_license(binary)
    config = _load_config(run_args.config_path)
    _validate_config_structure(config)
    operation = _lookup_operation(binary, config["operation"])
    if operation is not None:
        if operation.validate is not None:
            try:
                operation.validate(config)
            except FakeUsageError as exc:
                raise _CliError(USAGE_ERROR, str(exc)) from exc
        _check_output_columns_completeness(operation, config["output_columns"])
    _open_input_output(run_args.input_path, run_args.output_path)
    raw = _read_input_bytes(run_args.input_path)
    _run_data_stage(binary, operation, raw, config, run_args.output_path)
    return 0


def _dispatch(binary: FakeBinary, argv: list[str]) -> int:
    if argv == ["--version"]:
        print(f"{binary.plugin_id} {binary.version}")
        return 0
    if argv == ["--capabilities"]:
        print(json.dumps(_capabilities(binary)))
        return 0
    if argv and argv[0] == "run":
        return _run_command(binary, argv[1:])
    raise _CliError(
        USAGE_ERROR, "usage: --version | --capabilities | run --config <path> [--input <path>] [--output <path>]"
    )


def _emit_error(code: int, message: str, reason: str | None = None) -> None:
    payload: dict[str, object] = {"code": code, "message": message}
    if reason is not None:
        payload["reason"] = reason
    print(json.dumps(payload), file=sys.stderr)


def _reconfigure_streams_utf8_lf() -> None:
    """This reference binary writes UTF-8 with `\\n` line endings regardless of platform locale (not a
    contract requirement: readers accept CRLF). Guarded with a broad ``except`` since ``sys.stdout``/``sys.stderr`` may
    have been replaced by something without a ``reconfigure`` method (e.g. under test capture)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", newline="\n")
        except (AttributeError, ValueError, OSError):
            pass


def main(binary: FakeBinary = EXAMPLE_BINARY) -> int:
    _reconfigure_streams_utf8_lf()
    try:
        return _dispatch(binary, sys.argv[1:])
    except _CliError as exc:
        _emit_error(exc.code, exc.message, exc.reason)
        return exc.code
    except Exception as exc:
        # Only the exception's class name is reported, never str(exc), which is unbounded and
        # could leak caller data for an arbitrary exception (contract: Data handling).
        _emit_error(INTERNAL_ERROR, _truncate_message(f"internal error: {type(exc).__name__}"))
        return INTERNAL_ERROR


if __name__ == "__main__":
    sys.exit(main())
