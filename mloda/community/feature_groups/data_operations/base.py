"""Shared constants and utilities for all data operation feature groups."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from enum import Enum
from typing import Any, NamedTuple, TypeVar, cast

from mloda.provider import (
    Cause,
    DefaultOptionKeys,
    Divergence,
    DivergenceKind,
    FeatureChainParserMixin,
    FeatureGroup,
    FeatureSet,
    OperationFeatureGroup,
)
from mloda.user import Feature, FeatureName, Options

from mloda.community.feature_groups.data_operations.helper_columns import copy_columns, drop_columns
from mloda.community.feature_groups.data_operations.mask_utils import MASK_KEY, parse_mask_spec

T = TypeVar("T")


def overflow_gap(subtypes: frozenset[str], reason: str) -> Divergence:
    """Build the GAP record for an integer operation that does not raise on overflow."""
    return Divergence(kind=DivergenceKind.GAP, cause=Cause.BACKEND, subtypes=subtypes, reason=reason)


SUM_OVERFLOW_WRAPS = overflow_gap(frozenset({"sum"}), "wraps an integer sum outside int64 or uint64 instead of raising")
SUM_OVERFLOW_UNBOUNDED = overflow_gap(
    frozenset({"sum"}), "returns the unbounded integer sum because rows carry no integer width instead of raising"
)


# ---------------------------------------------------------------------------
# Shared config key constants
# ---------------------------------------------------------------------------
# These are the keys used in Options to configure data operation feature groups.
# Core's DefaultOptionKeys defines standard keys like "order_by".
# Use DefaultOptionKeys directly for keys that exist in core.
# The constants below are data-operations-specific keys not in DefaultOptionKeys.

PARTITION_BY = "partition_by"
"""Config key for partitioning columns (list of column names).

Used by: window_aggregation, aggregation, rank, offset, frame_aggregate.
"""

WINDOW_AGGREGATION_TYPE = "window_aggregation_type"
"""Config key for the aggregation type of window_aggregation."""

FRAME_TYPE = "frame_type"
"""Config key for frame type in frame_aggregate operations.

Valid values: "rows", "time", "expanding", "cumulative".
"""

FRAME_SIZE = "frame_size"
"""Config key for frame size (positive integer).

Used by frame_aggregate with frame_type "rows" or "time".
"""

FRAME_UNIT = "frame_unit"
"""Config key for time unit in time-interval frames.

Used by frame_aggregate with frame_type "time".
Valid values: second, minute, hour, day, week, month, year.
"""


# ---------------------------------------------------------------------------
# Null handling policy constants
# ---------------------------------------------------------------------------
# These document the data operations null handling contract.
# Implementations must match these defaults. PyArrow behavior is the reference.


class NullPolicy(str, Enum):
    """Null handling behavior constants for data operations.

    Each value describes a null handling rule. Implementations must match
    PyArrow's behavior as the reference. Where a framework diverges from
    these defaults, add explicit convergence code (e.g. pandas groupby
    needs ``dropna=False``; SQLite rank needs an explicit null-last clause).

    These constants are documentation and configuration anchors, not
    runtime enforcement. Each package's ``calculate_feature`` is responsible
    for honoring the policy.
    """

    PROPAGATE = "propagate"
    """Element-wise operations return null for null input (null in, null out).

    Applies to: datetime, string, binning.
    """

    SKIP = "skip"
    """Aggregations skip null values (e.g. SUM ignores nulls).

    Applies to: window_aggregation, aggregation, frame_aggregate.
    """

    NULL_IS_GROUP = "null_is_group"
    """Null is a valid group key in partitioned operations.

    Applies to: window_aggregation, aggregation, rank, offset, frame_aggregate.
    Pandas divergence: pass ``dropna=False`` to ``groupby()``.
    """

    NULLS_LAST = "nulls_last"
    """Nulls rank last in ordered operations.

    Applies to: rank.
    SQLite divergence: add ``CASE WHEN col IS NULL THEN 1 ELSE 0 END`` to ORDER BY.
    """

    EDGE_NULL = "edge_null"
    """Out-of-range positions produce null (e.g. lag/lead at table edges).

    Applies to: offset.
    """


# ---------------------------------------------------------------------------
# Shared PROPERTY_MAPPING guards and their read-site unwrappers
# ---------------------------------------------------------------------------


def _unwrap_singleton(value: Any) -> Any:
    """The one element of a single-element container, or the value itself.

    The arity rule every scalar guard and unwrapper below shares, in one place. Core unwraps a
    singleton container when it reads a property value (``_unpack_property_value``,
    ``FeatureGroup.resolve_subtype``), so a one-element container is valid caller syntax for one
    value. A multi-element or empty container is returned unchanged, which fails every scalar
    guard's type check: strict membership checks the elements one by one and would otherwise
    wrongly match a composite value such as ``["sum", "max"]``.
    """
    if isinstance(value, (list, tuple, set, frozenset)) and len(value) == 1:
        (element,) = value
        return element
    return value


def option_value(options: Options, key: str, unwrap: Callable[[Any], T]) -> T | None:
    """The option under ``key`` unwrapped from its container; None when the option is absent.

    Absent stays None instead of being routed through an unwrapper (which would turn it into
    the string ``"None"``), so a missing option keeps its family's absent-value behavior.
    """
    value = options.get(key)
    return None if value is None else unwrap(value)


def is_op_token(value: object) -> bool:
    """True for exactly one operation token: a non-empty string, bare or in a single-element container.

    The guard is about arity, not Python syntax: ``("sum",)`` is one token, while ``["sum", "max"]``
    is a composite value that strict membership would otherwise wrongly match element by element.
    """
    token = _unwrap_singleton(value)
    return isinstance(token, str) and bool(token)


def op_token_value(value: object) -> str:
    """The single token of a value is_op_token accepts, unwrapped from its container."""
    return str(_unwrap_singleton(value))


OP_TOKEN_EXPECTED = "exactly one non-empty string"  # nosec B105


def is_column_ref(value: object) -> bool:
    """True for exactly one column name: a non-empty string, bare or in a single-element container.

    Same value space and arity rule as is_op_token, delegated rather than copied; the second name
    exists for the declaration sites, where a column reference reads nothing like an op token.
    """
    return is_op_token(value)


def column_ref_value(value: object) -> str:
    """The single column name of a value is_column_ref accepts, unwrapped from its container."""
    return op_token_value(value)


COLUMN_REF_EXPECTED = "exactly one column name (a non-empty string)"


def is_scalar_number(value: object) -> bool:
    """True for exactly one int or float, bare or in a single-element container (bool is not a number)."""
    number = _unwrap_singleton(value)
    return isinstance(number, (int, float)) and not isinstance(number, bool)


def is_number_element(value: object) -> bool:
    """Bare element predicate for element_validator slots: core has already unpacked, so no unwrapping (bool is not a number)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def scalar_number_value(value: object) -> int | float:
    """The single number of a value is_scalar_number accepts, unwrapped from its container."""
    number: int | float = _unwrap_singleton(value)
    return number


SCALAR_NUMBER_EXPECTED = "exactly one int or float"


def _is_feature_ref(value: object) -> bool:
    """One source-feature reference: a non-empty string, or a Feature (duck-typed as core's converter does)."""
    if isinstance(value, str):
        return bool(value)
    return hasattr(value, "options")


def is_in_features_value(value: object) -> bool:
    """True for source-feature references core can resolve: non-empty str or Feature, or a container of those."""
    if isinstance(value, (list, tuple, set, frozenset)):
        # An empty container passes: core's in-feature count check owns it as a plain non-match.
        return all(_is_feature_ref(item) for item in value)
    return _is_feature_ref(value)


IN_FEATURES_EXPECTED = "a source feature name or Feature, or a container of them"


def is_positive_int(value: object) -> bool:
    """True only for exactly one positive int, bare or in a single-element container (rejects bool, non-int, n < 1)."""
    n = _unwrap_singleton(value)
    return isinstance(n, int) and not isinstance(n, bool) and n >= 1


def positive_int_value(value: object) -> int:
    """The single int of a value is_positive_int accepts, unwrapped from its container."""
    n: int = _unwrap_singleton(value)
    return n


POSITIVE_INT_EXPECTED = "exactly one positive int"


def always_required(_options: Options) -> bool:
    """required_when predicate for a key required on every path: a PREFIX_PATTERN match otherwise skips the check."""
    return True


#: ASCII decimal >= 1. str.isdigit also accepts superscripts (int() raises) and non-ASCII digits.
_PARAMETRIC_SUFFIX_PATTERN = re.compile(r"[1-9][0-9]*")


def is_parametric_suffix(suffix: str) -> bool:
    """True for the ASCII positive-integer suffix of a parametric operation token (e.g. the 4 in ntile_4)."""
    return _PARAMETRIC_SUFFIX_PATTERN.fullmatch(suffix) is not None


# ---------------------------------------------------------------------------
# Shared source-column presence guard
# ---------------------------------------------------------------------------


def available_columns(data: Any) -> list[str]:
    """Column names of ``data``, dispatched by type across supported frameworks.

    Dispatch is on ``type(data)``, not the instance, since a pandas column named
    ``column_names`` or ``collect_schema`` would otherwise hijack instance attribute lookup;
    pyarrow uses ``column_names`` because its ``.columns`` holds arrays, not names.
    """
    if isinstance(data, dict):
        return list(data.keys())
    cls = type(data)
    if hasattr(cls, "collect_schema"):
        return list(data.collect_schema().names())
    if hasattr(cls, "column_names"):
        return list(data.column_names)
    return list(data.columns)


def assert_source_columns_present(data: Any, columns: Iterable[str], label: str = "Source column") -> None:
    """Raise ``ValueError`` naming the first of ``columns`` absent from ``data`` (exact match)."""
    names = available_columns(data)
    for col in columns:
        if col not in names:
            raise ValueError(f"{label} {col!r} is not present in the {type(data).__name__} input; available: {names}.")


def assert_key_columns_present(
    data: Any,
    partition_by: Iterable[str] | None = None,
    order_by: str | None = None,
    mask_spec: list[tuple[str, str, Any]] | None = None,
    order_label: str = "order_by",
) -> None:
    """Raise ``ValueError`` for the first partition_by, order_by or mask column absent from ``data``; None skips."""
    if partition_by:
        assert_source_columns_present(data, partition_by, label="partition_by")
    if order_by is not None:
        assert_source_columns_present(data, [order_by], label=order_label)
    if mask_spec:
        assert_source_columns_present(data, [spec[0] for spec in mask_spec], label="mask column")


def assert_single_grid(grids: dict[Any, list[str]], describe: Callable[[Any], str], operation: str) -> None:
    """Raise ``ValueError`` naming the features and grids when ``grids`` (key to feature names) has more than one."""
    if len(grids) <= 1:
        return
    lines = "; ".join(f"{names}: {describe(key)}" for key, names in grids.items())
    raise ValueError(
        f"Features in one FeatureSet must share one {operation}, but they differ: {lines}. "
        "Request them in separate mloda.run_all calls, "
        "or set the differing option via Options(group=...) so they compute separately."
    )


_ROW_REPLACING_GROUPS: list[Any] = []


class _Reducer(NamedTuple):
    """The row-replacing feature a source is, or is made from; ``group`` None: one below a level no group computes."""

    group: type[FeatureGroup] | None
    name: str
    options: Options
    feature: Feature | None  # None when only a level's name spells it.
    direct: bool


def _operation_groups(cls: type[Any]) -> Iterable[type[Any]]:
    """All subclasses of ``cls``, walked at call time so that no local class is kept alive."""
    for subclass in cls.__subclasses__():
        yield subclass
        yield from _operation_groups(subclass)


def _forwarded(feature: Feature, consumer: Options, consumer_group: type[FeatureGroup]) -> Options:
    try:
        return feature.options_forwarded_from(consumer, consumer_group)
    except ValueError:
        # Core raises this forwarding conflict itself when it merges the options, so this check must not raise first.
        return feature.options


def _name_sources(name: str, options: Options) -> tuple[type[FeatureGroup], list[str]] | None:
    """The operation group that computes ``name`` and the sources the name spells, None if no group does."""
    matching: list[Any] = [
        group
        for group in _operation_groups(OperationFeatureGroup)
        if issubclass(group, FeatureChainParserMixin) and name_matches_prefix(group, name)
    ]
    # Several patterns can match one name (window and time frame), so the full criteria decide first.
    matching.sort(key=lambda group: not group.match_feature_group_criteria(name, options))
    for group in matching:
        resolution = group.resolve_feature_name(name)
        if resolution.owned and resolution.sources:
            return group, list(resolution.sources)
    return None


def _find_reducer(
    source: Feature,
    consumer: Options,
    consumer_group: type[FeatureGroup],
    *,
    named: bool = False,
    direct: bool = True,
) -> _Reducer | None:
    """The closest reducer of ``source`` (itself or below), options forwarded level by level."""
    options = _forwarded(source, consumer, consumer_group)
    name = str(source.name)
    for group in _ROW_REPLACING_GROUPS:
        # Options alone never make a reducer of a source that is only a part of a name.
        if name_matches_prefix(group, name) or (not named and group.match_feature_group_criteria(source.name, options)):
            return _Reducer(group, name, options, None if named else source, direct)

    if (spelled := _name_sources(name, options)) is not None:
        level_group, names = spelled
        return _first_reducer([Feature(n) for n in names], options, level_group, named=True)
    if not named and DefaultOptionKeys.in_features in options:
        features = sorted(options.get_in_features(), key=lambda feature: str(feature.name))
        return _first_reducer(features, options, FeatureGroup, named=False)
    # An unknown level over a reducer: what its frame holds is unknown.
    return _Reducer(None, name, options, None, direct) if _spells_reducer(name) else None


def _first_reducer(
    sources: list[Feature], options: Options, level_group: type[FeatureGroup], *, named: bool
) -> _Reducer | None:
    """The reducer of the first of a level's ``sources`` that has one."""
    found = (_find_reducer(source, options, level_group, named=named, direct=False) for source in sources)
    return next((reducer for reducer in found if reducer is not None), None)


def _spells_reducer(name: str) -> bool:
    """True if a prefix of ``name`` matches a row-replacing group's pattern."""
    segments = name.split("__")
    prefixes = ("__".join(segments[:end]) for end in range(1, len(segments) + 1))
    return any(name_matches_prefix(group, prefix) for prefix in prefixes for group in _ROW_REPLACING_GROUPS)


def _in_scope(group: type[FeatureGroup], scope: str | type[FeatureGroup]) -> bool:
    if isinstance(scope, type):
        return issubclass(group, scope)
    return any(ancestor.__name__ == scope for ancestor in group.__mro__)


def _feature_beside(reducer: _Reducer, name: str) -> Feature:
    """``name`` requested so that it resolves to the same step as the reducer."""
    source = Feature(name) if reducer.feature is None else reducer.feature
    # Below the direct source the options are already forwarded, so nothing more is inherited.
    feature = Feature(
        name,
        options=(source.options if reducer.direct else reducer.options)._fork(),
        feature_group=source.feature_group_scope,
        forward_group=source.forward_group if reducer.direct else False,
        forward_group_exclude=source.forward_group_exclude if reducer.direct else None,
        inherit_context_keys=source.inherit_context_keys,
        connection=source.connection,
    )
    feature.domain = source.domain
    feature.compute_frameworks = source.compute_frameworks
    feature.framework_pinned = source.framework_pinned
    feature.implementation_pin = source.implementation_pin
    return feature


def _key_part(column: str) -> str | None:
    """The output part of a key column (``__`` becomes ``_~_``), None if a part cannot spell it."""
    part = re.sub(r"_(?=_)", "_~", column)
    if "_~" in column or FeatureGroup.split_output_part(f"x~{part}") != ("x", part):
        return None
    return part


def _key_column_names(options: Options, keys: Iterable[str]) -> list[str]:
    """The columns named by the ``keys`` in ``options`` (single column refs), without duplicates."""
    keys = tuple(keys)
    names: list[str] = []
    partition_by = options.get(PARTITION_BY) if PARTITION_BY in keys else None
    if partition_by:
        names.extend([partition_by] if isinstance(partition_by, str) else partition_by)
    for key in ("order_by", "time_column"):
        value = options.get(key) if key in keys else None
        if value is not None and is_column_ref(value):
            names.append(column_ref_value(value))
    if MASK_KEY in keys:
        mask_spec = parse_mask_spec(options.get(MASK_KEY))
        names.extend(spec[0] for spec in mask_spec or [])
    return list(dict.fromkeys(names))


def _part_columns(options: Options, keys: Iterable[str]) -> dict[str, str]:
    """Output part -> key column, for the key columns a part can spell."""
    columns = _key_column_names(options, keys)
    return {part: column for column in columns if (part := _key_part(column)) is not None}


def key_column_features(
    options: Options,
    sources: Iterable[Feature],
    keys: Iterable[str] = (PARTITION_BY, "order_by", "time_column", MASK_KEY),
    *,
    consumer_group: type[FeatureGroup],
) -> set[Feature]:
    """Features for the ``keys`` columns in ``options``; over a row-replacing source, that source's output parts."""
    names = _key_column_names(options, keys)
    sources = list(sources)
    taken = {str(source.name) for source in sources}
    for source in sources:
        reducer = _find_reducer(source, options, consumer_group)
        if reducer is None:
            continue
        scope = None if reducer.feature is None else reducer.feature.feature_group_scope
        if reducer.group is None or (scope is not None and not any(_in_scope(g, scope) for g in _ROW_REPLACING_GROUPS)):
            return set()
        # The reducer's frame holds only its keys and aggregates, so nothing else is declared over it.
        parts = reducer.group.output_parts(reducer.name, reducer.options) or ()
        declared: set[Feature] = set()
        for column in names:
            if column in taken:
                continue
            part = _key_part(column)
            if part in parts:
                declared.add(_feature_beside(reducer, f"{reducer.name}~{part}"))
            elif column == reducer.name:
                declared.add(_feature_beside(reducer, column))
        return declared
    return {Feature(name) for name in names if name not in taken}


class KeyColumnInputsMixin:
    """Declares the key columns named in the options as inputs; a row-replacing group returns them as output parts."""

    KEY_COLUMN_OPTIONS: tuple[str, ...] = ()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        replaces_rows = getattr(cls, "replaces_rows", None)
        if replaces_rows is not None and replaces_rows():
            _ROW_REPLACING_GROUPS.append(cls)

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        sources = super().input_features(options, feature_name) or set()  # type: ignore[misc]
        consumer_group = cast(type[FeatureGroup], type(self))
        return sources | key_column_features(options, sources, self.KEY_COLUMN_OPTIONS, consumer_group=consumer_group)

    @classmethod
    def output_parts(cls, feature_name: str, options: Options) -> tuple[str, ...] | None:
        """A row-replacing group's partition_by and time_column columns, escaped."""
        if not cast(type[FeatureGroup], cls).replaces_rows():
            return super().output_parts(feature_name, options)  # type: ignore[misc, no-any-return]
        return tuple(_part_columns(options, (key for key in cls.KEY_COLUMN_OPTIONS if key != MASK_KEY))) or None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        """Read a hidden key column from its declared part, and return the requested key parts."""
        data, copied = cls._copy_declared_keys(data, features)
        result = super().calculate_feature(data, features)  # type: ignore[misc]
        if not cast(type[FeatureGroup], cls).replaces_rows():
            return drop_columns(result, copied) if copied else result
        requested: dict[str, str] = {}
        for feature in features.features:
            by_part = _part_columns(feature.options, cls.KEY_COLUMN_OPTIONS)
            requested.update({f"{feature.name}~{part}": by_part[part] for part in feature.requested_parts})
        return copy_columns(result, requested) if requested else result

    @classmethod
    def _copy_declared_keys(cls, data: Any, features: FeatureSet) -> tuple[Any, list[str]]:
        """``data`` with each missing key column copied from the part this step declared, and the copied names."""
        declared = features.declared_input_columns or {}
        copies: dict[str, str] = {}
        for feature in features.features:
            parts = {
                split[1]: name
                for name in declared.get(str(feature.name), ())
                if (split := FeatureGroup.split_output_part(name)) is not None
            }
            if not parts:
                continue
            for part, column in _part_columns(feature.options, cls.KEY_COLUMN_OPTIONS).items():
                if part in parts:
                    copies[column] = parts[part]
        if copies:
            available = available_columns(data)
            copies = {column: name for column, name in copies.items() if column not in available and name in available}
        return (copy_columns(data, copies) if copies else data), list(copies)


def name_matches_prefix(cls: Any, feature_name: Any) -> bool:
    """True if the feature name matches one of the class's prefix patterns."""
    return any(re.match(pattern, str(feature_name)) for pattern in cls._get_prefix_patterns())


def is_own_option(options: Any, key: str) -> bool:
    """True if the option is set and is the feature's own, not purely forwarded."""
    return options.get(key) is not None and bool(options.is_own(key))
