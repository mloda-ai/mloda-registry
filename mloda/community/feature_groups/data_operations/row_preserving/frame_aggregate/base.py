"""Base class for frame aggregate feature groups."""

from __future__ import annotations

import functools
import re
from collections.abc import Callable
from datetime import timedelta, timezone, tzinfo
from typing import Any
from zoneinfo import ZoneInfo

from mloda.provider import (
    DEFAULT_TIME_RULE,
    ColumnKind,
    ColumnSemantics,
    DefaultOptionKeys,
    FeatureChainParserMixin,
    FeatureSet,
    OperationFeatureGroup,
    SubtypeDeclaration,
    TimeRule,
    TimeUnit,
    TimeValueError,
    escalate_match_abort,
    property_spec,
    record_match_rejection,
)
from mloda.user import DataType, Feature, Options

from mloda.community.feature_groups.data_operations.base import (
    COLUMN_REF_EXPECTED,
    IN_FEATURES_EXPECTED,
    OP_TOKEN_EXPECTED,
    POSITIVE_INT_EXPECTED,
    KeyColumnInputsMixin,
    always_required,
    assert_key_columns_present,
    assert_source_columns_present,
    column_ref_value,
    is_column_ref,
    is_in_features_value,
    is_op_token,
    is_own_option,
    is_positive_int,
    op_token_value,
    option_value,
    positive_int_value,
)
from mloda.community.feature_groups.data_operations.base import (
    FRAME_SIZE as _FRAME_SIZE_KEY,
)
from mloda.community.feature_groups.data_operations.base import (
    FRAME_TYPE as _FRAME_TYPE_KEY,
)
from mloda.community.feature_groups.data_operations.base import (
    FRAME_UNIT as _FRAME_UNIT_KEY,
)
from mloda.community.feature_groups.data_operations.mask_utils import MASK_KEY, parse_mask_spec

_AGGREGATION_TYPE_KEY = "aggregation_type"

# Patterns for string-based feature names; the groups are named after their PROPERTY_MAPPING keys,
# so core binds them and compute time reads the values from resolve_feature_name(...).bindings:
#   {col}__sum_rolling_3         -> rolling N rows
#   {col}__avg_5_day_window      -> time-interval window
#   {col}__cumsum                -> cumulative sum
#   {col}__expanding_avg         -> expanding window
# The size group is [1-9]\d*, not \d+: a zero-sized or zero-padded frame is not a window, and the
# string path must reject it in the pattern itself, exactly as the config path rejects frame_size=0.
_ROLLING_PATTERN = re.compile(rf"^.+__(?P<{_AGGREGATION_TYPE_KEY}>\w+)_rolling_(?P<{_FRAME_SIZE_KEY}>[1-9]\d*)$")
_TIME_WINDOW_PATTERN = re.compile(
    rf"^.+__(?P<{_AGGREGATION_TYPE_KEY}>\w+)_(?P<{_FRAME_SIZE_KEY}>[1-9]\d*)_(?P<{_FRAME_UNIT_KEY}>\w+)_window$"
)
_CUMULATIVE_PATTERN = re.compile(rf"^.+__cum(?P<{_AGGREGATION_TYPE_KEY}>\w+)$")
_EXPANDING_PATTERN = re.compile(rf"^.+__expanding_(?P<{_AGGREGATION_TYPE_KEY}>\w+)$")
# (frame_type, pattern) in core's first-match order over FRAME_PATTERNS.
_FRAME_SHAPES = (
    ("rolling", _ROLLING_PATTERN),
    ("time", _TIME_WINDOW_PATTERN),
    ("cumulative", _CUMULATIVE_PATTERN),
    ("expanding", _EXPANDING_PATTERN),
)

# Frame aggregation supports the order-independent subset of the canonical
# aggregation-type table (no mode/nunique/first/last, no ddof-variant spellings).
# Frame never uses the canonical descriptions, so this is an explicit set rather
# than a derivation from the shared table. Cumulative and expanding accept this
# full set, so they need no narrower table of their own.
_AGGREGATION_TYPES = frozenset({"sum", "avg", "count", "min", "max", "std", "var", "median"})
# Options each frame type uses; any other own frame_size/frame_unit is rejected.
_FRAME_OPTIONS_USED: dict[str, frozenset[str]] = {
    "rolling": frozenset({_FRAME_SIZE_KEY}),
    "time": frozenset({_FRAME_SIZE_KEY, _FRAME_UNIT_KEY, TimeRule.OPTION_KEY}),
    "cumulative": frozenset(),
    "expanding": frozenset(),
}
_TIME_UNITS = set(TimeRule.UNITS)


def _elapsed_days(unit: str) -> int:
    seconds = TimeRule(calendar_units="fixed_length").fixed_count(1, unit, None, TimeUnit.SECOND)
    assert seconds is not None  # a fixed_length rule always gives a count, never None
    return seconds // 86_400


# Days in an elapsed (calendar_units="fixed_length") month and year, from core's rule.
ELAPSED_DAYS = {unit: _elapsed_days(unit) for unit in ("month", "year")}


def time_rule_zone(zone: str | tzinfo | None) -> tzinfo | None:
    """A zone name or tzinfo as a tzinfo (``+hh:mm`` becomes a fixed offset); None stays None."""
    if zone is None or isinstance(zone, tzinfo):
        return zone
    if zone[0] in "+-":
        hours, minutes = zone[1:].split(":")
        offset = timedelta(hours=int(hours), minutes=int(minutes))
        return timezone(-offset if zone[0] == "-" else offset)
    return ZoneInfo(zone)


def unfixed_window_error(framework: str, order_by: str, zone: str | tzinfo, unit: str) -> ValueError:
    """The ValueError for a ``unit`` window that has no fixed length on the order column's zone."""
    return ValueError(
        f"{framework} frame aggregate (time frame): a {unit} window on order_by column {order_by!r} with time zone "
        f"{str(zone)!r} follows the zone's wall clock, which {framework} cannot compute here. "
        "Use an hour window, convert the column to UTC, or use another backend."
    )


def assert_zone_range(
    framework: str, order_by: str, zone: tzinfo, first_us: int, last_us: int, size: int, unit: str
) -> None:
    """Refuse a calendar window on a named zone whose rows or window starts leave core's supported range."""
    try:
        for count in (first_us, last_us):
            DEFAULT_TIME_RULE.shift_count(count, -size, unit, zone, TimeUnit.MICROSECOND)
    except TimeValueError as exc:
        raise ValueError(
            f"{framework} frame aggregate (time frame): order_by column {order_by!r} with time zone {str(zone)!r}: "
            f"{exc} Use an hour window or convert the column to UTC."
        ) from exc


def time_rule_knob_in_effect(rule: TimeRule, unit: str, zone: tzinfo | None) -> str | None:
    """The first non-default knob of ``rule`` that can move a ``unit`` window bound on ``zone``, else None."""
    if rule.clock(unit) != "calendar":
        return None
    named_zone = zone is not None and zone.utcoffset(None) is None
    in_effect = {"gap": named_zone, "repeated": named_zone, "month_end": unit in ("month", "year")}
    for knob, effective in in_effect.items():
        if effective and getattr(rule, knob) != TimeRule.KNOBS[knob][0]:
            return knob
    return None


def unsupported_time_rule_error(
    framework: str, order_by: str, zone: tzinfo | None, unit: str, knob: str, value: str
) -> ValueError:
    """The ValueError for a time_rule knob that moves the ``unit`` window bound and the backend cannot follow."""
    zone_text = "" if zone is None else f" with time zone {str(zone)!r}"
    return ValueError(
        f"{framework} frame aggregate (time frame): time_rule {knob}={value!r} changes a {unit} window on order_by "
        f"column {order_by!r}{zone_text}, which {framework} cannot follow. "
        f"Use the default {knob}, or the DuckDB or PythonDict backend."
    )


def raised_time_rule_error(
    framework: str, order_by: str, zone: tzinfo | None, unit: str, knob: str, value: str
) -> ValueError:
    """The ValueError for a raise knob that fires on the data (a bound in a gap, ambiguous, or a missing day)."""
    zone_text = "" if zone is None else f" with time zone {str(zone)!r}"
    what = {
        "gap": "a window bound falls in a daylight-saving gap",
        "repeated": "a window bound falls in a repeated hour",
        "month_end": "a window bound lands on a day missing from the earlier month",
    }[knob]
    return ValueError(
        f"{framework} frame aggregate (time frame): time_rule {knob}={value!r} raises because {what} in a {unit} "
        f"window on order_by column {order_by!r}{zone_text}."
    )


def _option_token(options: Options, key: str) -> str | None:
    """An option as a bare token, unwrapped from its container; None when the option is absent."""
    return option_value(options, key, op_token_value)


def _needs_frame_size(options: Options) -> bool:
    """Rolling and time frames are sized; cumulative and expanding are not."""
    return _option_token(options, _FRAME_TYPE_KEY) in ("rolling", "time")


def _needs_frame_unit(options: Options) -> bool:
    """Only a time-interval frame carries a unit."""
    return _option_token(options, _FRAME_TYPE_KEY) == "time"


@functools.lru_cache(maxsize=1024)
def _parse_frame_feature_cached(feature_name: str) -> dict[str, Any] | None:
    """Parse a frame feature name; cached on the name since the patterns are module constants."""
    # Same split core uses, so the parsed source column cannot drift from the routed one.
    source_col = feature_name.rsplit("__", 1)[0]
    if not source_col:
        return None

    # frame_type is deferred_binding, so the matched shape supplies it; the values come from the bindings.
    frame_type = next((ft for ft, pattern in _FRAME_SHAPES if pattern.fullmatch(feature_name)), None)
    if frame_type is None:
        return None

    bindings = FrameAggregateFeatureGroup.resolve_feature_name(feature_name).bindings
    agg_type = bindings.get(_AGGREGATION_TYPE_KEY)
    frame_size = bindings.get(_FRAME_SIZE_KEY)
    frame_unit = bindings.get(_FRAME_UNIT_KEY)
    # A key the matched shape captures but the bindings lack was rejected (e.g. int digit limit).
    if agg_type is None:
        return None
    if frame_type in ("rolling", "time") and frame_size is None:
        return None
    if frame_type == "time" and frame_unit is None:
        return None
    return {
        "source_col": source_col,
        "agg_type": agg_type,
        "frame_type": frame_type,
        "frame_size": frame_size if frame_type in ("rolling", "time") else None,
        "frame_unit": frame_unit if frame_type == "time" else None,
    }


def _resolve_frame_agg_type(feature_name: str, options: Options) -> str | None:
    """The aggregation type from any of the four name shapes, else the ``aggregation_type`` option."""
    parsed = _parse_frame_feature_cached(feature_name)
    if parsed is not None:
        return str(parsed["agg_type"])
    agg_type = options.get(_AGGREGATION_TYPE_KEY)
    return None if agg_type is None else op_token_value(agg_type)


class FrameAggregateFeatureGroup(KeyColumnInputsMixin, FeatureChainParserMixin, OperationFeatureGroup):
    """Base class for frame aggregate operations that preserve row count.

    Frame aggregation computes an aggregate over a sliding or expanding window
    within partitioned, ordered groups. The output always has the same number
    of rows as the input.

    ## Supported Frame Types

    - ``rolling``: Fixed-size row-count window (last N rows).
    - ``time``: Time-interval window (last N days/hours/etc.).
    - ``cumulative``: Running aggregate from the first row to the current row.
    - ``expanding``: Same as cumulative (alias for clarity).

    Each Implementation narrows frame types, time units and aggregations through ``accepts`` (see ``frame_accepts``).

    ## Supported Aggregation Types

    - ``sum``, ``avg``, ``count``, ``min``, ``max``
    - ``std``, ``var``, ``median`` (not all frameworks support all)

    ## Feature Creation Methods

    ### 1. String-Based Creation

    Features follow one of four naming patterns:

    - Rolling: ``{col}__{agg}_rolling_{N}`` (e.g. ``sales__sum_rolling_3``)
    - Time window: ``{col}__{agg}_{size}_{unit}_window`` (e.g. ``sales__avg_7_day_window``)
    - Cumulative: ``{col}__cum{agg}`` (e.g. ``sales__cumsum``)
    - Expanding: ``{col}__expanding_{agg}`` (e.g. ``sales__expanding_avg``)

    All require ``partition_by`` and ``order_by`` in Options context.

    ### 2. Configuration-Based Creation

    Uses Options with proper context parameter separation::

        feature = Feature(
            name="my_result",
            options=Options(
                context={
                    "aggregation_type": "sum",
                    "frame_type": "rolling",
                    "frame_size": 3,
                    "in_features": "sales",
                    "partition_by": ["region"],
                    "order_by": "timestamp",
                }
            ),
        )

    A time window is left-open: row t aggregates rows with ``t - span < ts <= t``. The ``time_rule`` group
    option (a mapping of ``TimeRule`` knobs) sets how the span is shifted; a backend that cannot follow a knob
    that moves the bound rejects it.

    ## Parameter Classification

    ### Context Parameters
    - ``aggregation_type``: The aggregation function to apply
    - ``frame_type``: One of rolling, time, cumulative, expanding
    - ``frame_size``: Window size (rows for rolling, integer for time)
    - ``frame_unit``: Time unit (day, hour, etc.) for time windows
    - ``in_features``: The source feature to aggregate
    - ``partition_by``: List of columns to partition by
    - ``order_by``: Column to order by (required for all frame types)
    """

    CONTRACT_VERSION = 2
    VARIANTS = frozenset({"nan_as_null"})

    SUBTYPES = SubtypeDeclaration(universe=_AGGREGATION_TYPES, resolver=_resolve_frame_agg_type)

    KEY_COLUMN_OPTIONS = ("partition_by", "order_by", "mask")

    # PREFIX_PATTERN is the rolling member; FRAME_PATTERNS is the full matching set the mixin uses.
    FRAME_PATTERNS: tuple[str, ...] = tuple(pattern.pattern for _, pattern in _FRAME_SHAPES)
    PREFIX_PATTERN = _ROLLING_PATTERN.pattern

    SUPPORTED_FRAME_TYPES: set[str] = {"rolling", "time", "cumulative", "expanding"}
    SUPPORTED_TIME_UNITS: set[str] = _TIME_UNITS

    MIN_IN_FEATURES = 1
    MAX_IN_FEATURES = 1

    # Aliases: the aggregation key is defined above in this file, the frame keys in data_operations/base.py.
    AGGREGATION_TYPE = _AGGREGATION_TYPE_KEY
    FRAME_TYPE = _FRAME_TYPE_KEY
    FRAME_SIZE = _FRAME_SIZE_KEY
    FRAME_UNIT = _FRAME_UNIT_KEY
    PARTITION_BY = "partition_by"
    ORDER_BY = "order_by"

    PROPERTY_MAPPING = {
        AGGREGATION_TYPE: property_spec(
            "Aggregation applied over the frame",
            strict=True,
            allowed_values={k: k for k in _AGGREGATION_TYPES},
            match_guard=is_op_token,
            expected=OP_TOKEN_EXPECTED,
        ),
        FRAME_TYPE: property_spec(
            "Frame semantics of the window",
            strict=True,
            allowed_values={
                "rolling": "Fixed-size row-count window",
                "time": "Time-interval window",
                "cumulative": "Running aggregate from start",
                "expanding": "Alias of cumulative",
            },
            match_guard=is_op_token,
            expected=OP_TOKEN_EXPECTED,
            # frame_type is inferred from which pattern shape matched, not captured text, so the binding is built by hand.
            deferred_binding=True,
        ),
        FRAME_SIZE: property_spec(
            "Window size (rows for rolling, integer for time)",
            match_guard=is_positive_int,
            expected=POSITIVE_INT_EXPECTED,
            name_converter=int,
            # Optional by declaration: conditional requiredness (rolling/time only) is hand-enforced
            # in match_feature_group_criteria's config-path branch, not via required_when. A
            # required_when predicate here would also fire on the name path through core's
            # class-definition-time required_when guard, which evaluates it against Options alone
            # (with no notion of "this feature name already supplies the value"), rejecting a
            # name-parsed feature that merely carries a stray/matching frame_type option.
            default=None,
        ),
        FRAME_UNIT: property_spec(
            "Time unit for time windows",
            strict=True,
            allowed_values={unit: f"{unit} interval" for unit in sorted(_TIME_UNITS)},
            match_guard=is_op_token,
            expected=OP_TOKEN_EXPECTED,
            # Same rationale as FRAME_SIZE above: conditional requiredness is hand-enforced below.
            default=None,
        ),
        DefaultOptionKeys.in_features: property_spec(
            "Source feature for frame aggregation",
            match_guard=is_in_features_value,
            expected=IN_FEATURES_EXPECTED,
        ),
        PARTITION_BY: property_spec(
            "List of columns to partition by",
        ),
        ORDER_BY: property_spec(
            "Column to order by within each partition",
            match_guard=is_column_ref,
            expected=COLUMN_REF_EXPECTED,
            required_when=always_required,
        ),
        TimeRule.OPTION_KEY: property_spec(
            "Time zone computation rule knobs as a mapping; applies to time frames only",
            default=None,
            context=False,
            group_only=True,
            forward_to_inputs=False,
            match_guard=TimeRule.from_option,
            expected=f"a mapping of the knobs {', '.join(TimeRule.KNOBS)} to allowed values",
        ),
        MASK_KEY: property_spec(
            "Conditional mask: (column, operator, value) tuple or list of tuples",
            default=None,
        ),
    }

    @classmethod
    def _parse_frame_feature(cls, feature_name: str) -> dict[str, Any] | None:
        """Parse a frame aggregate feature name into its components.

        Returns a dict with keys: source_col, agg_type, frame_type, frame_size, frame_unit.
        Returns None if the name doesn't match any pattern.
        """
        # Copy: the cache shares one dict across callers, so mutations must not leak.
        cached = _parse_frame_feature_cached(feature_name)
        return None if cached is None else dict(cached)

    @classmethod
    def _get_prefix_patterns(cls) -> list[str]:
        """All four name shapes, so the mixin routes every frame pattern, not only rolling."""
        return list(cls.FRAME_PATTERNS)

    @classmethod
    def _validate_string_match(cls, feature_name: str, operation_config: str, source_feature: str) -> bool:
        """Name path: the parsed agg type, frame type and time unit must all be supported here."""
        parsed = cls._parse_frame_feature(str(feature_name))
        if parsed is None:
            return False
        if parsed["agg_type"] not in _AGGREGATION_TYPES:
            return False
        if parsed["frame_type"] not in cls.SUPPORTED_FRAME_TYPES:
            return False
        if parsed["frame_type"] == "time" and parsed["frame_unit"] not in cls.SUPPORTED_TIME_UNITS:
            return False
        return True

    @classmethod
    def match_feature_group_criteria(
        cls,
        feature_name: Any,
        options: Any,
        _data_access_collection: Any = None,
    ) -> bool:
        """Extend the declaration-driven mixin match with frame and shape checks.

        PROPERTY_MAPPING owns the value spaces; order_by is declared always-required, frame_size and
        frame_unit stay config-path only (the name supplies them), and partition_by presence is hand-enforced below.
        """
        if not super().match_feature_group_criteria(feature_name, options, _data_access_collection):
            return False

        parsed = cls._parse_frame_feature(str(feature_name))
        if parsed is not None:
            cls._validate_frame_name_agreement(feature_name, options, parsed)

        # Config path only.
        # frame_size/frame_unit requiredness is hand-enforced here (not via PROPERTY_MAPPING
        # required_when) so it can never mis-fire on the name path; see the PROPERTY_MAPPING comment.
        if parsed is None:
            frame_type = _option_token(options, cls.FRAME_TYPE)
            if frame_type not in cls.SUPPORTED_FRAME_TYPES:
                return False
            if not is_own_option(options, cls.FRAME_TYPE):
                record_match_rejection(
                    cls.get_class_name(),
                    f"option '{cls.FRAME_TYPE}' is inherited, not set on the feature; "
                    "set it on the feature to use frame aggregation",
                )
                return False
            cls._reject_unused_frame_options(feature_name, options, str(frame_type))
            if _needs_frame_size(options) and options.get(cls.FRAME_SIZE) is None:
                record_match_rejection(
                    cls.get_class_name(),
                    f"required option '{cls.FRAME_SIZE}' is absent for frame_type '{frame_type}'",
                )
                return False
            if _needs_frame_unit(options) and options.get(cls.FRAME_UNIT) is None:
                record_match_rejection(
                    cls.get_class_name(),
                    f"required option '{cls.FRAME_UNIT}' is absent for frame_type '{frame_type}'",
                )
                return False
            if frame_type == "time" and _option_token(options, cls.FRAME_UNIT) not in cls.SUPPORTED_TIME_UNITS:
                return False

        partition_by = options.get(cls.PARTITION_BY)
        if not isinstance(partition_by, (list, tuple)):
            return False
        if not all(isinstance(item, str) for item in partition_by):
            return False

        return True

    @classmethod
    def _reject_unused_frame_options(cls, feature_name: Any, options: Any, frame_type: str) -> None:
        """Raise on an own frame_size/frame_unit the frame type does not use."""
        used = _FRAME_OPTIONS_USED.get(frame_type)
        if used is None:
            return
        for key in (cls.FRAME_SIZE, cls.FRAME_UNIT, TimeRule.OPTION_KEY):
            if key not in used and is_own_option(options, key):
                msg = f"Feature '{feature_name}': option '{key}' is not used by a '{frame_type}' frame; remove the option."
                # Marked: user misconfiguration; the option would be silently ignored otherwise.
                raise escalate_match_abort(ValueError(msg))

    @classmethod
    def _validate_frame_name_agreement(cls, feature_name: Any, options: Any, parsed: dict[str, Any]) -> None:
        """Reject an own or forwarded frame_type that contradicts the name (the named captures cover the rest)."""
        bindings = {cls.FRAME_TYPE: str(parsed["frame_type"])}
        name_type = parsed["frame_type"]
        if name_type in ("cumulative", "expanding"):
            declared = _option_token(options, cls.FRAME_TYPE)
            # Aliases: either agrees with either name.
            if declared in ("cumulative", "expanding"):
                bindings[cls.FRAME_TYPE] = declared
        cls.validate_hand_parsed_bindings(feature_name, bindings, options)
        cls._reject_unused_frame_options(feature_name, options, str(name_type))

    @staticmethod
    def _is_elapsed(options: Options, unit: str) -> bool:
        """True when the options carry a valid time_rule that puts ``unit`` on the elapsed clock."""
        try:
            return TimeRule.from_option(options.get(TimeRule.OPTION_KEY)).clock(unit) == "elapsed"
        except ValueError:
            return False

    @classmethod
    def frame_accepts(
        cls,
        feature_name: str,
        options: Options,
        *,
        time_units: set[str] | frozenset[str] = frozenset(_TIME_UNITS),
        agg_types_by_frame: dict[str, frozenset[str]] | None = None,
    ) -> bool:
        """For Implementations' ``accepts``: reject a time unit outside ``time_units`` (a month or year the rule
        makes elapsed is accepted when ``day`` is allowed; the caller must compute it as 30 or 365 days) and an aggregation outside ``agg_types_by_frame[frame_type]``;
        anything unresolved stays True."""
        parsed = cls._parse_frame_feature(feature_name)
        if parsed is not None:
            frame_type, frame_unit, agg_type = parsed["frame_type"], parsed["frame_unit"], parsed["agg_type"]
        else:
            raw_type = options.get(cls.FRAME_TYPE)
            frame_type = None if raw_type is None else op_token_value(raw_type)
            frame_unit = _option_token(options, cls.FRAME_UNIT)
            agg_type = _resolve_frame_agg_type(feature_name, options)
        if frame_type == "time" and frame_unit is not None and frame_unit not in time_units:
            if not (frame_unit in ("month", "year") and "day" in time_units and cls._is_elapsed(options, frame_unit)):
                return False
        if agg_types_by_frame is not None and frame_type in agg_types_by_frame and agg_type is not None:
            return bool(agg_type in agg_types_by_frame[frame_type])
        return True

    @classmethod
    def _extract_params(cls, feature: Feature) -> dict[str, Any]:
        """Extract all frame aggregate parameters from a feature."""
        feature_name = feature.name
        parsed = cls._parse_frame_feature(feature_name)

        # Compute-time backstop for direct calls; match time enforces presence declaratively.
        order_by = option_value(feature.options, cls.ORDER_BY, column_ref_value)
        if order_by is None:
            raise ValueError("frame_aggregate requires an 'order_by' column in Options context.")

        time_rule = TimeRule.from_option(feature.options.get(TimeRule.OPTION_KEY))

        if parsed is not None:
            return {
                "source_col": parsed["source_col"],
                "agg_type": parsed["agg_type"],
                "frame_type": parsed["frame_type"],
                "frame_size": parsed["frame_size"],
                "frame_unit": parsed["frame_unit"],
                "partition_by": feature.options.get(cls.PARTITION_BY),
                "order_by": order_by,
                "time_rule": time_rule,
            }

        return {
            "source_col": cls._extract_single_source_feature(feature),
            "agg_type": op_token_value(feature.options.get(cls.AGGREGATION_TYPE)),
            "frame_type": op_token_value(feature.options.get(cls.FRAME_TYPE)),
            "frame_size": option_value(feature.options, cls.FRAME_SIZE, positive_int_value),
            "frame_unit": _option_token(feature.options, cls.FRAME_UNIT),
            "partition_by": feature.options.get(cls.PARTITION_BY),
            "order_by": order_by,
            "time_rule": time_rule,
        }

    @classmethod
    def return_data_type_rule(cls, feature: Feature) -> DataType | None:
        """Declare INT64 for count (a counting op); other aggregates stay open."""
        agg_type = cls._extract_params(feature)["agg_type"]
        if agg_type == "count":
            return DataType.INT64
        return None

    @classmethod
    def _assert_point_in_time(cls, order_by: str, semantics: ColumnSemantics | None) -> None:
        """Refuse a known ``order_by`` type that is no point in time; unknown semantics pass."""
        if semantics is None or semantics.is_point_in_time:
            return
        hint = " Cast epoch numbers to a timestamp first." if semantics.kind is ColumnKind.NUMBER else ""
        raise TimeValueError(
            f"Frame aggregate (time frame): order_by column {order_by!r} must be a timestamp or a date; "
            f"got {semantics.kind.value}.{hint}"
        )

    @classmethod
    def aggregate(
        cls,
        data: Any,
        features: FeatureSet,
        *,
        compute_frame: Callable[..., Any],
        column_semantics: Callable[[Any, str], ColumnSemantics | None],
    ) -> Any:
        """Shared loop: extract params from each feature, delegate to ``compute_frame``.

        Raises:
            TimeValueError: if a time frame's ``order_by`` is known not to be a timestamp or a date.
        """
        table = data

        for feature in features.features:
            feature_name = feature.name
            params = cls._extract_params(feature)
            assert_source_columns_present(data, [params["source_col"]])

            mask_spec = parse_mask_spec(feature.options.get(MASK_KEY))
            assert_key_columns_present(data, params["partition_by"], params["order_by"], mask_spec)
            if params["frame_type"] == "time":
                cls._assert_point_in_time(params["order_by"], column_semantics(data, params["order_by"]))

            table = compute_frame(
                table,
                feature_name,
                params["source_col"],
                params["partition_by"],
                params["order_by"],
                params["agg_type"],
                params["frame_type"],
                params.get("frame_size"),
                params.get("frame_unit"),
                mask_spec,
                time_rule=params["time_rule"],
            )

        return table
