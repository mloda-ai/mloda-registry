"""Base class for offset feature groups."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from mloda.provider import (
    DefaultOptionKeys,
    FeatureChainParser,
    FeatureChainParserMixin,
    FeatureSet,
    OperationFeatureGroup,
    SubtypeDeclaration,
    property_spec,
)
from mloda.user import DataType, Feature

from mloda.community.feature_groups.data_operations.base import (
    COLUMN_REF_EXPECTED,
    IN_FEATURES_EXPECTED,
    OP_TOKEN_EXPECTED,
    KeyColumnInputsMixin,
    assert_key_columns_present,
    assert_source_columns_present,
    column_ref_value,
    is_column_ref,
    is_in_features_value,
    is_op_token,
    is_parametric_suffix,
    op_token_value,
    option_value,
    overflow_gap,
)

_OFFSET_TYPES = {
    "first_value": "First value in partition",
    "last_value": "Last value in partition",
}

#: Parametric offset families; each accepts a positive integer suffix (e.g. ``lag_3``).
_PARAMETRIC_OFFSET_DESCRIPTIONS = {
    "lag": "Value N rows before the current row",
    "lead": "Value N rows after the current row",
    "diff": "Difference from the value N rows before",
    "pct_change": "Percentage change from the value N rows before",
}

#: Parametric offset family names, derived from the descriptions.
_PARAMETRIC_OFFSET_FAMILIES: tuple[str, ...] = tuple(_PARAMETRIC_OFFSET_DESCRIPTIONS)


DIFF_OVERFLOW_WRAPS = overflow_gap(frozenset({"diff"}), "wraps an int64 diff overflow instead of raising")
DIFF_OVERFLOW_SQLITE_REAL = overflow_gap(
    frozenset({"diff"}), "turns an int64 diff overflow into REAL instead of raising"
)


def _is_supported_offset_type(value: object) -> bool:
    """Fixed offset types plus parametric lag_N / lead_N / diff_N / pct_change_N with N >= 1."""
    if not isinstance(value, str):
        return False
    if value in _OFFSET_TYPES:
        return True
    for family in _PARAMETRIC_OFFSET_FAMILIES:
        prefix = f"{family}_"
        if value.startswith(prefix):
            if is_parametric_suffix(value[len(prefix) :]):
                return True
    return False


class OffsetFeatureGroup(KeyColumnInputsMixin, FeatureChainParserMixin, OperationFeatureGroup):
    """Base class for offset operations that preserve row count.

    Offset operations access values at a fixed offset from the current row
    within an ordered partition. The output always has the same number of
    rows as the input.

    ## Supported Offset Types

    - ``lag_N``: Value N rows before the current row
    - ``lead_N``: Value N rows after the current row
    - ``diff_N``: Difference between current value and value N rows before
    - ``pct_change_N``: Percentage change from value N rows before
    - ``first_value``: First value in the partition
    - ``last_value``: Last value in the partition

    ## Feature Creation Methods

    ### 1. String-Based Creation

    Features follow the naming pattern: ``{source_column}__{offset_type}_offset``

    Examples::

        features = [
            Feature("sales__lag_1_offset", options=Options(context={
                "partition_by": ["region"], "order_by": "timestamp",
            })),
            Feature("price__diff_1_offset", options=Options(context={
                "partition_by": ["category"], "order_by": "date",
            })),
        ]

    ### 2. Configuration-Based Creation

    Uses Options with proper context parameter separation::

        feature = Feature(
            name="my_lag",
            options=Options(
                context={
                    "offset_type": "lag_1",
                    "in_features": "sales",
                    "partition_by": ["region"],
                    "order_by": "timestamp",
                }
            ),
        )

    ## Null Behavior

    Offset positions that fall outside the partition boundary produce null.
    For example, ``lag_1`` on the first row of a partition returns null.
    ``first_value`` and ``last_value`` ignore null source values; if all
    values in a partition are null, the result is null.

    ## Parameter Classification

    ### Context Parameters
    - ``offset_type``: The type of offset to perform
    - ``in_features``: The source feature
    - ``partition_by``: List of columns to partition by
    - ``order_by``: Column to order by within each partition
    """

    CONTRACT_VERSION = 1

    KEY_COLUMN_OPTIONS = ("partition_by", "order_by")

    MIN_IN_FEATURES = 1
    MAX_IN_FEATURES = 1

    OFFSET_TYPE = "offset_type"
    PARTITION_BY = "partition_by"
    ORDER_BY = "order_by"

    SUBTYPES = SubtypeDeclaration(key=OFFSET_TYPE, parametric_families=_PARAMETRIC_OFFSET_DESCRIPTIONS)

    # Named after OFFSET_TYPE so bind_name_captures binds it, including the parametric families
    # (lag_N / lead_N / diff_N / pct_change_N) the old allowed_values-based fallback missed.
    PREFIX_PATTERN = rf".*__(?P<{OFFSET_TYPE}>[\w]+)_offset$"

    # Aliases of the module tables the validator reads: overriding them in a subclass has no
    # effect, per-backend narrowing belongs in Implementation.supported.
    OFFSET_TYPES = _OFFSET_TYPES

    PARAMETRIC_OFFSET_FAMILIES: tuple[str, ...] = _PARAMETRIC_OFFSET_FAMILIES

    PROPERTY_MAPPING = {
        OFFSET_TYPE: property_spec(
            "Offset type applied within each partition",
            strict=True,
            allowed_values=OFFSET_TYPES,
            element_validator=_is_supported_offset_type,
            match_guard=is_op_token,
            expected=OP_TOKEN_EXPECTED,
        ),
        DefaultOptionKeys.in_features: property_spec(
            "Source feature for offset operation",
            strict=False,
            match_guard=is_in_features_value,
            expected=IN_FEATURES_EXPECTED,
        ),
        PARTITION_BY: property_spec(
            "List of columns to partition by",
            strict=False,
        ),
        ORDER_BY: property_spec(
            "Column to order by within each partition",
            strict=False,
            match_guard=is_column_ref,
            expected=COLUMN_REF_EXPECTED,
        ),
    }

    @classmethod
    def _supports_offset_type(cls, offset_type: str) -> bool:
        """Check if the given offset type is supported."""
        # Per-backend narrowing lives in Implementation.supported, not here.
        return _is_supported_offset_type(offset_type)

    @classmethod
    def _validate_string_match(cls, feature_name: str, operation_config: str, source_feature: str) -> bool:
        """Validate that the offset type is supported."""
        return cls._supports_offset_type(operation_config)

    @classmethod
    def match_feature_group_criteria(
        cls,
        feature_name: Any,
        options: Any,
        _data_access_collection: Any = None,
    ) -> bool:
        """Extend mixin matching with partition_by and order_by validation."""
        if not super().match_feature_group_criteria(feature_name, options, _data_access_collection):
            return False

        partition_by = options.get(cls.PARTITION_BY)
        if not isinstance(partition_by, (list, tuple)):
            return False
        if not partition_by:
            return False
        if not all(isinstance(item, str) for item in partition_by):
            return False

        if not is_column_ref(options.get(cls.ORDER_BY)):
            return False

        return True

    @classmethod
    def get_offset_type(cls, feature_name: str) -> str:
        """Extract the offset type from a feature name string."""
        prefix_patterns = cls._get_prefix_patterns()
        operation_config, _ = FeatureChainParser.parse_feature_name(feature_name, prefix_patterns)
        if operation_config is not None:
            return operation_config
        raise ValueError(f"Could not extract offset type from feature name: {feature_name}")

    @classmethod
    def _extract_offset_type(cls, feature: Feature) -> str:
        """Extract offset type from feature (string-based or config-based)."""
        feature_name = feature.name
        prefix_patterns = cls._get_prefix_patterns()
        operation_config, _ = FeatureChainParser.parse_feature_name(feature_name, prefix_patterns)
        if operation_config is not None:
            return operation_config
        offset_type = feature.options.get(cls.OFFSET_TYPE)
        if offset_type is None:
            raise ValueError(f"Could not extract offset type for {feature_name}")
        return op_token_value(offset_type)

    @classmethod
    def return_data_type_rule(cls, feature: Feature) -> DataType | None:
        """Declare DOUBLE for pct_change_N (a ratio); other offsets stay open."""
        offset_type = cls._extract_offset_type(feature)
        if offset_type.startswith("pct_change_") and is_parametric_suffix(offset_type[len("pct_change_") :]):
            return DataType.DOUBLE
        return None

    @classmethod
    def offset(
        cls,
        data: Any,
        features: FeatureSet,
        *,
        compute_offset: Callable[[Any, str, str, list[str], str, str], Any],
        unsupported_source: Callable[[Any, str], object | None] | None = None,
    ) -> Any:
        """Shared loop: extract params from each feature, delegate to compute_offset."""
        table = data

        for feature in features.features:
            feature_name = feature.name

            source_col = cls._extract_single_source_feature(feature)
            assert_source_columns_present(data, [source_col])
            offset_type = cls._extract_offset_type(feature)
            partition_by = feature.options.get(cls.PARTITION_BY)
            if not isinstance(partition_by, (list, tuple)) or not partition_by:
                raise ValueError(
                    f"offset requires a non-empty partition_by, got {partition_by!r} for feature {feature_name!r}."
                )
            partition_by = list(partition_by)
            # Any: matching requires order_by, but a direct call still passes an absent one through.
            order_by: Any = option_value(feature.options, cls.ORDER_BY, column_ref_value)
            assert_key_columns_present(data, partition_by, order_by)

            if unsupported_source is not None and offset_type.startswith(("diff_", "pct_change_")):
                descriptor = unsupported_source(data, source_col)
                if descriptor is not None:
                    raise ValueError(
                        f"Source column {source_col!r} must be numeric for {offset_type}; got {descriptor}."
                    )

            table = compute_offset(table, feature_name, source_col, partition_by, order_by, offset_type)

        return table
