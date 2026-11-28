"""Lint: data-operation families must not claim overlapping feature-name patterns.

Feature resolution is name-driven: the matcher routes a feature like
``value_int__sum_agg`` to a family by testing that family's ``PREFIX_PATTERN``
(and, for ``frame_aggregate``, its four real module-level patterns). As the
catalog grows, two families could claim overlapping name patterns, producing
order-dependent or ambiguous routing that nothing currently catches. This module
is the guardrail (issue #248), in the same spirit as the reflection invariants
in ``test_framework_support_matrix.py``. It also asserts every family is abstract or an ``OperationFeatureGroup``.

Two complementary checks run here:

- ``test_no_routing_collisions`` is the authoritative invariant. For every
  family's representative *valid* feature names, exactly one family's
  ``match_feature_group_criteria`` must accept the name. This uses the real
  router, so a raw-regex overlap that subtype validation disambiguates (e.g.
  ``window_aggregation`` rejecting ``sales__avg_7_day_window``) is not flagged.
  ``test_routing_is_exhaustive_over_generated_names`` raises the bar from the
  hand-picked representatives to each family's full vocabulary, generated from
  the family's own live op-type table (see :data:`NAME_GENERATORS`), so a
  collision on an unsampled categorical variant cannot slip through.

- ``test_no_unexpected_pattern_overlaps`` is the blunter check the issue asks
  for: it collects every family's ``PREFIX_PATTERN`` and fails if a
  representative name of one family is also matched (raw regex) by another
  family's pattern, unless the pair is in :data:`KNOWN_PATTERN_OVERLAPS` (a
  documented allowlist whose entries double as regression guards that the
  overlap is still disambiguated at routing time). This check is sampled over
  the representative names (the issue's chosen primitive), not an exhaustive
  regex-intersection proof.

``test_every_family_is_covered`` guards against a new family ``base.py`` being
added without a registry entry, so nothing escapes the lint.

``test_no_config_path_collisions`` covers the config path: a name matching no pattern, with a family's
documented ``config_options``, must be claimed by that family alone. Name-only families
(ema, ffill, sessionization) carry no ``config_options`` and are asserted to reject a config feature.

The negative tests (``test_find_*_detects_*``) feed planted collisions to the
detector functions so the guardrail is proven to fire, not merely to pass.
"""

from __future__ import annotations

import importlib
import inspect
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pytest
from mloda.provider import OperationFeatureGroup
from mloda.user import Options

from mloda.community.feature_groups.data_operations.tests.test_framework_support_matrix import is_artifact_path

REPO_ROOT = Path(__file__).resolve().parents[5]
DATA_OPERATIONS_ROOT = REPO_ROOT / "mloda" / "community" / "feature_groups" / "data_operations"

# Matches a class-level ``PREFIX_PATTERN = ...`` / ``PREFIX_PATTERN: ...`` definition,
# not a mere mention in a docstring or comment.
_PREFIX_DEF_RE = re.compile(r"^\s*PREFIX_PATTERN\s*[:=]", re.MULTILINE)

# Structural-only options: enough for families that require ``partition_by`` /
# ``order_by`` / ``time_column`` to accept their string-based names, but deliberately
# free of any operation-type key (``aggregation_type``, ``frame_type``, ...) so no
# family can match via the config-based path. Matching stays purely name-driven.
PERMISSIVE_OPTIONS = Options(context={"partition_by": ["g"], "order_by": "t", "time_column": "t"})


@dataclass(frozen=True)
class FamilySpec:
    """A data-operation family: where its base class lives, its representative
    valid feature names, and how to collect its matching patterns."""

    key: str
    module: str
    class_name: str
    representative_names: tuple[str, ...]
    # ``frame_aggregate``'s PREFIX_PATTERN is only the rolling member of its four
    # module-level compiled patterns (the set ``_get_prefix_patterns()`` returns). When
    # ``pattern_module_attrs`` is set these module attributes are collected, and
    # ``ignore_prefix_pattern`` drops the duplicated rolling entry.
    pattern_module_attrs: tuple[str, ...] = ()
    ignore_prefix_pattern: bool = False
    # Extra Options context the family needs before its name-based match accepts (e.g. ``lookup_mapping``).
    # Merged over the shared options for this family's names only, so PERMISSIVE_OPTIONS stays config-free.
    options: dict[str, Any] = field(default_factory=dict)
    # Documented config-path options (``in_features`` etc.); ``None`` for name-only families.
    config_options: dict[str, Any] | None = None


_DO = "mloda.community.feature_groups.data_operations"

FAMILIES: tuple[FamilySpec, ...] = (
    FamilySpec(
        "aggregation",
        f"{_DO}.aggregation.base",
        "AggregationFeatureGroup",
        ("sales__sum_agg",),
        config_options={"aggregation_type": "sum", "in_features": "v", "partition_by": ["g"]},
    ),
    FamilySpec(
        "binning",
        f"{_DO}.row_preserving.binning.base",
        "BinningFeatureGroup",
        ("value__bin_5", "value__qbin_10"),
        config_options={"binning_op": "bin", "n_bins": 5, "in_features": "v"},
    ),
    FamilySpec(
        "datetime",
        f"{_DO}.row_preserving.datetime.base",
        "DateTimeFeatureGroup",
        ("ts__year", "ts__dayofweek"),
        config_options={"datetime_op": "year", "in_features": "v"},
    ),
    FamilySpec("ema", f"{_DO}.row_preserving.ema.base", "EmaFeatureGroup", ("price__ema_20",)),
    FamilySpec("ffill", f"{_DO}.row_preserving.ffill.base", "FfillFeatureGroup", ("sales__ffill",)),
    FamilySpec(
        "frame_aggregate",
        f"{_DO}.row_preserving.frame_aggregate.base",
        "FrameAggregateFeatureGroup",
        ("sales__sum_rolling_3", "sales__avg_7_day_window", "sales__cumsum", "sales__expanding_avg"),
        pattern_module_attrs=("_ROLLING_PATTERN", "_TIME_WINDOW_PATTERN", "_CUMULATIVE_PATTERN", "_EXPANDING_PATTERN"),
        ignore_prefix_pattern=True,
        config_options={
            "aggregation_type": "sum",
            "frame_type": "rolling",
            "frame_size": 3,
            "in_features": "v",
            "partition_by": ["g"],
            "order_by": "t",
        },
    ),
    FamilySpec(
        "lookup",
        f"{_DO}.row_preserving.lookup.base",
        "LookupFeatureGroup",
        ("sales__lookup",),
        options={"lookup_mapping": {"a": "b"}},
        config_options={"in_features": "v", "lookup_mapping": {"a": "b"}},
    ),
    FamilySpec(
        "offset",
        f"{_DO}.row_preserving.offset.base",
        "OffsetFeatureGroup",
        ("sales__lag_1_offset",),
        config_options={"offset_type": "first_value", "in_features": "v", "partition_by": ["g"], "order_by": "t"},
    ),
    FamilySpec(
        "percentile",
        f"{_DO}.row_preserving.percentile.base",
        "PercentileFeatureGroup",
        ("sales__p50_percentile",),
        config_options={"percentile": 0.5, "in_features": "v", "partition_by": ["g"]},
    ),
    FamilySpec(
        "point_arithmetic",
        f"{_DO}.row_preserving.point_arithmetic.base",
        "PointArithmeticFeatureGroup",
        # Two operands: the documented pattern is ``{col_a}&{col_b}__{op}_point``,
        # so the one-operand form is not a valid name for this family (#403).
        ("x&y__add_point",),
        config_options={"arithmetic_op": "add", "in_features": ("a", "b")},
    ),
    FamilySpec(
        "rank",
        f"{_DO}.row_preserving.rank.base",
        "RankFeatureGroup",
        ("sales__row_number_ranked",),
        config_options={"rank_type": "row_number", "in_features": "v", "partition_by": ["g"], "order_by": "t"},
    ),
    FamilySpec(
        "resample",
        f"{_DO}.row_changing.resample.base",
        "ResampleFeatureGroup",
        ("metric__resample_60_minute_mean",),
        config_options={"in_features": "v", "time_column": "t", "resample_op": "60_minute_mean"},
    ),
    FamilySpec(
        "scalar_aggregate",
        f"{_DO}.row_preserving.scalar_aggregate.base",
        "ScalarAggregateFeatureGroup",
        ("value__sum_scalar",),
        config_options={"aggregation_type": "sum", "in_features": "v"},
    ),
    FamilySpec(
        "scalar_arithmetic",
        f"{_DO}.row_preserving.scalar_arithmetic.base",
        "ScalarArithmeticFeatureGroup",
        ("value__add_constant",),
        config_options={"arithmetic_op": "add", "in_features": "v", "constant": 2},
    ),
    FamilySpec(
        "sessionization",
        f"{_DO}.row_preserving.sessionization.base",
        "SessionizationFeatureGroup",
        ("session__sessionize_30_minute",),
    ),
    FamilySpec(
        "string",
        f"{_DO}.string.base",
        "StringFeatureGroup",
        ("name__upper",),
        config_options={"string_op": "upper", "in_features": "v"},
    ),
    FamilySpec(
        "time_bucketization",
        f"{_DO}.row_preserving.time_bucketization.base",
        "TimeBucketizationFeatureGroup",
        ("ts__floor_30_minute",),
        config_options={"bucket_op": "floor_30_minute", "in_features": "v"},
    ),
    FamilySpec(
        "window_aggregation",
        f"{_DO}.row_preserving.window_aggregation.base",
        "WindowAggregationFeatureGroup",
        ("sales__sum_window",),
        config_options={"window_aggregation_type": "sum", "in_features": "v", "partition_by": ["g"]},
    ),
)


# (owner_key, representative_name, other_key): raw-regex PREFIX_PATTERN overlaps that
# are known-safe because the other family's ``match_feature_group_criteria`` rejects
# the name via subtype validation. Each entry is asserted (below) to still be both a
# real raw overlap and disambiguated at routing time, so a stale entry fails loudly.
KNOWN_PATTERN_OVERLAPS: frozenset[tuple[str, str, str]] = frozenset(
    {
        ("frame_aggregate", "sales__avg_7_day_window", "window_aggregation"),
    }
)


@dataclass(frozen=True)
class Collision:
    """A representative name whose set of accepting families is not exactly its owner."""

    representative_name: str
    owner: str
    acceptors: tuple[str, ...]

    @property
    def kind(self) -> str:
        return "OWNER_REJECTS" if self.owner not in self.acceptors else "MULTI_MATCH"


def _load_class(spec: FamilySpec) -> Any:
    return getattr(importlib.import_module(spec.module), spec.class_name)


def collect_prefix_patterns(families: tuple[FamilySpec, ...]) -> dict[str, list[re.Pattern[str]]]:
    """Collect each family's matching patterns as compiled regexes.

    Uses ``PREFIX_PATTERN`` by default. For families that declare
    ``pattern_module_attrs`` (``frame_aggregate``) the named module-level patterns
    are collected, and when ``ignore_prefix_pattern`` is set the placeholder
    ``PREFIX_PATTERN`` is skipped.
    """
    patterns: dict[str, list[re.Pattern[str]]] = {}
    for spec in families:
        module = importlib.import_module(spec.module)
        compiled: list[re.Pattern[str]] = []
        if not spec.ignore_prefix_pattern:
            compiled.append(re.compile(getattr(module, spec.class_name).PREFIX_PATTERN))
        for attr in spec.pattern_module_attrs:
            value = getattr(module, attr)
            compiled.append(value if isinstance(value, re.Pattern) else re.compile(value))
        patterns[spec.key] = compiled
    return patterns


def find_pattern_overlaps(
    family_patterns: dict[str, list[re.Pattern[str]]],
    families: tuple[FamilySpec, ...],
) -> list[tuple[str, str, str]]:
    """Raw-regex overlaps as ``(owner_key, representative_name, other_key)``.

    For each family's representative names, report every *other* family whose
    collected patterns also match the name (``re.Pattern.search``). The allowlist
    is NOT applied here; callers filter against :data:`KNOWN_PATTERN_OVERLAPS`.
    """
    overlaps: list[tuple[str, str, str]] = []
    for spec in families:
        for name in spec.representative_names:
            for other_key, compiled in family_patterns.items():
                if other_key == spec.key:
                    continue
                if any(pattern.search(name) for pattern in compiled):
                    overlaps.append((spec.key, name, other_key))
    return overlaps


def find_collisions(
    families: tuple[FamilySpec, ...],
    options: Options,
    classes: dict[str, Any],
) -> list[Collision]:
    """Routing-level collisions via ``match_feature_group_criteria``.

    For each family's representative names, the set of families in ``classes``
    that accept the name must be exactly ``{owner}``. Returns a :class:`Collision`
    for every name where that does not hold (owner rejects its own name, or more
    than one family accepts).
    """
    collisions: list[Collision] = []
    for spec in families:
        for name in spec.representative_names:
            name_options = Options(context={**options.context, **spec.options}) if spec.options else options
            acceptors = tuple(
                key for key, cls in classes.items() if cls.match_feature_group_criteria(name, name_options)
            )
            if acceptors != (spec.key,):
                collisions.append(Collision(name, spec.key, acceptors))
    return collisions


def find_config_collisions(families: tuple[FamilySpec, ...], classes: dict[str, Any]) -> list[Collision]:
    """Config-path collisions: a nameless feature with a family's ``config_options`` must match only that family."""
    collisions: list[Collision] = []
    for spec in families:
        if spec.config_options is None:
            continue
        options = Options(context=dict(spec.config_options))
        acceptors = tuple(key for key, cls in classes.items() if cls.match_feature_group_criteria("my_result", options))
        if acceptors != (spec.key,):
            collisions.append(Collision("my_result", spec.key, acceptors))
    return collisions


def discover_family_base_modules(root: Path = DATA_OPERATIONS_ROOT, repo_root: Path = REPO_ROOT) -> set[str]:
    """Dotted modules of every non-artifact ``base.py`` under *root* that defines a ``PREFIX_PATTERN``."""
    modules: set[str] = set()
    for base_py in root.rglob("base.py"):
        rel = base_py.relative_to(repo_root)
        if is_artifact_path(rel):
            continue
        if not _PREFIX_DEF_RE.search(base_py.read_text(encoding="utf-8")):
            continue
        modules.add(".".join(rel.with_suffix("").parts))
    return modules


def discover_uncovered_families(root: Path = DATA_OPERATIONS_ROOT, repo_root: Path = REPO_ROOT) -> list[str]:
    """Dotted module paths of ``data_operations`` ``base.py`` files that define a
    ``PREFIX_PATTERN`` but are absent from :data:`FAMILIES`. Build artifact copies are skipped."""
    covered = {spec.module for spec in FAMILIES}
    return sorted(discover_family_base_modules(root, repo_root) - covered)


def _format_collision(collision: Collision) -> str:
    if collision.kind == "OWNER_REJECTS":
        return (
            f"{collision.representative_name!r}: owner {collision.owner!r} does not accept its own "
            f"representative name (acceptors={list(collision.acceptors)}). "
            "Fix the representative name or the family's matcher."
        )
    return (
        f"{collision.representative_name!r}: routed to multiple families {list(collision.acceptors)} "
        f"(owner={collision.owner!r}). Two families claim overlapping feature-name patterns."
    )


def _real_classes() -> dict[str, Any]:
    return {spec.key: _load_class(spec) for spec in FAMILIES}


# --- exhaustive valid-name generators -----------------------------------------


# One generator per ``FamilySpec.key``, each producing that family's full set of
# valid feature names from the family's OWN live vocabulary (imported, never
# re-listed here). This lets routing be verified over every categorical op-type
# variant instead of a hand-picked sample. The ``NAME_GENERATORS`` registry below
# maps each FAMILIES key to its generator, and ``generate_valid_names`` looks up
# and calls it.
def _gen_aggregation() -> tuple[str, ...]:
    # Vocabulary: AGGREGATION_TYPES (aggregation_base). Names: ``{col}__{type}_agg``.
    from mloda.community.feature_groups.data_operations.aggregation_base import AGGREGATION_TYPES

    return tuple(f"sales__{t}_agg" for t in AGGREGATION_TYPES)


def _gen_window_aggregation() -> tuple[str, ...]:
    # Vocabulary: window_aggregation.base.AGGREGATION_TYPES. Names: ``{col}__{type}_window``.
    from mloda.community.feature_groups.data_operations.row_preserving.window_aggregation.base import AGGREGATION_TYPES

    return tuple(f"sales__{t}_window" for t in AGGREGATION_TYPES)


def _gen_scalar_aggregate() -> tuple[str, ...]:
    # Vocabulary: scalar_aggregate.base.AGGREGATION_TYPES. Names: ``{col}__{type}_scalar``.
    from mloda.community.feature_groups.data_operations.row_preserving.scalar_aggregate.base import AGGREGATION_TYPES

    return tuple(f"value__{t}_scalar" for t in AGGREGATION_TYPES)


def _gen_scalar_arithmetic() -> tuple[str, ...]:
    # Vocabulary: scalar_arithmetic.base.ARITHMETIC_OPERATIONS. Names: ``{col}__{op}_constant``.
    from mloda.community.feature_groups.data_operations.row_preserving.scalar_arithmetic.base import (
        ARITHMETIC_OPERATIONS,
    )

    return tuple(f"value__{op}_constant" for op in ARITHMETIC_OPERATIONS)


def _gen_point_arithmetic() -> tuple[str, ...]:
    # Vocabulary: point_arithmetic.base.ARITHMETIC_OPERATIONS.
    # Names: ``{col_a}&{col_b}__{op}_point`` - the family needs two operands, so
    # the one-operand form is not part of its vocabulary (#403).
    from mloda.community.feature_groups.data_operations.row_preserving.point_arithmetic.base import (
        ARITHMETIC_OPERATIONS,
    )

    return tuple(f"x&y__{op}_point" for op in ARITHMETIC_OPERATIONS)


def _gen_rank() -> tuple[str, ...]:
    # Vocabulary: RankFeatureGroup.RANK_TYPES (static) plus the dynamic numeric forms
    # ``ntile_N/top_N/bottom_N`` + digit >= 1 accepted by ``_supports_rank_type``
    # (rank/base.py; the >= 1 guard lives there, not in PREFIX_PATTERN). Names:
    # ``{col}__{type}_ranked``.
    from mloda.community.feature_groups.data_operations.row_preserving.rank.base import RankFeatureGroup

    static = tuple(f"sales__{t}_ranked" for t in RankFeatureGroup.RANK_TYPES)
    dynamic = tuple(f"sales__{t}_ranked" for t in ("ntile_4", "top_5", "bottom_3"))
    return static + dynamic


def _gen_offset() -> tuple[str, ...]:
    # Vocabulary: OffsetFeatureGroup.OFFSET_TYPES (static) plus the inline dynamic prefixes
    # ``lag_/lead_/diff_/pct_change_`` + digit >= 1 accepted by ``_supports_offset_type``
    # (offset/base.py:123). Names: ``{col}__{type}_offset``.
    from mloda.community.feature_groups.data_operations.row_preserving.offset.base import OffsetFeatureGroup

    static = tuple(f"sales__{t}_offset" for t in OffsetFeatureGroup.OFFSET_TYPES)
    dynamic = tuple(f"sales__{p}1_offset" for p in ("lag_", "lead_", "diff_", "pct_change_"))
    return static + dynamic


def _gen_binning() -> tuple[str, ...]:
    # Vocabulary: BINNING_OPS (binning/base.py). Names: ``{col}__{op}_{N}``; both rep numerics
    # (bin_5, qbin_10) are emitted so reps stay a subset of the generated set.
    from mloda.community.feature_groups.data_operations.row_preserving.binning.base import BINNING_OPS

    return tuple(f"value__{op}_{n}" for op in BINNING_OPS for n in (5, 10))


def _gen_datetime() -> tuple[str, ...]:
    # Vocabulary: DATETIME_OPS (datetime/base.py). The op is the whole suffix: ``{col}__{op}``.
    from mloda.community.feature_groups.data_operations.row_preserving.datetime.base import DATETIME_OPS

    return tuple(f"ts__{c}" for c in DATETIME_OPS)


def _gen_string() -> tuple[str, ...]:
    # Vocabulary: STRING_OPS (string/base.py). The op is the whole suffix: ``{col}__{op}``.
    from mloda.community.feature_groups.data_operations.string.base import STRING_OPS

    return tuple(f"name__{op}" for op in STRING_OPS)


def _gen_percentile() -> tuple[str, ...]:
    # Pattern ``(p\d+)_percentile`` (percentile/base.py); numeric slot, one fixed value suffices.
    return ("sales__p50_percentile",)


def _gen_ema() -> tuple[str, ...]:
    # Pattern ``ema_\d+`` (ema/base.py); numeric slot, one fixed value suffices.
    return ("price__ema_20",)


def _gen_ffill() -> tuple[str, ...]:
    # Pattern ``__ffill`` (ffill/base.py); no vocabulary.
    return ("sales__ffill",)


def _gen_lookup() -> tuple[str, ...]:
    # Pattern ``__lookup`` (lookup/base.py); no vocabulary.
    return ("sales__lookup",)


def _gen_sessionization() -> tuple[str, ...]:
    # Vocabulary: SESSIONIZATION_UNITS (sessionization/base.py). Names: ``{col}__sessionize_{N}_{unit}``.
    from mloda.community.feature_groups.data_operations.row_preserving.sessionization.base import SESSIONIZATION_UNITS

    return tuple(f"session__sessionize_30_{unit}" for unit in SESSIONIZATION_UNITS)


def _gen_time_bucketization() -> tuple[str, ...]:
    # Vocabulary: TIME_BUCKETIZATION_OPS x TIME_BUCKETIZATION_UNITS (time_bucketization/base.py).
    # Names: ``{col}__{op}_{N}_{unit}``; _parse_bucket_op only accepts n=1 for the calendar units
    # in _CALENDAR_UNITS (base.py:103), so the numeric slot is 1 there and a fixed 30 otherwise.
    from mloda.community.feature_groups.data_operations.row_preserving.time_bucketization.base import (
        _CALENDAR_UNITS,
        TIME_BUCKETIZATION_OPS,
        TIME_BUCKETIZATION_UNITS,
    )

    return tuple(
        f"ts__{op}_{1 if unit in _CALENDAR_UNITS else 30}_{unit}"
        for op in TIME_BUCKETIZATION_OPS
        for unit in TIME_BUCKETIZATION_UNITS
    )


def _gen_resample() -> tuple[str, ...]:
    # Vocabulary: RESAMPLE_AGGS x RESAMPLE_UNITS (resample/base.py). Names: ``{col}__resample_{N}_{unit}_{agg}``.
    from mloda.community.feature_groups.data_operations.row_changing.resample.base import RESAMPLE_AGGS, RESAMPLE_UNITS

    return tuple(f"metric__resample_60_{unit}_{agg}" for unit in RESAMPLE_UNITS for agg in RESAMPLE_AGGS)


def _gen_frame_aggregate() -> tuple[str, ...]:
    # Vocabulary: _AGGREGATION_TYPES (and _TIME_UNITS) from frame_aggregate/base.py, expanded over
    # the four module-level patterns (_ROLLING/_TIME_WINDOW/_CUMULATIVE/_EXPANDING_PATTERN).
    from mloda.community.feature_groups.data_operations.row_preserving.frame_aggregate.base import (
        _AGGREGATION_TYPES,
        _TIME_UNITS,
    )

    aggs = sorted(_AGGREGATION_TYPES)
    rolling = tuple(f"sales__{t}_rolling_3" for t in aggs)
    time_window = tuple(f"sales__{t}_7_{unit}_window" for t in aggs for unit in sorted(_TIME_UNITS))
    cumulative = tuple(f"sales__cum{t}" for t in aggs)
    expanding = tuple(f"sales__expanding_{t}" for t in aggs)
    return rolling + time_window + cumulative + expanding


NAME_GENERATORS: dict[str, Callable[[], tuple[str, ...]]] = {
    "aggregation": _gen_aggregation,
    "binning": _gen_binning,
    "datetime": _gen_datetime,
    "ema": _gen_ema,
    "ffill": _gen_ffill,
    "frame_aggregate": _gen_frame_aggregate,
    "lookup": _gen_lookup,
    "offset": _gen_offset,
    "percentile": _gen_percentile,
    "point_arithmetic": _gen_point_arithmetic,
    "rank": _gen_rank,
    "resample": _gen_resample,
    "scalar_aggregate": _gen_scalar_aggregate,
    "scalar_arithmetic": _gen_scalar_arithmetic,
    "sessionization": _gen_sessionization,
    "string": _gen_string,
    "time_bucketization": _gen_time_bucketization,
    "window_aggregation": _gen_window_aggregation,
}


def generate_valid_names(spec: FamilySpec) -> tuple[str, ...]:
    """Exhaustive valid feature names for a family, from its live vocabulary.

    Returns the family's full set of valid feature names from its registered
    generator, or () if no generator is registered for the key."""
    gen = NAME_GENERATORS.get(spec.key)
    return gen() if gen is not None else ()


# --- authoritative invariants -------------------------------------------------


def test_no_routing_collisions() -> None:
    collisions = find_collisions(FAMILIES, PERMISSIVE_OPTIONS, _real_classes())
    assert collisions == [], "Routing collisions across data-operation families:\n" + "\n".join(
        _format_collision(c) for c in collisions
    )


def test_every_family_has_a_name_generator() -> None:
    missing = [spec.key for spec in FAMILIES if spec.key not in NAME_GENERATORS]
    assert missing == [], (
        "These families have no entry in NAME_GENERATORS (register a generator that builds each "
        "family's valid feature names from its live vocabulary):\n  " + "\n  ".join(missing)
    )


def test_representative_names_are_generated() -> None:
    for spec in FAMILIES:
        generated = set(generate_valid_names(spec))
        missing = sorted(set(spec.representative_names) - generated)
        assert missing == [], (
            f"{spec.key}: representative names {missing} are absent from the generated vocabulary. "
            "The sampled reps drifted from the exhaustive set; fix the generator or the reps."
        )


def test_routing_is_exhaustive_over_generated_names() -> None:
    exhaustive = tuple(replace(spec, representative_names=generate_valid_names(spec)) for spec in FAMILIES)
    total = sum(len(generate_valid_names(s)) for s in FAMILIES)
    assert total > len(FAMILIES), (
        "Generated vocabulary is vacuous (expected many names per family); NAME_GENERATORS is empty "
        "or under-populated, so exhaustive routing would pass trivially."
    )
    collisions = find_collisions(exhaustive, PERMISSIVE_OPTIONS, _real_classes())
    assert collisions == [], "Routing collisions over generated vocabulary:\n" + "\n".join(
        _format_collision(c) for c in collisions
    )


def test_generator_drift_is_caught_as_owner_rejects() -> None:
    spec = FAMILIES[0]
    bad = replace(spec, representative_names=(*generate_valid_names(spec), "col__NOTAREALOP_zzz"))
    collisions = find_collisions((bad,), PERMISSIVE_OPTIONS, _real_classes())
    assert any(c.kind == "OWNER_REJECTS" and c.representative_name == "col__NOTAREALOP_zzz" for c in collisions), (
        "Planted bogus name 'col__NOTAREALOP_zzz' was not flagged as OWNER_REJECTS for its owning "
        "family; the self-validation proof that generator drift surfaces as a collision does not hold."
    )


def test_no_unexpected_pattern_overlaps() -> None:
    overlaps = find_pattern_overlaps(collect_prefix_patterns(FAMILIES), FAMILIES)
    unexpected = [o for o in overlaps if o not in KNOWN_PATTERN_OVERLAPS]
    assert unexpected == [], (
        "Unexpected PREFIX_PATTERN overlaps (a representative name of one family is also "
        "matched by another family's pattern):\n  "
        + "\n  ".join(
            f"{name!r} (owner={owner}) also matched by {other}'s pattern" for owner, name, other in unexpected
        )
    )


def test_known_overlaps_are_present_and_still_disambiguated() -> None:
    actual = set(find_pattern_overlaps(collect_prefix_patterns(FAMILIES), FAMILIES))
    classes = _real_classes()
    for owner, name, other in KNOWN_PATTERN_OVERLAPS:
        assert (owner, name, other) in actual, (
            f"Allowlisted overlap {(owner, name, other)} no longer occurs as a raw-regex overlap; "
            "remove the stale KNOWN_PATTERN_OVERLAPS entry."
        )
        assert not classes[other].match_feature_group_criteria(name, PERMISSIVE_OPTIONS), (
            f"Allowlisted overlap {(owner, name, other)} is no longer disambiguated: {other} now "
            f"accepts {name!r}. This is a real collision, not a safe overlap."
        )


def test_every_family_is_covered() -> None:
    uncovered = discover_uncovered_families()
    assert uncovered == [], (
        "These data-operation base.py modules define a PREFIX_PATTERN but are missing from "
        "FAMILIES (extend it so the collision lint covers them):\n  " + "\n  ".join(uncovered)
    )


@pytest.mark.parametrize("cls", _real_classes().values(), ids=lambda cls: cls.__name__)
def test_family_base_is_abstract_or_operation_group(cls: Any) -> None:
    """A family is abstract (per-framework subclasses) or an OperationFeatureGroup (core dispatches)."""
    assert inspect.isabstract(cls) or issubclass(cls, OperationFeatureGroup), (
        f"{cls.__name__} must be abstract or an OperationFeatureGroup"
    )


_OPERATION_GROUP_FAMILIES = (
    "aggregation",
    "binning",
    "datetime",
    "ema",
    "ffill",
    "frame_aggregate",
    "lookup",
    "offset",
    "percentile",
    "point_arithmetic",
    "rank",
    "resample",
    "scalar_aggregate",
    "scalar_arithmetic",
    "sessionization",
    "string",
    "time_bucketization",
    "window_aggregation",
)


def test_operation_group_families_are_converted() -> None:
    converted = {key for key, cls in _real_classes().items() if issubclass(cls, OperationFeatureGroup)}
    assert converted == set(_OPERATION_GROUP_FAMILIES)


@pytest.mark.parametrize("key", _OPERATION_GROUP_FAMILIES)
def test_operation_group_lists_mixins_first_and_the_operation_group_last(key: str) -> None:
    """No FeatureGroup base: plain mixins come first and the operation group last."""
    from mloda.provider import FeatureGroup

    group = _load_class(next(spec for spec in FAMILIES if spec.key == key))
    assert group.__bases__[-1] is OperationFeatureGroup
    assert FeatureGroup not in group.__bases__
    for base in group.__bases__[:-1]:
        assert not issubclass(base, FeatureGroup), f"{group.__name__} base {base.__name__} is a FeatureGroup subclass"


@pytest.mark.parametrize("key", _OPERATION_GROUP_FAMILIES)
def test_operation_group_manifest_lists_the_group_and_its_implementations(key: str) -> None:
    """An operation-group family lists its group plus Implementations, one per compute framework."""
    from mloda.provider import FeatureGroup, Implementation

    spec = next(spec for spec in FAMILIES if spec.key == key)
    group = _load_class(spec)
    assert issubclass(group, OperationFeatureGroup)
    manifest = importlib.import_module(spec.module.removesuffix(".base") + ".manifest")
    assert group in manifest.FEATURE_GROUPS
    implementations = [cls for cls in manifest.FEATURE_GROUPS if cls is not group]
    assert implementations
    for cls in implementations:
        assert issubclass(cls, Implementation)
        assert not issubclass(cls, FeatureGroup)
        assert cls.feature_group is group
    frameworks = [cls.compute_framework for cls in implementations]
    assert len(set(frameworks)) == len(frameworks)


def test_every_family_module_is_discovered_on_disk() -> None:
    missing = sorted({spec.module for spec in FAMILIES} - discover_family_base_modules())
    assert missing == [], (
        "These FAMILIES modules were not discovered on disk; an over-broad build-artifact skip "
        "(is_artifact_path) would hide real family modules like this:\n  " + "\n  ".join(missing)
    )


# --- config-path invariants ---------------------------------------

# (owner, sorted acceptors): empty because every family has its own discriminator option.
KNOWN_CONFIG_OVERLAPS: frozenset[tuple[str, tuple[str, ...]]] = frozenset()


def _known(collision: Collision) -> bool:
    return (collision.owner, tuple(sorted(collision.acceptors))) in KNOWN_CONFIG_OVERLAPS


def test_no_config_path_collisions() -> None:
    collisions = [c for c in find_config_collisions(FAMILIES, _real_classes()) if not _known(c)]
    assert collisions == [], "Config-path collisions across data-operation families:\n" + "\n".join(
        f"{c.owner!r} config is accepted by {list(c.acceptors)}" for c in collisions
    )


def test_known_config_overlaps_still_occur() -> None:
    actual = {(c.owner, tuple(sorted(c.acceptors))) for c in find_config_collisions(FAMILIES, _real_classes())}
    stale = sorted(KNOWN_CONFIG_OVERLAPS - actual)
    assert stale == [], f"Stale KNOWN_CONFIG_OVERLAPS entries (overlap no longer occurs): {stale}"


@pytest.mark.parametrize("key", ["ema", "ffill", "sessionization"])
def test_name_only_families_reject_a_config_feature(key: str) -> None:
    """Name-only families claim nothing on the config path, even with their old shared options."""
    cls = _real_classes()[key]
    options = Options(context={"in_features": "v", "order_by": "t"})
    assert not cls.match_feature_group_criteria("my_result", options)
    assert next(s for s in FAMILIES if s.key == key).config_options is None


# --- negative tests: prove the detectors actually fire ------------------------


class _AcceptAll:
    @classmethod
    def match_feature_group_criteria(cls, feature_name: object, options: object, _dac: object = None) -> bool:
        return True


class _AcceptNone:
    @classmethod
    def match_feature_group_criteria(cls, feature_name: object, options: object, _dac: object = None) -> bool:
        return False


def test_find_collisions_detects_multi_match() -> None:
    specs = (FamilySpec("alpha", "m", "C", ("col__op_x",)),)
    collisions = find_collisions(specs, PERMISSIVE_OPTIONS, {"alpha": _AcceptAll, "beta": _AcceptAll})
    assert len(collisions) == 1
    assert collisions[0].kind == "MULTI_MATCH"
    assert set(collisions[0].acceptors) == {"alpha", "beta"}


def test_find_collisions_detects_owner_rejects() -> None:
    specs = (FamilySpec("alpha", "m", "C", ("col__op_x",)),)
    collisions = find_collisions(specs, PERMISSIVE_OPTIONS, {"alpha": _AcceptNone})
    assert len(collisions) == 1
    assert collisions[0].kind == "OWNER_REJECTS"


def test_find_config_collisions_detects_multi_match() -> None:
    specs = (FamilySpec("alpha", "m", "C", ("col__op_x",), config_options={"in_features": "v"}),)
    collisions = find_config_collisions(specs, {"alpha": _AcceptAll, "beta": _AcceptAll})
    assert len(collisions) == 1
    assert collisions[0].kind == "MULTI_MATCH"
    assert set(collisions[0].acceptors) == {"alpha", "beta"}
    assert find_config_collisions((replace(specs[0], config_options=None),), {"alpha": _AcceptAll}) == []


def test_find_pattern_overlaps_detects_planted_overlap() -> None:
    specs = (
        FamilySpec("alpha", "m", "C", ("col__op_zz",)),
        FamilySpec("beta", "m", "C", ("col__op_yy",)),
    )
    patterns = {"alpha": [re.compile(r".*_zz$")], "beta": [re.compile(r".*_zz$")]}
    overlaps = find_pattern_overlaps(patterns, specs)
    assert ("alpha", "col__op_zz", "beta") in overlaps
    assert all(owner != other for owner, _name, other in overlaps)


def test_discover_uncovered_families_reports_planted_family(tmp_path: Path) -> None:
    """A planted base.py defining a PREFIX_PATTERN under root is reported by its dotted path."""
    base_py = tmp_path / "pkg" / "some_family" / "base.py"
    base_py.parent.mkdir(parents=True)
    base_py.write_text("PREFIX_PATTERN = r'__op$'\n", encoding="utf-8")
    uncovered = discover_uncovered_families(root=tmp_path / "pkg", repo_root=tmp_path)
    assert uncovered == ["pkg.some_family.base"]


@pytest.mark.parametrize("artifact_part", ["build", "dist", "something.egg-info", ".tox", ".venv"])
def test_discover_uncovered_families_skips_build_artifact_dirs(tmp_path: Path, artifact_part: str) -> None:
    """A base.py copy under a build artifact directory is not reported alongside the real module."""
    body = "PREFIX_PATTERN = r'__op$'\n"
    real = tmp_path / "pkg" / "some_family" / "base.py"
    real.parent.mkdir(parents=True)
    real.write_text(body, encoding="utf-8")
    copy = tmp_path / "pkg" / "some_family" / artifact_part / "lib" / "pkg" / "some_family" / "base.py"
    copy.parent.mkdir(parents=True)
    copy.write_text(body, encoding="utf-8")
    uncovered = discover_uncovered_families(root=tmp_path / "pkg", repo_root=tmp_path)
    assert uncovered == ["pkg.some_family.base"]
