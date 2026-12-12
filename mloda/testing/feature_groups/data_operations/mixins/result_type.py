"""Reusable result-type test mixin: each op passes core's shape check.

Provides ``test_mixin_result_type``: runs core's ``check_feature_group_shape`` per case on source data with
nulls and fails on its failures; core decides what the group's and Implementation's divergence records excuse.
Ops a typed group leaves untyped are marked in ``untyped_result_type_ids()`` and still run the shape check.
A case whose twin check core skips fails unless it has a twin overlay or is listed in ``result_type_twin_free_ids()``.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from typing import ClassVar, NamedTuple

import pytest
from mloda.provider import DefaultOptionKeys, FeatureGroup, FeatureSet
from mloda.user import FeatureName, Options

from mloda.testing.feature_group_shape import check_feature_group_shape
from mloda.testing.feature_groups.data_operations.base import DataOpsTestBase, declares_nan_as_null
from mloda.testing.feature_groups.data_operations.mixins.case_parametrization import CaseParametrizationTestMixin
from mloda.testing.typed_data import TypedTestData

_SKIPPED_TWIN_PREFIXES = (
    "twins: not checked: no second option set",
    "twins: not checked: the run alone under the twin options raised",
)


def name_bound_case_ids(cases: Mapping[str, FeatureSet]) -> frozenset[str]:
    """Ids of cases without ``in_features`` in their options: the feature name binds the op."""
    key = DefaultOptionKeys.in_features.value
    ids = set()
    for case, feature_set in cases.items():
        options = next(iter(feature_set.features)).options
        if key not in {str(k) for k in (*options.group, *options.context)}:
            ids.add(case)
    return frozenset(ids)


class KnownFinding(NamedTuple):
    """A known failure of one case: ``match`` is a substring every failure contains, ``reason`` links the issue."""

    match: str
    reason: str


class ResultTypeTestMixin(DataOpsTestBase, CaseParametrizationTestMixin):
    """Mixin failing each case on core's shape-check failures."""

    _case_fixtures: ClassVar[dict[str, str]] = {"result_type_case": "result_type_cases"}

    @classmethod
    def result_type_cases(cls) -> dict[str, FeatureSet]:
        """Case id -> one-feature FeatureSet: one per typed op, or per op if untyped.

        Ops a typed group leaves untyped are also listed in ``untyped_result_type_ids()``.
        """
        raise NotImplementedError("Subclass must override result_type_cases")

    @classmethod
    def untyped_result_type_ids(cls) -> frozenset[str]:
        """Case ids whose op declares no output type on a typed group. Default: none."""
        return frozenset()

    @classmethod
    def result_type_known_findings(cls) -> dict[str, KnownFinding]:
        """Case id -> ``KnownFinding``; the case xfails while it fails only with the named failure.

        Any failure that does not contain ``match`` fails the test, and so does a case that passes.
        """
        return {}

    @classmethod
    def result_type_twin_options(cls) -> dict[str, Options]:
        """Case id -> twin overlay passed to core's ``twin_options=``. Default: none."""
        return {}

    @classmethod
    def result_type_twin_free_ids(cls) -> frozenset[str]:
        """Case ids intentionally without a twin check; their skipped twin check passes. Default: none."""
        return frozenset()

    @classmethod
    def result_type_data(cls) -> TypedTestData:
        """Source data the cases run on; every input column a case reads must hold a null. Default: source_data()."""
        return cls.source_data()

    def test_mixin_result_type(self, result_type_case: str) -> None:
        """Core's shape check reports no failures for the case."""
        cases = self.result_type_cases()
        assert cases, f"{type(self).__name__}.result_type_cases() is empty"
        marked = self.untyped_result_type_ids()
        unknown_marked = sorted(marked - cases.keys())
        assert not unknown_marked, f"untyped_result_type_ids() names ids outside result_type_cases(): {unknown_marked}"
        findings = self.result_type_known_findings()
        unknown_findings = sorted(findings.keys() - cases.keys())
        assert not unknown_findings, (
            f"result_type_known_findings() names ids outside result_type_cases(): {unknown_findings}"
        )
        twins = self.result_type_twin_options()
        unknown_twins = sorted(twins.keys() - cases.keys())
        assert not unknown_twins, f"result_type_twin_options() names ids outside result_type_cases(): {unknown_twins}"
        twin_free = self.result_type_twin_free_ids()
        unknown_free = sorted(twin_free - cases.keys())
        assert not unknown_free, f"result_type_twin_free_ids() names ids outside result_type_cases(): {unknown_free}"
        feature = next(iter(cases[result_type_case].features))
        name = str(feature.name)
        group = self.feature_group_class()
        impl = self.implementation_class()
        typed_group = inspect.getattr_static(group, "return_data_type_rule") is not inspect.getattr_static(
            FeatureGroup, "return_data_type_rule"
        )
        assert typed_group or not marked, (
            "untyped_result_type_ids() is non-empty but the group declares no return_data_type_rule"
        )
        if typed_group:
            rule = group.return_data_type_rule(feature)
            if result_type_case in marked:
                assert rule is None, (
                    f"{result_type_case} ({name}) declares {rule}: move it out of untyped_result_type_ids()"
                )
            else:
                assert rule is not None, f"{name} has no return_data_type_rule"
        subtype = impl.canonical_subtype(group, name, feature.options)
        subtypes = frozenset({subtype}) if subtype else frozenset()
        if subtype is not None and subtype not in self.declared_supported(set()):
            pytest.skip(f"{impl.__name__} does not support {subtype!r}")

        data = self.result_type_data()
        inputs = [
            str(f.name)
            for f in group.declared_input_features(feature.options, FeatureName(name)) or ()
            if str(f.name) in data.types
        ]
        named: set[str] = set()
        for key, value in feature.options.context.items():
            if str(key) == DefaultOptionKeys.in_features.value:
                continue
            named.update(str(v) for v in (value if isinstance(value, (list, tuple, set, frozenset)) else [value]))
        sources = [col for col in inputs if col not in named]
        has_null = [col for col in sources if None in data.to_python_dict()[col]]
        assert has_null or not sources, (
            f"{name}: none of the source columns {sources} holds a null in result_type_data()"
        )

        group_options = dict(feature.options.group)
        if declares_nan_as_null(impl, subtypes):
            group_options["allow_variants"] = "nan_as_null"
        options = Options(group=group_options, context=dict(feature.options.context))
        result = check_feature_group_shape(
            group,
            options,
            input_data=data,
            adapter=self.adapter,
            requests=[name],
            require_run=True,
            twin_options=twins.get(result_type_case),
        )

        bad = list(result.failures)
        if result_type_case in findings:
            finding = findings[result_type_case]
            if bad and all(finding.match in b for b in bad):
                pytest.xfail(finding.reason)
            if bad:
                raise AssertionError(f"{name}: known finding expects only {finding.match!r}, got: " + "; ".join(bad))
            raise AssertionError(
                f"{result_type_case} ({name}) is a known finding but no longer reproduces: "
                "remove it from result_type_known_findings()"
            )
        assert not bad, f"{name}: " + "; ".join(bad)
        skipped = [n for n in result.notes if n.startswith(_SKIPPED_TWIN_PREFIXES)]
        if skipped and result_type_case not in twin_free:
            raise AssertionError(
                f"{name}: {skipped[0]}: pass result_type_twin_options() or list {result_type_case} "
                "in result_type_twin_free_ids()"
            )
        if result_type_case in twin_free and not any(n.startswith("twins: not checked") for n in result.notes):
            raise AssertionError(
                f"{result_type_case} ({name}) is twin-free but its twin check ran: "
                "remove it from result_type_twin_free_ids()"
            )
