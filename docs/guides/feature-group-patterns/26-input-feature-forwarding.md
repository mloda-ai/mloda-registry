# Pattern 26: Consuming Another Group's Root Feature (Input-Feature Option Forwarding)

When a feature group declares **another group's** feature in `input_features()`, the consumer hands its own group options down to that upstream feature. This page covers how that forwarding works and how to keep a consumer's query-specific options (a selector, a `top_k`, a local threshold) off an upstream whose option surface should stay clean.

**What**: Controlling which of a consumer's options flow to an input feature it does not own.
**When**: A feature group consumes a source/corpus/connector feature published by a different group (e.g. a RAG connector consuming a `knowledge_graph` source).
**Why**: Options set on the consumer forward to input features by default; an upstream that does not recognize a forwarded key rejects the feature.
**Where**: `input_features()` return values, on the `Feature(...)` objects you construct there.
**How**: Leave children at the default to inherit everything, declare a consumer-local key with `property_spec(..., forward_to_inputs=False)`, or use the typed opt-outs `forward_group`, `forward_group_exclude`, and the context pull/push pair `inherit_context_keys` / `propagate_context_keys`.

## The Default: Group Options Forward

A consumer's **group** options flow onto every input feature by default, except keys the consumer declares `forward_to_inputs=False`, as every `credential_handle_spec` key is (see [A Credential Handle the Input Reads Too](#a-credential-handle-the-input-reads-too)). **Context** options never flow by default, for an explicit `Feature(...)` child and a bare-string child alike. `in_features` itself never flows.

| Consumer option category | Flows to input features by default? | How to change it |
|--------------------------|-------------------------------------|------------------|
| `group` | Yes (all keys except those the consumer declares `forward_to_inputs=False`, including its own credential handle keys) | `forward_to_inputs=False` on the consumer's spec; `forward_group`, `forward_group_exclude` on the child |
| `context` | No | `inherit_context_keys` (child pull) or `propagate_context_keys` (consumer push) |
| `in_features` | Never | not configurable |

Forward-by-default means a consumer configured once at the top ("use backend X") transparently configures the upstream too. The cost: a consumer-local key you never meant for the upstream also forwards. Whether that fails resolution depends on the upstream: if the forwarded key carries a value its `PROPERTY_MAPPING` or a custom match hook rejects, resolution fails, naming the rejecting candidate and its reason:

```text
Feature group(s) eliminated while matching '<feature_name>':
  - <Candidate> (option value): <reason>
```

That is the signal to carve the key out with `forward_to_inputs=False` on the consumer's spec, `forward_group_exclude`, an allowlist, or `forward_group=False`.

## Caveat: A Forwarded Source Pointer Reaches Every Input

A class-name pointer such as `options={"CsvFG": path}` is a group option, so it forwards to the input features and binds them to that source (Pattern 27, "Pointing a feature at a group"). So a consumer whose inputs come from several sources must put each pointer on its own input feature (or use the `DataAccessCollection`). A forwarded pointer to a source without the column aborts with the missing-column error.

To read a derived name straight from the source, scope with `feature_group=` (accepts the class or its name as a string; see [FeatureConfig Fields](22-feature-config.md#featureconfig-fields)).

## The Directives

Set these on the `Feature(...)` you return from `input_features()`:

| Directive | Effect |
|-----------|--------|
| `forward_group=None` (default) | Inherit **all** consumer group keys, except those the consumer declares `forward_to_inputs=False` (its credential handle keys included). Leave children here unless you have a reason not to. |
| `forward_group=True` | Same as the default. Do **not** stamp this on children: it destroys the `None` sentinel that tells "author said nothing" from "author made a choice". |
| `forward_group=False` | Inherit **nothing**. Isolates the child from the consumer's group options. |
| `forward_group={"a", "b"}` | Allowlist: inherit only these group keys. |
| `forward_group_exclude={"top_k"}` | Forward everything **except** these keys. The child-side fit for a consumer-local selector; a consumer that owns the key can use [`forward_to_inputs=False`](#consumer-local-keys-forward_to_inputsfalse) instead. |
| `inherit_context_keys={"tenant"}` | Pull these **context** keys from the consumer into the child's context. |
| `split_context_keys={"top_k"}` | Split the group's calls by these **context** keys' values; forwards nothing. |

`forward_group=False` combined with a non-empty `forward_group_exclude` is contradictory and raises `ValueError`. It is also the only directive that stops the consumer's pushed context keys (`propagate_context_keys`, `cascade_context_keys`); `forward_group_exclude`, an allowlist and `forward_to_inputs=False` filter group keys only.

## Worked Example: A Connector Consuming a Source Feature

`GraphRagConnector` runs a query against a knowledge graph. It consumes the `knowledge_graph` root feature published by a different group. The connector accepts a `backend` selector (which the upstream also understands, so it *should* forward) and a `top_k` (purely consumer-local, which the upstream rejects, so it must **not** forward).

```python
from typing import Any

from mloda.provider import FeatureGroup, FeatureSet
from mloda.user import Feature, FeatureName, Options


class GraphRagConnector(FeatureGroup):
    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        # `backend` forwards by default (the upstream understands it).
        # `top_k` is consumer-local; carve it off so the upstream is not asked to match it.
        # `tenant` lives in context, so it does not flow implicitly: pull it explicitly.
        return {
            Feature(
                "knowledge_graph",
                forward_group_exclude={"top_k"},
                inherit_context_keys={"tenant"},
            )
        }

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any: ...
```

Caller side, the consumer is configured once:

```python
Feature(
    "graph_rag_answer",
    Options(
        group={"backend": "neo4j", "top_k": 5},
        context={"tenant": "acme"},
    ),
)
```

`backend="neo4j"` reaches `knowledge_graph`; `top_k=5` does not; `tenant="acme"` reaches it because the child pulled it. If the consumer would rather **push** context down (so each of its direct input features sees it without opting in, except a child declared with `forward_group=False`; the push is one hop), it sets `propagate_context_keys` on its own `Options` instead:

```python
Options(context={"tenant": "acme"}, propagate_context_keys=frozenset({"tenant"}))
```

`inherit_context_keys` (child pull) and `propagate_context_keys` (consumer push) are symmetric; use whichever side owns the decision. See [Options: Context Propagation](11-options.md#context-propagation).

## Hand-Set or Renamed Context Keys

The pull and push directives copy a key under its own name, and a key received through them splits the group's calls by value. A consumer that sets an input's context itself, or maps its own key to another name (its `candidates_top_k` configures the input's `top_k`), marks the key with `split_context_keys`; otherwise the input can share a call with a sibling feature of the same group that carries another value, and reads that value.

Once any feature of the group marks a key, all the group's features split by its value; equal values still share a call. The key must already be in that Feature's own `context` (a missing key raises `ValueError`); pass a set, frozenset, list or tuple of `str` (anything else raises `TypeError`).

```python
from typing import Any, ClassVar

import pytest

from mloda.provider import DataCreatorFeatureGroup, FeatureGroup, FeatureSet, property_spec
from mloda.user import Feature, FeatureName, Options, PluginCollector, mloda

guide26_calls: list[Any] = []


class Guide26Candidates(DataCreatorFeatureGroup):
    PROPERTY_MAPPING: ClassVar = {"top_k": property_spec("Candidates to return", context=True)}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"guide26_candidates", "guide26_candidate_count"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        guide26_calls.append(sorted((str(f.name), f.options.get("top_k")) for f in features.features))
        return {str(f.name): [f.options.get("top_k")] for f in features.features}


class Guide26Ranker(FeatureGroup):
    PROPERTY_MAPPING: ClassVar = {"candidates_top_k": property_spec("Candidates to rank", context=True)}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"guide26_ranked"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {
            Feature(
                "guide26_candidates",
                Options(context={"top_k": options.get("candidates_top_k")}),
                split_context_keys={"top_k"},
            )
        }

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"guide26_ranked": data["guide26_candidates"]}


def _run_split(direct_top_k: int) -> Any:
    guide26_calls.clear()
    return mloda.run_all(
        [
            Feature("guide26_candidate_count", Options(context={"top_k": direct_top_k})),
            Feature("guide26_ranked", Options(context={"candidates_top_k": 2})),
        ],
        compute_frameworks=["PythonDictFramework"],
        plugin_collector=PluginCollector.enabled_feature_groups({Guide26Candidates, Guide26Ranker}),
    )


def test_split_context_keys_splits_a_renamed_key() -> None:
    result = _run_split(3)
    assert sorted(guide26_calls) == [[("guide26_candidate_count", 3)], [("guide26_candidates", 2)]]
    assert result.frame_for("guide26_ranked")["guide26_ranked"] == [2]
    assert result.frame_for("guide26_candidate_count")["guide26_candidate_count"] == [3]

    result = _run_split(2)
    assert guide26_calls == [[("guide26_candidate_count", 2), ("guide26_candidates", 2)]]
    assert result.frame_for("guide26_ranked")["guide26_ranked"] == [2]
    assert result.frame_for("guide26_candidate_count")["guide26_candidate_count"] == [2]


def test_split_context_keys_validates_its_keys() -> None:
    with pytest.raises(ValueError, match="not found in context"):
        Feature("guide26_candidates", Options(context={"top_k": 1}), split_context_keys={"missing"})
    with pytest.raises(TypeError):
        Feature("guide26_candidates", Options(context={"top_k": 1}), split_context_keys="top_k")  # type: ignore[arg-type]
```

## Consumer-Local Keys: forward_to_inputs=False

The consumer that owns a key can declare it once instead of excluding it on every child with `forward_group_exclude`, as the example above does. It filters group keys only, so declare the spec with `context=False`; a child's explicit `forward_group` allowlist naming the key still brings it back. `child.options_forwarded_from(consumer_options, LocalTopKConnector)` previews what the child receives.

```python
from mloda.provider import property_spec


class LocalTopKConnector(FeatureGroup):
    PROPERTY_MAPPING = {"top_k": property_spec("Result count", context=False, forward_to_inputs=False)}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("knowledge_graph", inherit_context_keys={"tenant"})}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any: ...
```

### A Credential Handle the Input Reads Too

A `credential_handle_spec` key is always `forward_to_inputs=False`. A consumer that does not declare it forwards it like any group key, so the input reads the handle. A consumer that declares it, because it reads the handle too, sets it on the child explicitly; without that, planning fails because the input's handle is not set. A `forward_group` allowlist also works but logs that both groups declare the key.

```python
import hashlib
import hmac
from typing import Any, ClassVar

from mloda.community.feature_groups.example import CredentialExampleFeatureGroup
from mloda.provider import DataCreatorFeatureGroup, FeatureGroup, FeatureSet, credential_handle_spec, read_credential
from mloda.user import Credential, DataAccessCollection, Feature, FeatureName, Options, PluginCollector, mloda

KEY = CredentialExampleFeatureGroup.KEY_HANDLE


class Guide26Emails(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"email"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"email": ["ada@example.com"]}


class SignatureCheck(FeatureGroup):
    PROPERTY_MAPPING: ClassVar = {KEY: credential_handle_spec("Signing key handle", required_fields=("key",))}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"signature_ok"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("email"), Feature("email__hmac_signed", Options(group={KEY: options.get(KEY)}))}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        key = read_credential(features.get_options_key(KEY))["key"].encode()
        expected = [hmac.new(key, value.encode(), hashlib.sha256).hexdigest() for value in data["email"]]
        data["signature_ok"] = [a == b for a, b in zip(expected, data["email__hmac_signed"], strict=True)]
        return data


def test_consumer_hands_its_handle_to_the_input() -> None:
    result = mloda.run_all(
        [Feature("signature_ok", Options(group={KEY: "signing"}))],
        compute_frameworks=["PythonDictFramework"],
        plugin_collector=PluginCollector.enabled_feature_groups(
            {Guide26Emails, CredentialExampleFeatureGroup, SignatureCheck}
        ),
        data_access_collection=DataAccessCollection(credentials={"signing": Credential(key="guide-26-signing-key")}),
    )
    assert result.frame_for("signature_ok")["signature_ok"] == [True]
```

A directive that keeps the consumer's `connection_handle` (or `data_access_handle`) off an input works the same way: if every compute framework the input may run on requires a connection and the `DataAccessCollection` holds more than one that fits, the input's connection is ambiguous and planning raises `ValueError`. Set the handle on the input in `input_features()` and keep the directive.

## Conflicts Raise, Equal Values Are a No-Op

If a forwarded group key already exists on the child with a **different** value, forwarding raises `ValueError` (naming the key, both values, and the opt-out remedies). If the child already holds the **same** value, forwarding is a silent no-op. So a child may safely pre-set a key to the value the consumer would forward; it may not silently override it.

## Forwarding and Frames

A forwarded group key reaches the root, so each option set gets its own root call and working frame, and the source is read once per option set. A key that does not forward (`forward_to_inputs=False`, `forward_group_exclude`, a `forward_group` allowlist without it, `forward_group=False`) stops at the consumer: the consumer's option sets share one input call, and the source is read once. Twins (one name under two option sets, such as `graph_rag_answer` with two `top_k` values above) fork at the consumer, each into its own working frame seeded from the input's; a feature that reads both twins raises `ColumnCollisionError`. See [Which Features Share a Working Frame](12-calculate-feature.md#which-features-share-a-working-frame).

## Caveat: Bare-String Children Cannot Carry Directives

The directives above only take effect on children returned as explicit `Feature(...)` objects. A child returned as a **bare string** from `input_features()` (e.g. `return {"knowledge_graph"}`) is constructed with a fresh, empty `Options` and then goes through the same forward-by-default merge as any explicit `Feature(name)` child, so it inherits the consumer's entire group; context reaches it only through the consumer's `propagate_context_keys` push. The difference is that a string has nowhere to hang a directive: there is no child-side directive to carve a key off a bare-string child. To control what the upstream sees, whether that means excluding a key, isolating the child, or selecting which context reaches it, return an explicit `Feature("knowledge_graph", forward_group_exclude={...})`, not the string. The consumer-side exception: a key the consumer declares `forward_to_inputs=False` stays off a bare-string child too.

## Test

```python
from mloda.user import FeatureName, Options


def test_connector_carves_local_key_and_pulls_context():
    child = next(iter(GraphRagConnector().input_features(Options(), FeatureName("graph_rag_answer"))))
    assert str(child.name) == "knowledge_graph"
    assert child.forward_group_exclude == frozenset({"top_k"})
    assert child.inherit_context_keys == frozenset({"tenant"})
    # Children are left at the default sentinel, not stamped True.
    assert child.forward_group is None


def test_consumer_local_key_stays_off_the_input():
    consumer = Options(group={"backend": "neo4j", "top_k": 5}, context={"tenant": "acme"})
    child = next(iter(LocalTopKConnector().input_features(consumer, FeatureName("graph_rag_answer"))))
    forwarded = child.options_forwarded_from(consumer, LocalTopKConnector)
    assert forwarded.group == {"backend": "neo4j"}
    assert forwarded.context == {"tenant": "acme"}
```

## Real Implementations

| File | Description |
|------|-------------|
| [test_input_features_forward_group_defaults.py](https://github.com/mloda-ai/mloda/blob/0.9.0/tests/test_plugins/feature_group/experimental/test_input_features_forward_group_defaults.py) | Plugin `input_features()` leaving children at the default sentinel; explicit directives preserved |
| [test_feature_collection_forwarding.py](https://github.com/mloda-ai/mloda/blob/0.9.0/tests/test_core/test_abstract_plugins/test_components/test_feature_collection_forwarding.py) | `forward_group` / `forward_group_exclude` allowlist and carve-out semantics |
| [property_spec.py](https://github.com/mloda-ai/mloda/blob/0.23.0/mloda/core/abstract_plugins/components/property_spec.py) | `property_spec(..., forward_to_inputs=False)`: consumer-local keys |
| [feature.py](https://github.com/mloda-ai/mloda/blob/0.23.0/mloda/core/abstract_plugins/components/feature.py) | `Feature.options_forwarded_from`: preview what an input receives |
| [Feature Configuration](https://mloda-ai.github.io/mloda/in_depth/feature-config/) | Group vs context, propagation |

## Combines With

- **Pattern 1 (Root features)**: the upstream you consume is typically a root/source feature group.
- **Pattern 8 (Links joins)**: an alternative when the two groups relate by a join key rather than a direct input dependency.
- **[Options](11-options.md)**: group vs context, and `propagate_context_keys`.
- **Pattern 27 (Source FeatureGroups)**: pointers forward to inputs, and a source group declines names it cannot confirm
