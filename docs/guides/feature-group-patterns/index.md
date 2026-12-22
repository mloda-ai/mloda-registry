# Feature Group Patterns

Feature group patterns define reusable approaches for organizing, transforming, validating, and connecting features across frameworks and execution environments.

See also: [Create a feature group](../09-create-feature-group.md)

## Guides

1. [Root features](01-root-features.md) - Base input features and feature group foundations
2. [Simple Derived features](02-derived-features.md) - Features generated from existing features
3. [Chained features](03-chained-features.md) - Sequential feature dependencies and pipelines
4. [Multi-input features](04-multi-input-features.md) - Combining multiple inputs into derived features
5. [Multi-output features](05-multi-output-features.md) - Producing multiple outputs from a feature group
6. [Artifact features](06-artifact-features.md) - Features backed by stored artifacts or assets
7. [Index features](07-index-features.md) - Index-based feature handling and lookup behavior
8. [Links joins](08-links-joins.md) - Linking and joining feature groups together
9. [Framework specific](09-framework-specific.md) - Framework-dependent feature implementations
10. [Testing guide](10-testing-guide.md) - Testing strategies and validation practices, starting from the shipped `mloda.testing` kit map, including plan locks
11. [Options](11-options.md) - Configurable feature group options and behaviors; secrets by credential handle
12. [calculate_feature](12-calculate-feature.md) - Calculation patterns for feature generation
13. [Feature naming](13-feature-naming.md) - Naming conventions and organization rules
14. [Feature matching](14-feature-matching.md) - How mloda finds the right FeatureGroup
15. [Filter concepts](15-filter-concepts.md) - Feature filtering logic and concepts
16. [Validators](16-validators.md) - Validation rules and feature integrity checks
17. [Data connection matching](17-data-connection-matching.md) - Matching features with data connections
18. [Datatypes](18-datatypes.md) - Supported feature data types and compatibility
19. [Domain](19-domain.md) - Using domains to organize and match features with specific FeatureGroups
20. [Versioning](20-versioning.md) - Feature version management and compatibility
21. [Experimental shortcuts](21-experimental-shortcuts.md) - Helper patterns for faster feature prototyping and workflow experimentation
22. [Feature config](22-feature-config.md) - JSON-based feature definition for AI agents and config pipelines
23. [Streaming](23-streaming.md) - Consume results incrementally with `stream_all`
24. [Realtime Execution](24-realtime.md) - Reuse execution plans with `prepare` + `run`
25. [Masking](25-masking.md) - Conditional aggregation via `mask` context option
26. [Input-feature forwarding](26-input-feature-forwarding.md) - Consuming another group's root feature and controlling which options forward upstream
27. [Source FeatureGroups](27-input-data-readers.md) - Pointing a feature at a source group, custom file formats, non-file / HTTP sources, credential binding vs run-time reads, and required declarations
28. [Backend families](28-backend-families.md) - Three shapes for letting exactly one sibling backend claim a feature
29. [Binary-backed features](29-binary-backed-features.md) - Running a compiled, license-gated binary as a black-box model over Arrow IPC
30. [Table pipelines](30-table-pipelines.md) - Several CSVs, cleaning, joins and one output table, with a base class recipe

## Related Guides

- [Compute Framework Patterns](../compute-framework-patterns/index.md)
- [Data Operation Patterns](../data-operation-patterns/index.md)
