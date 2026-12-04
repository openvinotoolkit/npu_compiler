# Vertical Fusion Outlining

The `vertical-fusion-outlining` pass separates functions at eligible
`VPU.VerticalFusion` boundaries before VF tiling and bufferization. Tile and
instance thresholds control when outlining takes place.

## Shared Producer Locality

An eligible untiled shared producer and its supported views can move into the
first consumer partition after dependency-order checks. When all consumers are
already in that partition, no consumer partitions need to merge.

For consumers in multiple partitions, the complete first-to-last consumer
interval must satisfy both conditions:

- Every operation is a terminal consumer of the producer group, a supported
  metadata-only view, a constant, or untiled post-processing derived from the
  consumers. Derived operations must have no regions or memory effects, one
  statically shaped result, and must not be Concat.
- Cross-partition operands inside the interval must come from the producer
  group being moved, constants, or previously visited consumers and their
  derived operations. The last case is allowed only for post-processing,
  not for dependencies into another terminal consumer.

The second condition rejects dependent consumer stages, including dependencies
through views, while allowing local derived chains such as projection views
and RoPE. Every attempted merge checks the current complete interval, so
previous merges cannot hide unrelated computation from a later check. Rejected
groups keep their existing outlining boundaries and pass shared results across
function calls; the pass does not duplicate producer computation.

This is a locality admission policy, not a CMX-fit estimate. Summing logical
producer results would count view aliases and omit tiled distribution, live
ranges, consumer workspace, and prefetch allocations. Physical CMX allocation
is handled later by bufferization and memory scheduling.

The existing concat/view placement and tiled producer-to-slice protections are
separate policies and are unchanged by this shared-producer guard.
