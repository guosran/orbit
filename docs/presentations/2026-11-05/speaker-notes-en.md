# ORBIT speaker notes · 2026-11-05

## 1

ORBIT optimizes an entire program rather than a single operator. The goal is to jointly choose computation structure, data organization, and resource mapping; NPU execution is one backend validation path.

## 2

The original shape, temporal scheduling, replica, tiling, fusion, and fission dimensions remain central. Data organization extends that search space: for example, smaller tiles may make longer residency feasible.

## 3

Tasks describe computation, dependencies describe ordering and delivery requirements, and data objects describe regions, versions, layouts, and copies. Multiple edges can share a copy, so storage and transfer creation are accounted for once.

## 4

Both a shared copy and separate local copies can be useful. The better plan depends on parallelism, storage capacity, contention, and how long each copy remains valid.

## 5

The architecture model captures compute, storage, communication, and sharing constraints. Host and accelerator regions provide execution boundaries; one invocation incurs a submission event shared by its input edges.

## 6

A selected subgraph of the whole program can execute on the host while the surrounding tasks execute on the SDA. Crossing a region boundary may require data transfer depending on storage placement; entering a submitted SDA region also incurs launch overhead. The CPU tasks have their own compute costs, and the scheduler combines these costs with communication and submission events to evaluate the complete program.

## 7

Data actions enter the existing joint-search loop. Backend compute and communication estimates are combined by resource-constrained scheduling, rather than simply adding independent latencies.

## 8

Common copies, residency search, and direct AIR execution provide an executable foundation. Next we profile the bottlenecks and compare structural-only, data-only, staged, and joint search to test the value of coupling.
