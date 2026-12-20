---
name: benchmarking-models
description: Benchmark the speed of a Wren model's log density and gradient with `@bmodel` or `benchmark_model`. Use when timing a model, comparing performance before and after a change, or comparing AD backends.
---

# Benchmarking models

```julia
using Wren, Wren.Dists
using Enzyme  # the AD backend package must be loaded

@wren function f()
    x ~ Exponential()
end

@bmodel f()                       # benchmarks `lp` only
@bmodel f() DEFAULT_AD            # also benchmarks `lp_and_grad`
@bmodel f() DEFAULT_AD seconds=5  # run each benchmark for longer, useful for reducing noise
```

`@bmodel` returns a `BenchmarkResult`; use `display(...)` to print it.
Times are the **fastest** sample, not the mean.

Individual results are in the `{function_name}_bench` fields.
The interesting `{function_name}`s are usually `lp` and `lp_and_grad`, but `parameters` (draw from the prior) and `logjoint` (logdensity in model space) are also available.
Each of these are a Chairmarks result and have further sub-fields `time` (in seconds) and `allocs`

For reliable results, some models also require BLAS threads to be pinned with `LinearAlgebra.BLAS.set_num_threads(1)`.

## Fine details

Read `docs/src/howtos/benchmarking.md`.

`WrenCore.benchmark_model` also allows you to specify more options than `@bmodel`.
Most benchmarking work should not require this, though.

## Benchmark suite (`bench` subdirectory)

Do NOT run this. This is meant to only be run by maintainers.
