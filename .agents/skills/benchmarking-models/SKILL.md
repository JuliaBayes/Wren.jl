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
```

`@bmodel` returns a `BenchmarkResult`; use `display(...)` to print it.
Times are the **fastest** sample, not the mean.

Individual results are in the `{function_name}_bench` fields, e.g. `br.lp_bench.time`.

`@bmodel` only accepts `seconds` and `extras` keyword arguments.
For anything else (e.g. which parameters to benchmark at), use `benchmark_model` directly.

## Reducing jitter

Many models are fairly stable, but sometimes to get reliable results you need to reduce the variance in benchmark times.
You can run each benchmark for longer:

```julia
@bmodel f() DEFAULT_AD seconds=5  # run each benchmark for longer
```

Some models also require BLAS threads to be pinned with `LinearAlgebra.BLAS.set_num_threads(1)`.

For more details, read `docs/src/howtos/benchmarking.md`.

## Benchmark suite (`bench` subdirectory)

Do NOT run this. This is meant to only be run by maintainers.
