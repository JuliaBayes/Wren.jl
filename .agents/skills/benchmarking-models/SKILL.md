---
name: benchmarking-models
description: Benchmark the speed of a Wren model's log density and gradient with `@bmodel` or `benchmark_model`. Use when timing a model, comparing performance before and after a change, or comparing AD backends.
---

# Benchmarking models

## Environment

Use a temporary environment, as described in `CLAUDE.md`.
Dev Wren, WrenCore and WrenDists all from the same checkout: if only Wren is dev'd, WrenCore and WrenDists come from the registry, and you are not benchmarking the local code.
Then add the AD backend packages you need (e.g. Enzyme, Mooncake).

## Basic usage

```julia
using Wren, Wren.Dists
using Enzyme  # the AD backend package must be loaded

@wren function f()
    x ~ Exponential()
end

@bmodel f()                                   # benchmarks `lp` only
@bmodel f() DEFAULT_AD                        # also benchmarks `lp_and_grad`
@bmodel f() lp_and_grad=DEFAULT_AD seconds=5  # run each benchmark for longer, useful for reducing noise
```

`@bmodel f() adtype` is shorthand for `@bmodel f() lp_and_grad=adtype`, and does not affect how `lp` is run.
The shorthand can't be combined with keyword arguments.
To benchmark both functions with Reactant, use `@bmodel f() lp=WithReactant() lp_and_grad=REACTANT_AD`.

`@bmodel` returns a `BenchmarkResult`; use `display(...)` to print it.
Times are the **fastest** sample, not the mean.

Individual results are in the `{function_name}_bench` fields.
The interesting `{function_name}`s are usually `lp` and `lp_and_grad`, but `parameters` (draw from the prior) and `logjoint` (logdensity in model space) are also available.
Each of these are a Chairmarks result and have further sub-fields `time` (in seconds) and `allocs`

For reliable results, some models also require BLAS threads to be pinned with `LinearAlgebra.BLAS.set_num_threads(1)`.

## Comparing before and after a change

Two versions of a package can't be loaded in one Julia session, so benchmark each version
in its own temporary environment and session (e.g. with a git worktree for the baseline).

## Reporting results

Report the times for `lp` and `lp_and_grad`, the `grad / lp` ratio, and allocations.
When comparing before and after, give a table with both times and the ratio between them for each model.

## Finer details

Read `docs/src/howtos/benchmarking.md`.

`WrenCore.benchmark_model` also allows you to specify more options than `@bmodel`.
Most benchmarking work should not require this, though.

By default, the parameters are drawn from the prior with a fixed seed, so every run benchmarks the same parameters.
If you pass your own `latent_source` to `benchmark_model`, make sure that is still true.

## The `bench` directory

Do NOT run anything in `bench`. These are meant to only be run by maintainers.
