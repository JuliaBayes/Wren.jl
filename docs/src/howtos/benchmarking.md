# [Benchmarking](@id benchmarking)

## Benchmarks over time

Wren has a benchmarking suite which runs several PosteriorDB models, plus their gradients under Enzyme and Mooncake.
The code for this is in `bench/suite`, and you can view the results at [https://juliabayes.org/Wren.jl/bench](https://juliabayes.org/Wren.jl/bench).

This suite is currently run manually by the maintainers in order to guarantee that the results are at least somewhat consistent from run to run.
(On GitHub Actions, the results are not consistent enough to be useful, since the underlying hardware is not guaranteed to be the same from run to run.)

## `@bmodel`

The easiest way to benchmark models is to use the [`@bmodel`](@ref) macro:

```@example benchmarking
using Wren, Wren.Dists

@wren function f()
    x ~ Exponential()
    z ~ MvNormalScale(zeros(3), abs(x) * I)
end

@bmodel f()
```

When passed a single argument, `@bmodel` will just benchmark `lp`: the time it takes to compute the log-joint probability with [a vectorised interface](@ref vectorisation) (this is the same as e.g. `LogDensityProblems.logdensity`, if you are familiar with that interface).

Note that benchmarks report the **fastest** time out of all the samples, since that varies the least between runs.

### AD

To additionally benchmark gradients, you can pass an `AbstractADType` as a second positional argument to `@bmodel`:

```@example benchmarking
using Enzyme

# `Wren.DEFAULT_AD` is the same as `AutoEnzyme(; mode=Reverse)`.
@bmodel f() DEFAULT_AD
```

In addition to `lp`, this will also benchmark `lp_and_grad`, which is the time taken to compute the log-joint plus its gradient (i.e., `LogDensityProblems.logdensity_and_gradient`).

We expect that most use cases of `@bmodel` will fall into this category, since this is essentially the most important piece of information for optimising a model for inference methods like NUTS.

### General preparation

`@bmodel model adtype` is really shorthand for `@bmodel model lp=nothing lp_and_grad=adtype`.
This says that `lp` should not be 'prepared' specially, and that `lp_and_grad` should be 'prepared' with the given AD backend.
However, you can also pass other values for these keyword arguments if you want to prepare these in a different way.
This is most useful with Reactant, where you have to additionally pass `lp` if you want the primal to be compiled with Reactant (see the [Working with Reactant page](@ref reactant-vecmodel) for more info):

```@example benchmarking
using Reactant

@bmodel f() lp=WithReactant() lp_and_grad=REACTANT_AD
```

### Accessing the results

To access the data in this benchmark, you can directly access the fields of the [`BenchmarkResult`](@ref) object.
The relevant fields are named `{function_name}_bench`:

```@example benchmarking
br = @bmodel f()

br.lp_bench # This is a `Chairmarks.Sample`
```

```@example benchmarking
br.lp_bench.time, br.lp_bench.allocs
```

## Pitfalls

If you are trying to do comparative benchmarking i.e. comparing performance before and after, you may very well need to fix the number of BLAS threads to get consistent results.
You can do so either by calling `LinearAlgebra.BLAS.set_num_threads(1)`, or by setting the `OPENBLAS_NUM_THREADS` environment variable before starting Julia.

This recommendation in the context of Wren is mostly based on anecdotal evidence, but [BenchmarkTools.jl also recommends this](https://juliaci.github.io/BenchmarkTools.jl/stable/manual/#Miscellaneous-tips-and-info): see also [this thread on Julia Discourse](https://discourse.julialang.org/t/regarding-the-multithreaded-performance-of-openblas/75450) for more info.

To get more reliable results, you may also want to increase the amount of time spent benchmarking.
You can do so by passing `seconds=5.0` to either `@bmodel` or `benchmark_model` (the default is 1 second).

## More control

`@bmodel` is shorthand for the [`benchmark_model`](@ref) function, which contains more keyword arguments, including ones to control how the model is vectorised (for example, which parameters to benchmark at).

## Testing AD correctness

To check that an AD backend gives the right log-density and gradient, use [`test_ad`](@ref).
By default this compares against ForwardDiff, but you can also compare against another backend with [`WithBackend`](@ref), or against known values with [`WithExpectedResult`](@ref).
If the results don't match, an [`ADIncorrectException`](@ref) is thrown.

## Docstrings

```@docs; canonical=false
@bmodel
benchmark_model
test_ad
```
