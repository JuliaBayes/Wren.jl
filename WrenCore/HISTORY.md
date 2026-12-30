# 0.4.0

## Breaking changes

The constructor for `VecModel` has been changed.
Please see the `VecModel` docstring for full details of the new API, but in particular, you will need to replace the following calls:

  - `VecModel(model)` - unchanged
  - `VecModel(model, adtype::AutoReactant)` -> `VecModel(model; lp=WithReactant(), lp_and_grad=AutoReactant(...))`
  - `VecModel(model, adtype::AbstractADType)` -> `VecModel(model; lp_and_grad=AutoBackend(...))`

This change disentangles the way in which `lp` and `lp_and_grad` are prepared, which in turn paves the way for preparing other targets such as batched log-densities. (#480, #498)

`reduce_copies` is now internal and is no longer exported. (#482, #485)

# 0.3.6

Preserve the type of model arguments when they are copied upon model construction. (#507, #508)

# 0.3.5

Reduce the amount of work done when storing parameter values that are views or reshaped arrays. (#495, #497)

# 0.3.4

Improve AD performance on submodels. (#486, #489, #490)

# 0.3.3

Skip unnecessary copies of submodel arguments under Enzyme. (#471, #472)

# 0.3.2

Implement 13 more PosteriorDB models, including time series, a hierarchical Gaussian process and regularised horseshoe regressions. (#199)

# 0.3.1

When using `VecModel`s created with Reactant, convert parameter inputs back to the type that the `lp` and `lp_and_grad` functions were compiled with. (#439)

# 0.3.0

Allow model evaluation functions to be compiled under Reactant.
(Previously, only a `VecModel` i.e. a linearised interface was provided.)
Please see the ['Working with Reactant' docs](https://juliabayes.org/Wren.jl/stable/explanations/reactant/) for more information. (#446)

`WrenCore.REACTANT_AD` is now exported (it is equivalent to `AutoReactant(AutoEnzyme(; mode=Reverse))`). (#446)

## Breaking changes

The only breaking change is to a very low-level constructor of `WrenCore.Model`.
Technically, this was exported and thus the constructor was public.
Going forward, everything about `Model` is now documented as being internal, apart from the type itself (but not its type parameters).

# 0.2.8

Prevent `@batch` from vectorising loops where iterations were not provably independent. (#433, #435)

# 0.2.7

Add a `force=true` test to the `@batch` macro to make it easier to test that statements are actually being batched. (#399)

Add a type-stable constructor `SomeQuantities{syms}()` (previously only `SomeQuantities(syms)` was available, but this was type-unstable). (#381)

# 0.2.6

Implement LDA PosteriorDB models. (#405)

# 0.2.5

Implement radon PosteriorDB models. (#193, #197)

# 0.2.4

Changed the way that model evaluation functions are cached in order to make Wren models usable in Pluto notebooks. (#366, #393)

# 0.2.3

Fixed a bug where `@batch`ed `for` loops would evaluate to the last batched statement, rather than `nothing` as normal `for` loops do. (#365, #391)

# 0.2.2

Compat bump for DocStringExtensions@0.10.

# 0.2.1

Compat bump for DensityInterface@1.

# 0.2.0

## Breaking changes

### Benchmarking interface

`benchmark_model` and `@bmodel` by default now only benchmark `lp` and `lp_and_grad`.
To also benchmark `parameters` and `logjoint`, pass the keyword argument `extras=true`. (#373)

The `verbose` keyword argument, which used to print the benchmark result, has been removed.
If you want to print it, you should now use `display(benchmark_model(...))` or `display(@bmodel ...)`.
This mimics the behaviour of e.g. Chairmarks' `@be` macro. (#373)

`@bmodel` now accepts the `seconds` and `extras` keyword arguments, which are passed on to `benchmark_model`, e.g. `@bmodel model adtype seconds=5` to use 5 seconds for benchmarking. (#373)

# 0.1.1

Convert conditioned values in models using `Reactant.to_rarray` (just like model arguments).
This avoids unexpectedly slow code paths where Reactant would iterate over each element of a conditioned value one by one. (#371)

Fixed a bug where `@addloglikelihood` nodes evaluated to a `WrenCore.AccumulatorTuple`, which caused internal details to leak through to the user.
They now evaluate to `nothing`. (#372)

# 0.1.0

Initial release.
