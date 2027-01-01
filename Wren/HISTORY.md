# 0.4.0

Compatibility bump for WrenCore 0.4.
All breaking changes below are due to changes in WrenCore.

## Breaking changes

The constructor for `VecModel` has been changed.
Please see the `VecModel` docstring for full details of the new API, but in particular, you will need to replace the following calls:

  - `VecModel(model)` - unchanged
  - `VecModel(model, adtype::AutoReactant)` -> `VecModel(model; lp=WithReactant(), lp_and_grad=AutoReactant(...))`
  - `VecModel(model, adtype::AbstractADType)` -> `VecModel(model; lp_and_grad=AutoBackend(...))`

This change disentangles the way in which `lp` and `lp_and_grad` are prepared, which in turn paves the way for preparing other targets such as batched log-densities. (#480, #498)

`reduce_copies` is now internal and is no longer exported. (#482, #485)

# 0.3.3

Documentation updates only.

# 0.3.2

Documentation updates only.

# 0.3.1

Allow globally setting the progress backend by passing an `AbstractBackend` or a tuple thereof to `set_progress_backend!`.

The default varies depending on the environment Julia is running in.

  - Pluto and VSCode `ProgressLoggingBackend`
  - IJulia and non-terminal stdout `PlainTextBackend`
  - otherwise `TermBackend`.

Use `reset_progress_backend!()` to reset progress displays to the default, and `disable_progress_backend!()` to disable progress displays for this session.

# 0.3.0

Compatibility bump for WrenCore 0.3, which greatly improves support for Reactant; please see [the WrenCore changelog](https://github.com/JuliaBayes/Wren.jl/blob/main/WrenCore/HISTORY.md) for more information.

## Breaking changes

The only breaking change is to the low-level constructor of `WrenCore.Model`, which is unlikely to have been used anywhere, but has been marked as a breaking change out of an abundance of caution.
This constructor is now marked as internal in future versions and should not be used directly.

# 0.2.3

Additionally report the number of the current warmup stage in progress displays for `nuts`. (#442)

# 0.2.2

Wren now re-exports `TermBackend`, `ProgressLoggingBackend`, and `PlainTextBackend` from MCMCProgress.jl. (#328)

Wren now imports ProgressLogging and TerminalLoggers so that users can choose `ProgressLoggingBackend()` for MCMC progress bars without having to load the packages themselves. (#328)

Progress statements during MCMC sampling (e.g. 'Sampling...') are now printed to stderr instead of stdout. (#328)

# 0.2.1

Docs improvements only.

# 0.2.0

Compat bump for WrenCore 0.2.

## Breaking changes

### Benchmarking interface (via WrenCore)

`benchmark_model` and `@bmodel` by default now only benchmark `lp` and `lp_and_grad`.
To also benchmark `parameters` and `logjoint`, pass the keyword argument `extras=true`. (#373)

The `verbose` keyword argument, which used to print the benchmark result, has been removed.
If you want to print it, you should now use `display(benchmark_model(...))` or `display(@bmodel ...)`.
This mimics the behaviour of e.g. Chairmarks' `@be` macro. (#373)

`@bmodel` now accepts the `seconds` and `extras` keyword arguments, which are passed on to `benchmark_model`, e.g. `@bmodel model adtype seconds=5` to use 5 seconds for benchmarking. (#373)

# 0.1.0

Initial release.
