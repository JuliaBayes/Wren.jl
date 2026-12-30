using Chairmarks: Chairmarks
using LinearAlgebra: norm
using Random: Xoshiro

"""
    AbstractADCorrectnessTestSetting

Different ways to check the correctness of an AD backend in [`test_ad`](@ref).
"""
abstract type AbstractADCorrectnessTestSetting end

"""
    WithBackend(adtype=AutoForwardDiff())

Check correctness against the log density and gradient produced by another AD backend.
"""
struct WithBackend{A<:DI.AbstractADType} <: AbstractADCorrectnessTestSetting
    adtype::A
end
WithBackend() = WithBackend(DI.AutoForwardDiff())

"""
    WithExpectedResult(lp, grad)

Check correctness against a known log density and gradient. Either can be left as `nothing`
to skip testing.
"""
struct WithExpectedResult{V<:Union{Number,Nothing},G<:Union{AbstractVector,Nothing}} <:
       AbstractADCorrectnessTestSetting
    lp::V
    grad::G
end

# An expected value of `nothing` means that the check is skipped.
_check_passed(::Nothing, actual, atol, rtol) = true
_check_passed(expected, actual, atol, rtol) = isapprox(expected, actual; atol, rtol)

"""
    ADIncorrectException

Exception thrown when an AD backend returns an incorrect log-density or gradient.
"""
struct ADIncorrectException{VE,VA,GE,GA,T<:Real} <: Exception
    lp_expected::VE
    lp_actual::VA
    grad_expected::GE
    grad_actual::GA
    atol::T
    rtol::T
end
function Base.showerror(io::IO, exception::ADIncorrectException)
    lp_passed = _check_passed(
        exception.lp_expected,
        exception.lp_actual,
        exception.atol,
        exception.rtol,
    )
    grad_passed = _check_passed(
        exception.grad_expected,
        exception.grad_actual,
        exception.atol,
        exception.rtol,
    )
    failed = if !lp_passed && !grad_passed
        "lp and gradient"
    elseif !lp_passed
        "lp"
    else
        "gradient"
    end

    msg = """
    ADIncorrectException: incorrect $failed
      ├ atol     : $(exception.atol)
      ├ rtol     : $(exception.rtol)
      ├ expected : $((exception.lp_expected, exception.grad_expected))
      └ actual   : $((exception.lp_actual, exception.grad_actual))
    """
    print(io, msg)
    if !lp_passed
        min_atol = abs(exception.lp_expected - exception.lp_actual)
        min_rtol = min_atol / max(abs(exception.lp_expected), abs(exception.lp_actual))
        s = """
          lp check would have passed with:
               atol ≥ $min_atol
            or rtol ≥ $min_rtol
        """
        println(io)
        print(io, s)
    end
    if !grad_passed
        diff_norm = norm(exception.grad_expected - exception.grad_actual)
        max_norm = max(norm(exception.grad_expected), norm(exception.grad_actual))
        s = """
          Gradient check would have passed with:
               atol ≥ $diff_norm
            or rtol ≥ $(diff_norm / max_norm)
        """
        println(io)
        print(io, s)
    end
    return nothing
end

# Prints `title` followed by `lines` as a tree.
function _print_tree(io::IO, title::String, lines::Vector{Pair{String,String}})
    println(io, title)
    width = maximum(length(key) for (key, _) in lines)
    for (i, (key, val)) in enumerate(lines)
        connector = i == length(lines) ? "└" : "├"
        padded_key = rpad(key, width)
        if i == length(lines)
            print(io, "  $connector $padded_key: $val")
        else
            println(io, "  $connector $padded_key: $val")
        end
    end
    return nothing
end

# Lines describing the model and vectorised model, shared by both result types.
function _model_lines(vecmodel::VecModel)
    return Pair{String,String}[
        "model"=>string(vecmodel.model.name),
        "n_params"=>string(length(vecmodel.sample)),
    ]
end

"""
    ADTestResult

The correctness results returned by [`test_ad`](@ref).

$(TYPEDFIELDS)
"""
struct ADTestResult{M<:VecModel,VE,GE,VA,GA,T<:Real}
    "The vectorised model that was tested. The parameters used are in `vecmodel.sample`."
    vecmodel::M
    "The expected log-density value, or `nothing` if it was not checked."
    lp_expected::VE
    "The expected gradient of the log-density, or `nothing` if it was not checked."
    grad_expected::GE
    "The actual log-density value returned by the AD backend."
    lp_actual::VA
    "The actual gradient of the log-density returned by the AD backend."
    grad_actual::GA
    "The absolute tolerance used for correctness checking."
    atol::T
    "The relative tolerance used for correctness checking."
    rtol::T
end

function Base.show(io::IO, ::MIME"text/plain", result::ADTestResult)
    lines = _model_lines(result.vecmodel)
    # `test_ad` only calls `lp_and_grad`, so there is only one backend to show.
    adtype = lp_and_grad_adtype(result.vecmodel.lp_and_grad_prep)
    push!(lines, "backend" => string(adtype))
    push!(lines, "correctness" => "passed")
    _print_tree(io, "ADTestResult", lines)
    return nothing
end

"""
    test_ad(
        model::Model,
        adtype::DI.AbstractADType;
        reference::AbstractADCorrectnessTestSetting=WithBackend(),
        atol::Real=100 * eps(),
        rtol::Real=sqrt(eps()),
        lp_function=logjoint_transformed,
        latent_source::AbstractLatentSource=FromPrior(),
        parameter_space::AbstractParameterSpace=UnconstrainedSpace(),
        verbose::Bool=(!isinteractive()),
    ) -> ADTestResult

Check that the log-density and gradient computed by `adtype` on `model` are correct, and
throw an [`ADIncorrectException`](@ref) if not.

Note that the corresponding backend package for `adtype` must be loaded first.

`reference` determines what the results are compared against: either another backend
([`WithBackend`](@ref)) or known values ([`WithExpectedResult`](@ref)).

The `lp_function`, `latent_source`, and `parameter_space` keywords are forwarded to
[`VecModel`](@ref), and have the same defaults.
"""
function test_ad(
    model::Model,
    adtype::DI.AbstractADType;
    reference::AbstractADCorrectnessTestSetting=WithBackend(),
    atol::Real=100 * eps(),
    rtol::Real=sqrt(eps()),
    lp_function=logjoint_transformed,
    latent_source::AbstractLatentSource=FromPrior(),
    parameter_space::AbstractParameterSpace=UnconstrainedSpace(),
    verbose::Bool=(!isinteractive()),
)
    if reference isa WithBackend && adtype == reference.adtype
        @warn "Testing correctness of $adtype against itself — results will always pass. " *
              "Use a different reference backend or WithExpectedResult."
    end
    atol, rtol = promote(atol, rtol)

    vecmodel =
        VecModel(model; lp_and_grad=adtype, latent_source, lp_function, parameter_space)
    params = vecmodel.sample

    lp_actual, grad_actual = lp_and_grad(vecmodel, params)
    # standardise the array type returned. DI is agnostic towards this.
    # https://github.com/JuliaDiff/DifferentiationInterface.jl/issues/754
    grad_actual = collect(grad_actual)

    lp_expected, grad_expected = if reference isa WithExpectedResult
        reference.lp, reference.grad === nothing ? nothing : collect(reference.grad)
    else
        # Reuse the vecinfo and sample, so that both are evaluated at the same point.
        ref_vecmodel = VecModel(;
            model=vecmodel.model,
            lp_function=vecmodel.lp_function,
            parameter_space=vecmodel.parameter_space,
            vecinfo=vecmodel.vecinfo,
            accs=vecmodel.accs,
            dimension=vecmodel.dimension,
            sample=vecmodel.sample,
            # The expected lp is computed without any backend. This usually doesn't really
            # need to be tested, except for Reactant where the computation graph is different.
            lp_prep=nothing,
            lp_and_grad_prep=prep_lp_and_grad(
                vecmodel.model,
                reference.adtype,
                true, # reduce_copies
                vecmodel.sample,
                vecmodel.lp_function,
                vecmodel.parameter_space,
                vecmodel.vecinfo,
                vecmodel.accs,
            ),
        )
        _, grad = lp_and_grad(ref_vecmodel, params)
        lp(ref_vecmodel, params), collect(grad)
    end

    lp_passed = _check_passed(lp_expected, lp_actual, atol, rtol)
    grad_passed = _check_passed(grad_expected, grad_actual, atol, rtol)
    if !lp_passed || !grad_passed
        throw(
            ADIncorrectException(
                lp_expected,
                lp_actual,
                grad_expected,
                grad_actual,
                atol,
                rtol,
            ),
        )
    end

    result = ADTestResult(
        vecmodel,
        lp_expected,
        grad_expected,
        lp_actual,
        grad_actual,
        atol,
        rtol,
    )
    if verbose
        show(stdout, MIME"text/plain"(), result)
        println()
    end
    return result
end

"""
    BenchmarkResult

The benchmark results returned by [`benchmark_model`](@ref) and [`@bmodel`](@ref). Each
benchmark is the fastest `Chairmarks.Sample` for the function it is named after.

$(TYPEDFIELDS)
"""
struct BenchmarkResult{M<:VecModel}
    "The vectorised model that was benchmarked. The parameters used are in `vecmodel.sample`."
    vecmodel::M
    "Benchmark for drawing a sample from the model with [`parameters`](@ref), or `nothing` if `extras=false`."
    parameters_bench::Union{Nothing,Chairmarks.Sample}
    "Benchmark for evaluating the log-joint density with [`logjoint`](@ref), or `nothing` if `extras=false`."
    logjoint_bench::Union{Nothing,Chairmarks.Sample}
    "Benchmark for evaluating the vectorised log-density with [`lp`](@ref)."
    lp_bench::Chairmarks.Sample
    "Benchmark for [`lp_and_grad`](@ref), or `nothing` if no AD backend was given."
    lp_and_grad_bench::Union{Nothing,Chairmarks.Sample}
end

_show_sample(s::Chairmarks.Sample) = sprint(show, MIME"text/plain"(), s)

# Benchmarks `f()` for roughly `seconds` and returns the fastest sample. The fastest sample
# is the one least affected by other things running on the machine, so it varies less
# between runs than the median. The garbage collector handling follows DynamicPPL's `run_ad`
# (which in turn follows Mooncake's benchmarks).
function _min_bench(f, seconds::Real)
    f() # warmup
    GC.gc(true)
    # Incremental collection after every sample.
    return minimum(Chairmarks.benchmark(nothing, f, _ -> GC.gc(false); seconds))
end

function Base.show(io::IO, ::MIME"text/plain", result::BenchmarkResult)
    lines = _model_lines(result.vecmodel)
    push!(lines, "lp_backend" => string(lp_backend(result.vecmodel.lp_prep)))
    if result.lp_and_grad_bench !== nothing
        adtype = lp_and_grad_adtype(result.vecmodel.lp_and_grad_prep)
        push!(lines, "lp_and_grad_backend" => string(adtype))
    end
    if result.parameters_bench !== nothing
        push!(lines, "parameters" => _show_sample(result.parameters_bench))
    end
    if result.logjoint_bench !== nothing
        push!(lines, "logjoint" => _show_sample(result.logjoint_bench))
    end
    push!(lines, "lp" => _show_sample(result.lp_bench))
    if result.lp_and_grad_bench !== nothing
        push!(lines, "lp_and_grad" => _show_sample(result.lp_and_grad_bench))
        ratio = result.lp_and_grad_bench.time / result.lp_bench.time
        push!(lines, "grad / lp" => string(round(ratio; sigdigits=4)))
    end
    _print_tree(io, "BenchmarkResult", lines)
    return nothing
end

"""
    benchmark_model(
        model::Model;
        lp::Union{Nothing,WithReactant{Nothing}}=nothing,
        lp_and_grad::Union{Nothing,DI.AbstractADType}=nothing,
        lp_function=logjoint_transformed,
        latent_source::AbstractLatentSource=FromPrior(Xoshiro(468)),
        parameter_space::AbstractParameterSpace=UnconstrainedSpace(),
        seconds::Real=1,
        extras::Bool=false,
    ) -> BenchmarkResult

Benchmark a model. By default this benchmarks:

- [`lp`](@ref) (log-density of the vectorised model, optionally compiled with Reactant if
  `lp` is given);
- if `lp_and_grad` is given, [`lp_and_grad`](@ref) (log-density and its gradient).

If `extras=true`, it also benchmarks [`parameters`](@ref) (sampling from the prior) and
[`logjoint`](@ref) (log-joint density evaluation without vectorisation).

Note that compiling log-densities or gradients with an external package (e.g. AD backends or
Reactant) require the corresponding backend package to be loaded first.

The `lp_function`, `latent_source`, and `parameter_space` keywords are forwarded to
[`VecModel`](@ref). `lp_function` and `parameter_space` have the same defaults as for
`VecModel`. `latent_source` instead defaults to drawing from the prior with a fixed seed, so
that every call benchmarks at the same parameters. (The time taken can depend on the
parameter values, so random parameters make results vary between calls.)

`seconds` is the approximate time spent on each of the benchmarks.

See also [`@bmodel`](@ref).
"""
function benchmark_model(
    model::Model;
    lp::Union{Nothing,WithReactant{Nothing}}=nothing,
    lp_and_grad::Union{Nothing,DI.AbstractADType}=nothing,
    lp_function=logjoint_transformed,
    latent_source::AbstractLatentSource=FromPrior(Xoshiro(468)),
    parameter_space::AbstractParameterSpace=UnconstrainedSpace(),
    seconds::Real=1,
    extras::Bool=false,
)
    vnt_params = parameters(model, latent_source)
    vecmodel = VecModel(
        model;
        lp,
        lp_and_grad,
        latent_source=FromValues(vnt_params),
        lp_function,
        parameter_space,
    )
    params = vecmodel.sample

    # Model level (optional)
    parameters_bench, logjoint_bench = if extras
        rng = Xoshiro(468) # avoid mutating global RNG
        (
            _min_bench(() -> parameters(model, rng), seconds),
            _min_bench(() -> logjoint(model, vnt_params), seconds),
        )
    else
        nothing, nothing
    end

    # VecModel level. The functions need to be qualified as the keyword arguments have the
    # same names.
    lp_bench = _min_bench(() -> WrenCore.lp(vecmodel, params), seconds)
    lp_and_grad_bench = if lp_and_grad === nothing
        nothing
    else
        _min_bench(() -> WrenCore.lp_and_grad(vecmodel, params), seconds)
    end

    return BenchmarkResult(
        vecmodel,
        parameters_bench,
        logjoint_bench,
        lp_bench,
        lp_and_grad_bench,
    )
end

"""
    @bmodel model [lp=nothing] [lp_and_grad=nothing] [seconds=1] [extras=false]
    @bmodel model lp_and_grad
    @bmodel model

Benchmark a model. This is shorthand for [`benchmark_model`](@ref); usage is best
illustrated by examples.

```julia
# Benchmark the vectorised log-density of a model (i.e., `WrenCore.lp`)
@bmodel model
```

```julia
# Additionally benchmark the gradient with `adtype`.
#
# Note that `@bmodel model adtype` is shorthand for `@bmodel model lp=nothing
# lp_and_grad=adtype`, which we'll see soon.
@bmodel model adtype
```

```julia
# Compile the log-density and gradient separately using the specified backends. In this case
# this compiles both the log-density and gradient with Reactant.
@bmodel model lp=WithReactant() lp_and_grad=REACTANT_AD
```

For other keyword arguments e.g. controlling the exact point used for benchmarking, use
[`benchmark_model`](@ref) directly.
"""
macro bmodel(model, args...)
    positional = Any[]
    kwargs = Any[]
    for arg in args
        if Meta.isexpr(arg, :(=), 2) && arg.args[1] isa Symbol
            key = arg.args[1]
            key in (:lp, :lp_and_grad, :seconds, :extras) || throw(
                ArgumentError(
                    "@bmodel: unsupported keyword argument `$key`; only `lp`, `lp_and_grad`, `seconds`, and `extras` are accepted. For other keyword arguments, use `benchmark_model` directly.",
                ),
            )
            push!(kwargs, Expr(:kw, key, esc(arg.args[2])))
        else
            push!(positional, esc(arg))
        end
    end
    length(positional) <= 1 || throw(
        ArgumentError(
            "@bmodel: expected at most one positional argument (the AD type) after the model",
        ),
    )
    if !isempty(positional)
        isempty(kwargs) || throw(
            ArgumentError(
                "@bmodel: keyword arguments can't be combined with a positional AD type; use `lp_and_grad=adtype` instead",
            ),
        )
        push!(kwargs, Expr(:kw, :lp_and_grad, only(positional)))
    end
    return Expr(:call, :benchmark_model, Expr(:parameters, kwargs...), esc(model))
end
