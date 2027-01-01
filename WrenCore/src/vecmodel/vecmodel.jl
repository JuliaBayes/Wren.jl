using ADTypes: NoAutoDiff, AutoReactant # DI doesn't export
using EnzymeCore: Reverse

const AUTO_RUNTIME_ACTIVITY = Ref{Union{Nothing,Bool}}(true)

"""
    DEFAULT_AD

Alias for `AutoEnzyme(; mode=Reverse)`, i.e., reverse-mode Enzyme.
"""
const DEFAULT_AD = DI.AutoEnzyme(; mode=Reverse)

"""
    REACTANT_AD

Alias for `AutoReactant(AutoEnzyme(; mode=Reverse))`, i.e., reverse-mode gradients computed
with Reactant (and the MLIR version of Enzyme wrapped in it).
"""
const REACTANT_AD = AutoReactant(DEFAULT_AD)


"""
    WrenCore.set_auto_runtime_activity!(val::Union{Bool,Nothing})

Set Wren's automatic runtime activity behaviour.

When using Enzyme as the AD backend, depending on how the model is constructed, it may be
necessary to enable runtime activity. This can often allow more expressive models to be
differentiated, but comes at a performance cost.

Wren recommends using reverse-mode Enzyme, i.e., `AutoEnzyme(; mode=Reverse)` as the AD
backend, which does not enable runtime activity. **By default, Wren will automatically
enable runtime activity if Enzyme requires it.**

If you would rather have Wren raise an error, set

```julia
WrenCore.set_auto_runtime_activity!(false)
```

Or if you want an info message instead of an error, set

```julia
WrenCore.set_auto_runtime_activity!(nothing)
```

To restore the default behaviour (silently enabling runtime activity), set

```julia
WrenCore.set_auto_runtime_activity!(true)
```
"""
function set_auto_runtime_activity!(val::Union{Bool,Nothing})
    AUTO_RUNTIME_ACTIVITY[] = val
    return nothing
end

# Run the model once to collect everything needed to vectorise it: the latent values, plus
# the sampling sites that were hit exactly once (which provide the fast-path lookup).
function _prepare_vecmodel_info(
    model::Model,
    source::AbstractLatentSource,
    parameter_space::AbstractParameterSpace,
)
    accs = AccumulatorTuple(VectorisedParamsAccumulator(), SitenameCountAccumulator())
    _, accs = evaluate(model, source, parameter_space, accs, EvalContext{false}())
    vecvals = _vectorised_values(accs)
    sca = getacc(accs, Val{SITENAMECOUNT_ACCNAME}())

    # TODO(penelopeysm): This might be slower than necessary due to boxing of the
    # closed-over variables. It might be worth checking if a struct is better. However,
    # since this is only done once at VecModel construction time, it's not a huge deal.
    params = Union{}[]
    offset = 1
    varname_to_rat = VarNames.map_pairs!!(vecvals) do (vn, tval)
        value = get_internal_value(tval)
        value isa AbstractVector || throw(
            ArgumentError(
                "Expected a vector value for variable `$vn`, but got $(typeof(value)).",
            ),
        )
        range = offset:(offset+length(value)-1)
        params = vcat(params, value)
        offset = last(range) + 1
        RangeAndTransform(range, get_transform(tval))
    end
    vecinfo = VecInfo(sca, varname_to_rat)

    return vecinfo, params
end

@kwdef struct VecModel{
    M<:Model,
    F,
    PS<:AbstractParameterSpace,
    VI<:VecInfo,
    AC<:AccumulatorTuple,
    X<:AbstractVector,
    LP,
    LPG,
}
    "The underlying model. Do not assume that `vm.model` is the same as the original model
    from which the `VecModel` was constructed, as certain optimisations may have been
    applied (e.g. copy elision for Enzyme)."
    model::M
    "A function from `AccumulatorTuple` to a single real-valued output, most often
    [`logjoint_transformed`](@ref). This defines the meaning of 'log-density' or
    'log-probability' for this `VecModel`."
    lp_function::F
    "The space in which the model was evaluated. This is usually
    [`UnconstrainedSpace`](@ref)."
    parameter_space::PS
    "Information about how latent variables are laid out in the vectorised representation."
    vecinfo::VI
    "The accumulators used for evaluation of the model."
    accs::AC
    "The length of the vectorised representation of latent variables."
    dimension::Int
    "A representative vector of latent variables in the vectorised representation."
    sample::X
    "A struct that controls how [`lp`](@ref) is evaluated."
    lp_prep::LP
    "A struct that controls how [`lp_and_grad`](@ref) is evaluated."
    lp_and_grad_prep::LPG
end

const DEFAULT_ACCS = AccumulatorTuple(
    LogPriorAccumulator(),
    LogJacobianAccumulator(),
    LogLikelihoodAccumulator(),
)

"""
    WithReactant(; batch_size=nothing)

Marker to indicate that a function should be compiled with Reactant.

For `lp`, `batch_size` should always be `nothing`.

For `batched_lp`, `batch_size` should be an integer indicating the number of samples to
process in a batch. Note that this number is fixed for a given `VecModel`; if you need to
compile with different batch sizes, you will need to create a new `VecModel` for each batch
size.
"""
@kwdef struct WithReactant{T}
    batch_size::T=nothing
end


"""
    VecModel(
        model::Model;
        lp_function=logjoint_transformed,
        latent_source::AbstractLatentSource=FromPrior(),
        parameter_space::AbstractParameterSpace=UnconstrainedSpace(),
        accs::AccumulatorTuple=DEFAULT_ACCS,
        reduce_copies::Bool=true,
        lp::Union{Nothing,WithReactant{Nothing}}=nothing,
        lp_and_grad::Union{Nothing,DI.AbstractADType}=nothing,
    )

A wrapper around a `Model` that provides a vectorised interface to log-densities and
gradients. Conceptually, a `VecModel` associates a model with a mapping between a flattened
vector of parameters (which may often be in unconstrained space), and the `VarNamedTuple` of
latent variables that the vector represents.

## Preparation targets

The following functions allow you to calculate the log-density of the model, and/or its
gradients, at a given vector of latent variables.

- [`lp`](@ref)
- [`lp_and_grad`](@ref)
- [`lp_and_grad!`](@ref)

However, the exact behaviour of these will depend on the `lp` and `lp_and_grad` arguments
passed to the `VecModel` constructor.

The default argument for `lp` is `nothing`, which simply calculates a plain log-density by
evaluating the model. However, you can also pass `lp=WithReactant()` to compile the
log-density using Reactant.jl.

For `lp_and_grad`, this can either be `nothing` (in which case gradients are not available;
trying to call `lp_and_grad` will throw an error), or an `AbstractADType` in order to use
automatic differentiation. Wren's default AD backend is reverse-mode Enzyme, which you can
access with [`DEFAULT_AD`](@ref). To use Reactant.jl for AD, you can pass
[`REACTANT_AD`](@ref) instead.

Note that each of these targets are prepared independently; thus, the value passed to
`lp_and_grad` does not affect the behaviour of `lp`.

We expect more preparation targets to be added in the future.

## Other arguments

The `parameter_space` argument controls whether the vectorised parameters are interpreted in
unconstrained space (the default), or in the original model space. Most users will want the
unconstrained space as that is better for many inference processes; however, you can pass
`parameter_space=OriginalSpace()` if you want the opposite behaviour.

To vectorise a model and perform any preparation for the log-density targets, Wren must
obtain a single sample of the latent variables. This is done by evaluating the model once,
at the given `latent_source`. You can pass a specific set of variables if you want to
control exactly how preparation occurs.

However, note that the choice of sample may affect the behaviour of e.g. compiled tapes. For
example, if you have

```julia
@wren function f()
    x ~ Normal()
    if x > 0
        y ~ Normal(5.0)
    else
        y ~ Normal(-5.0)
    end
end
```

then when using compiled ReverseDiff (i.e., `lp_and_grad=AutoReverseDiff(; compile=true)`),
AD preparation will only compile the branch that the sample falls into (depending on its
value of `x`). This can lead to errors if you later evaluate the model at a different
branch. (If you have such a model, you should probably use a different AD backend.)

Similar issues can happen with Reactant: in such cases you should use `@trace if` to make
Reactant 'aware' of your control flow.

The `lp_function` argument should be a function that takes an `AccumulatorTuple` and returns
a single real-valued output. This is used to define the meaning of 'log-density'. For
example, if `lp_function` is `loglikelihood`, then the `VecModel` will return the
log-likelihood of the model and its gradient, rather than the log-joint. We plan in the
future to generalise this so that a `VecModel` can define multiple log-density targets, but
for now you can only have one.

The `accs` argument allows you to control exactly which accumulators are used for evaluating
the log-densities and gradients. Most of the time you will need to use all three
log-probability accumulators (i.e. prior, likelihood, and Jacobian), but if `lp_function`
only reads from a subset of these you can pass a custom `AccumulatorTuple` to avoid
unnecessary computation.

`reduce_copies` controls whether Wren performs [copy elision](@ref enzyme-copyargs) when
preparing AD with Enzyme. You should _not_ need to change this; the interested reader is
referred to the documentation.

## Thread safety

Note that a `VecModel` may contain mutable state (this includes both model arguments as well
as [AD preparation objects from
DifferentiationInterface.jl](https://juliadiff.org/DifferentiationInterface.jl/DifferentiationInterface/stable/faq/limitations/#Multithreading)).
Thus, using the same `VecModel` instance across different threads is generally unsafe. To
use a `VecModel` in a multi-threaded context (e.g. parallelised MCMC sampling), you should
create one copy per thread using `deepcopy(vm)`.
"""
function VecModel(
    model::Model;
    lp_function=logjoint_transformed,
    latent_source::AbstractLatentSource=FromPrior(),
    parameter_space::AbstractParameterSpace=UnconstrainedSpace(),
    accs::AccumulatorTuple=DEFAULT_ACCS,
    reduce_copies::Bool=true,
    lp::Union{Nothing,WithReactant{Nothing}}=nothing,
    lp_and_grad::Union{Nothing,DI.AbstractADType}=nothing,
)
    vecinfo, sample = _prepare_vecmodel_info(model, latent_source, parameter_space)
    return VecModel(;
        model=model,
        lp_function=lp_function,
        parameter_space=parameter_space,
        vecinfo=vecinfo,
        accs=accs,
        dimension=length(sample),
        sample=sample,
        lp_prep=prep_lp(model, lp, sample, lp_function, parameter_space, vecinfo, accs),
        lp_and_grad_prep=prep_lp_and_grad(
            model,
            lp_and_grad,
            reduce_copies,
            sample,
            lp_function,
            parameter_space,
            vecinfo,
            accs,
        ),
    )
end

function Base.show(io::IO, ::MIME"text/plain", vm::VecModel)
    printstyled(io, "VecModel ", vm.model.name; bold=true)
    println(io)
    entries = Any[
        "lp_and_grad"=>lp_and_grad_adtype(vm.lp_and_grad_prep),
        "dimension"=>vm.dimension,
        "parameter space"=>vm.parameter_space,
        "model"=>vm.model,
    ]
    for (i, (label, value)) in enumerate(entries)
        last = i == length(entries)
        connector = last ? "└─ " : "├─ "
        child_prefix = last ? "   " : "│  "
        print(io, connector)
        if label == "model"
            show(
                IOContext(io, :max_wren_exprs => 10, :tree_prefix => child_prefix),
                MIME"text/plain"(),
                value,
            )
        else
            printstyled(io, label; bold=true)
            print(io, " => ")
            show(io, value)
        end
        last || println(io)
    end
    return nothing
end

"""
    lp(vm::VecModel, x::AbstractVector)

Calculate the log-density of the model at a given vector of latent variables `x`.

!!! note "Do not mutate latent variables that have already been sampled"

    When evaluating functions like `lp(vecmodel, params)`, if the model mutates latent
    variables that have already been sampled, it may also mutate `params`. This can lead to
    inconsistent results when evaluating the model multiple times with the same `params`.
    For example, the following model is not supported:

    ```julia
    @wren function f()
        x ~ MvNormalScale(args)
        x[1] += 1.0
    end
    ```
"""
function lp(vm::VecModel, x::AbstractVector)
    return impl_lp(
        x,
        vm.lp_prep,
        vm.model,
        vm.lp_function,
        vm.parameter_space,
        vm.vecinfo,
        vm.accs,
    )
end

"""
    lp_and_grad(vm::VecModel, x::AbstractVector)

Calculate the log-density of the model, and its gradient, at a given vector of latent
variables `x`. Returns a tuple `(lp, grad)`.

The note in [`lp`](@ref) about mutating latent variables applies here as well.
"""
function lp_and_grad(vm::VecModel, x::AbstractVector)
    # This conversion is generally needed to stop DI or Reactant complaining if e.g. a view
    # is passed in when the AD prep was done with a Vector. Since it's approximately
    # backend-independent, we can put it here instead of inside `impl_lp_and_grad`.
    x = convert(typeof(vm.sample), x)
    return impl_lp_and_grad(
        x,
        vm.lp_and_grad_prep,
        vm.model,
        vm.lp_function,
        vm.parameter_space,
        vm.vecinfo,
        vm.accs,
    )
end

"""
    lp_and_grad!(grad::AbstractVector, vm::VecModel, x::AbstractVector)

Calculate the log-density of the model, and its gradient, at a given vector of latent
variables `x`, writing the gradient into `grad`. Returns a tuple `(lp, grad)`.

The note in [`lp`](@ref) about mutating latent variables applies here as well.
"""
function lp_and_grad!(grad::AbstractVector, vm::VecModel, x::AbstractVector)
    # See `lp_and_grad` for why this is needed.
    x = convert(typeof(vm.sample), x)
    return impl_lp_and_grad!(
        grad,
        x,
        vm.lp_and_grad_prep,
        vm.model,
        vm.lp_function,
        vm.parameter_space,
        vm.vecinfo,
        vm.accs,
    )
end

"""
    vector_parameters(vecmodel::VecModel)::AbstractVector
    vector_parameters(vecmodel::VecModel, latents)::AbstractVector

Obtain the model's parameters from `latents` and return them as a vector compatible with
`vecmodel`. If no latent values are provided, they are drawn from the prior distribution.

The vector is in the parameter space of `vecmodel` (usually unconstrained), not in original
space; `parameters(vecmodel, v)` converts it back.

`latents` is converted to a latent source with [`to_latent_source`](@ref), so it can also
be an `AbstractRNG` (to draw from the prior) or a `VarNamedTuple` of values.
"""
function vector_parameters(vecmodel::VecModel, latent_source::AbstractLatentSource)
    return impl_vector_parameters(
        vecmodel.model,
        latent_source,
        vecmodel.parameter_space,
        vecmodel.vecinfo,
        vecmodel.sample,
    )
end
function vector_parameters(vecmodel::VecModel, latents)
    return vector_parameters(vecmodel, to_latent_source(latents))
end
vector_parameters(vecmodel::VecModel) = vector_parameters(vecmodel, FromPrior())

# This is separate from `vector_parameters` so that it can be used before the `VecModel` has
# been constructed. `sample` is only used for its type and length.
function impl_vector_parameters(
    model::Model,
    latent_source::AbstractLatentSource,
    parameter_space::AbstractParameterSpace,
    vecinfo::VecInfo,
    sample::AbstractVector,
)
    accs = AccumulatorTuple(VecSampleAccumulator(similar(sample), vecinfo))
    _, accs = evaluate(model, latent_source, parameter_space, accs, EvalContext{false}())
    return vector_parameters(accs)
end
