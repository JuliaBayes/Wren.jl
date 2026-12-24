@inline _model_evaluation_fn(model::Model) = model.evaluation_fn

"""
    evaluate(model, latent_source, parameter_space, accs, ctx[, conditioned])

Evaluate `model` in three stages for every latent variable:

1. `latent_source` supplies a [`TransformedValue`](@ref).
2. `parameter_space` determines the model-space value, target representation, and
   forward log-Jacobian.
3. `accs` accumulate the resulting information.

All three components are required. Higher-level interfaces may choose defaults, but this
method keeps the evaluation pipeline explicit.

`ctx` is an [`EvalContext`](@ref), which says whether to make the copies of model arguments
that Enzyme needs. Unless the model is being differentiated with Enzyme, this should be
`EvalContext{false}()`.

`conditioned` defaults to `conditioned(model)`. A parent model passes other values when it
evaluates a submodel.
"""
@inline function evaluate(
    model::Model,
    latent_source::AbstractLatentSource,
    parameter_space::AbstractParameterSpace,
    accs::AccumulatorTuple,
    ctx::EvalContext,
    conditioned::Union{Nothing,NamedTuple}=nothing,
)
    # A parent can supply observations directly, bypassing condition. Keep
    # the child's current argument storage when selecting its evaluation code.
    if conditioned === nothing
        conditioned = model.conditioned
    else
        model = _with_conditioning(model, conditioned; scoped=true)
    end
    # NOTE: Do NOT replace this with `model.evaluation_fn(...)` because we specifically
    # overload _model_evaluation_fn under Reactant. See the comment in the extension.
    return _model_evaluation_fn(model)(
        latent_source,
        parameter_space,
        accs,
        model.args,
        conditioned,
        model.enzyme_copy_argnames,
        ctx,
    )
end

"""
    ModelResult

A struct containing the parameters, tracked quantities, return value, log-prior, and
log-likelihood of a model evaluation.

You can access these fields with [`parameters`](@ref), [`tracked_quantities`](@ref),
[`return_value`](@ref), [`logprior`](@ref), and [`loglikelihood`](@ref). The log-joint can
be obtained with [`logjoint`](@ref).
"""
struct ModelResult{V<:VarNamedTuple,G<:VarNamedTuple,R,LP<:Number,LL<:Number}
    parameters::V
    tracked_quantities::G
    return_value::R
    logprior::LP
    loglikelihood::LL
end

function Base.:(==)(a::ModelResult, b::ModelResult)
    fields = fieldnames(ModelResult)
    return mapreduce(x -> getfield(a, x) == getfield(b, x), &, fields)
end
function Base.isequal(a::ModelResult, b::ModelResult)
    fields = fieldnames(ModelResult)
    return all(x -> isequal(getfield(a, x), getfield(b, x)), fields)
end
function Base.hash(result::ModelResult, h::UInt)
    fields = ntuple(i -> getfield(result, i), fieldcount(ModelResult))
    return hash((ModelResult, fields), h)
end

function Base.show(io::IO, ::MIME"text/plain", result::ModelResult)
    println(io, "ModelResult")
    print(io, "├─ ")
    printstyled(io, "parameters"; color=:cyan)
    print(io, " => ")
    if isempty(result.parameters)
        print(io, "VarNamedTuple()")
    else
        vnt_pretty_print(io, result.parameters, "│  ", 0)
    end
    println(io)
    print(io, "├─ ")
    printstyled(io, "tracked_quantities"; color=:cyan)
    print(io, " => ")
    if isempty(result.tracked_quantities)
        print(io, "VarNamedTuple()")
    else
        vnt_pretty_print(io, result.tracked_quantities, "│  ", 0)
    end
    println(io)
    fields = (
        return_value=result.return_value,
        logprior=result.logprior,
        loglikelihood=result.loglikelihood,
    )
    for (i, (name, value)) in enumerate(pairs(fields))
        print(io, i == length(fields) ? "└─ " : "├─ ")
        printstyled(io, string(name); color=:cyan)
        print(io, " => ")
        show(io, value)
        i < length(fields) && println(io)
    end
    return nothing
end

"""
    simulate(model::Model; track=AllQuantities())
    simulate(model::Model, latents; track=AllQuantities())

Draw a sample from `model`, using the given latent source. If one is not provided,
draws from the prior distribution.

`latents` is converted to a latent source with [`to_latent_source`](@ref), so it can also
be an `AbstractRNG` (to draw from the prior) or a `VarNamedTuple` of values.

Returns the params, tracked quantities selected by `track`, return value, log-prior, and
log-likelihood of the model packaged in a [`ModelResult`](@ref).

By default, all tracked quantities will be included in the result. To include only one or a
selection of tracked quantities, pass a Symbol or a tuple of Symbols; to include none, pass
`track=false` or an empty tuple. If you are using `simulate` in a performance-sensitive loop,
you should instead pass one of [`AllQuantities`](@ref), [`SomeQuantities`](@ref), or
[`NoQuantities`](@ref).
"""
function simulate(model::Model, latents::AbstractLatentSource; track=AllQuantities())
    retval, accs = evaluate(
        model,
        latents,
        OriginalSpace(),
        AccumulatorTuple(
            ParamsAccumulator(),
            TrackedQuantityAccumulator(to_tq_spec(track)),
            LogPriorAccumulator(),
            LogLikelihoodAccumulator(),
        ),
        EvalContext{false}(),
    )
    return ModelResult(
        VarNames.parameters(accs),
        tracked_quantities(accs),
        retval,
        logprior(accs),
        loglikelihood(accs),
    )
end
function simulate(model::Model, latents; track=AllQuantities())
    return simulate(model, to_latent_source(latents); track)
end
simulate(model::Model; track=AllQuantities()) = simulate(model, FromPrior(); track)

"""
    simulate(vecmodel::VecModel, params::AbstractVector; track=AllQuantities())::ModelResult

Evaluate the model of `vecmodel` at the parameter vector `params`, which is in the parameter
space of `vecmodel`. The log-prior and log-likelihood in the result are in original space.

By default, all tracked quantities will be included in the result. To include only one or a
selection of tracked quantities, pass a Symbol or a tuple of Symbols; to include none, pass
`track=false` or an empty tuple. If you are using `simulate` in a performance-sensitive loop,
you should instead pass one of [`AllQuantities`](@ref), [`SomeQuantities`](@ref), or
[`NoQuantities`](@ref).
"""
function simulate(vecmodel::VecModel, params::AbstractVector; track=AllQuantities())
    _check_vecmodel_dimension(params, vecmodel)
    retval, accs = evaluate(
        vecmodel.model,
        FromVector(params, vecmodel.vecinfo),
        vecmodel.parameter_space,
        AccumulatorTuple(
            ParamsAccumulator(),
            TrackedQuantityAccumulator(to_tq_spec(track)),
            LogPriorAccumulator(),
            LogLikelihoodAccumulator(),
        ),
        EvalContext{false}(),
    )
    return ModelResult(
        VarNames.parameters(accs),
        tracked_quantities(accs),
        retval,
        logprior(accs),
        loglikelihood(accs),
    )
end

############################################################################################
# parameters
############################################################################################

"""
    parameters(result::ModelResult)::VarNamedTuple

Get the parameters from a [`ModelResult`](@ref).
"""
VarNames.parameters(result::ModelResult) = result.parameters

"""
    parameters(model::Model)::VarNamedTuple
    parameters(model::Model, latents)::VarNamedTuple

Obtain the model's parameters in original space, calculated with a given set of latent
values. If no latent values are provided, they are drawn from the prior distribution.

`latents` is converted to a latent source with [`to_latent_source`](@ref), so it can also
be an `AbstractRNG` (to draw from the prior) or a `VarNamedTuple` of values.

This is equivalent to `parameters(simulate(model))`, but is more efficient than
[`simulate`](@ref) because it does not compute the log-density terms.
"""
function VarNames.parameters(model::Model, latents::AbstractLatentSource)
    _, accs = evaluate(
        model,
        latents,
        OriginalSpace(),
        AccumulatorTuple(ParamsAccumulator()),
        EvalContext{false}(),
    )
    return VarNames.parameters(accs)
end
function VarNames.parameters(model::Model, latents)
    return VarNames.parameters(model, to_latent_source(latents))
end
VarNames.parameters(model::Model) = VarNames.parameters(model, FromPrior())

function _check_vecmodel_dimension(params::AbstractVector, vecmodel::VecModel)
    actual = length(params)
    expected = vecmodel.dimension
    actual == expected || throw(
        ArgumentError(
            "The parameter vector has length $actual, but the VecModel expects length " *
            "$expected.",
        ),
    )
    return nothing
end

"""
    VarNames.parameters(vecmodel::VecModel, params::AbstractVector)::VarNamedTuple

Return the model-space parameters of `vecmodel` at `params`.
"""
function VarNames.parameters(vecmodel::VecModel, params::AbstractVector)
    _check_vecmodel_dimension(params, vecmodel)
    source = FromVector(params, vecmodel.vecinfo)
    accs = AccumulatorTuple(ParamsAccumulator())
    _, accs = evaluate(
        vecmodel.model,
        source,
        vecmodel.parameter_space,
        accs,
        EvalContext{false}(),
    )
    return VarNames.parameters(accs)
end

############################################################################################
# tracked_quantities
############################################################################################

"""
    tracked_quantities(result::ModelResult)::VarNamedTuple

Get the tracked quantities (values recorded by `@track` statements) from a
[`ModelResult`](@ref).
"""
tracked_quantities(result::ModelResult) = result.tracked_quantities

"""
    tracked_quantities(model::Model; track=AllQuantities())
    tracked_quantities(model::Model, latents; track=AllQuantities())

Obtain the tracked quantities selected by `track`, calculated with a given set of latent
values. If no latent values are provided, they are drawn from the prior distribution.

By default, all tracked quantities will be included. To include only one or a selection
of tracked quantities, pass a Symbol or a tuple of Symbols; to include none, pass
`track=false` or an empty tuple. If you are using `tracked_quantities` in a
performance-sensitive loop, you should instead pass one of [`AllQuantities`](@ref),
[`SomeQuantities`](@ref), or [`NoQuantities`](@ref).

`latents` is converted to a latent source with [`to_latent_source`](@ref), so it can also
be an `AbstractRNG` (to draw from the prior) or a `VarNamedTuple` of values.

This is equivalent to `tracked_quantities(simulate(model, latents; track))`, but is more
efficient than [`simulate`](@ref) because it does not compute the log-density terms or store
the parameters.
"""
function tracked_quantities(
    model::Model,
    latents::AbstractLatentSource;
    track=AllQuantities(),
)
    _, accs = evaluate(
        model,
        latents,
        OriginalSpace(),
        AccumulatorTuple(TrackedQuantityAccumulator(to_tq_spec(track))),
        EvalContext{false}(),
    )
    return tracked_quantities(accs)
end
function tracked_quantities(model::Model, latents; track=AllQuantities())
    return tracked_quantities(model, to_latent_source(latents); track)
end
function tracked_quantities(model::Model; track=AllQuantities())
    return tracked_quantities(model, FromPrior(); track)
end

############################################################################################
# return_value
############################################################################################

"""
    return_value(result::ModelResult)::R

Get the return value from a [`ModelResult`](@ref).
"""
return_value(result::ModelResult) = result.return_value

"""
    return_value(model::Model)
    return_value(model::Model, latents)

Obtain the model's return value calculated with a given set of latent values. If no latent
values are provided, they are drawn from the prior distribution.

`latents` is converted to a latent source with [`to_latent_source`](@ref), so it can also
be an `AbstractRNG` (to draw from the prior) or a `VarNamedTuple` of values.

This is equivalent to `return_value(simulate(model))`, but is more efficient than
[`simulate`](@ref) because it does not compute the log-density terms or store the
parameters.
"""
function return_value(model::Model, latents::AbstractLatentSource)
    retval, _ =
        evaluate(model, latents, OriginalSpace(), AccumulatorTuple(), EvalContext{false}())
    return retval
end
return_value(model::Model, latents) = return_value(model, to_latent_source(latents))
return_value(model::Model) = return_value(model, FromPrior())

"""
    return_value(vecmodel::VecModel, params::AbstractVector)

Obtain the return value of the model of `vecmodel` at the parameter vector `params`, which
is in the parameter space of `vecmodel`.
"""
function return_value(vecmodel::VecModel, params::AbstractVector)
    _check_vecmodel_dimension(params, vecmodel)
    retval, _ = evaluate(
        vecmodel.model,
        FromVector(params, vecmodel.vecinfo),
        vecmodel.parameter_space,
        AccumulatorTuple(),
        EvalContext{false}(),
    )
    return retval
end

############################################################################################
# logprior
############################################################################################

"""
    logprior(result::ModelResult)

Get the log-prior from a [`ModelResult`](@ref).
"""
logprior(result::ModelResult) = result.logprior

"""
    logprior(model::Model, latents)

Return the log-prior probability of `model` evaluated at the given latent values, in
original space.

`latents` is converted to a latent source with [`to_latent_source`](@ref), so it can also
be an `AbstractRNG` (to draw from the prior) or a `VarNamedTuple` of values.
"""
function logprior(model::Model, latents::AbstractLatentSource)
    _, accs = evaluate(
        model,
        latents,
        OriginalSpace(),
        AccumulatorTuple(LogPriorAccumulator()),
        EvalContext{false}(),
    )
    return logprior(accs)
end
logprior(model::Model, latents) = logprior(model, to_latent_source(latents))

############################################################################################
# loglikelihood
############################################################################################

"""
    loglikelihood(result::ModelResult)

Get the log-likelihood from a [`ModelResult`](@ref).
"""
StatsAPI.loglikelihood(result::ModelResult) = result.loglikelihood

"""
    loglikelihood(model::Model, latents)

Return the log-likelihood of `model` evaluated at the given latent values.

`latents` is converted to a latent source with [`to_latent_source`](@ref), so it can also
be an `AbstractRNG` (to draw from the prior) or a `VarNamedTuple` of values.
"""
function StatsAPI.loglikelihood(model::Model, latents::AbstractLatentSource)
    _, accs = evaluate(
        model,
        latents,
        OriginalSpace(),
        AccumulatorTuple(LogLikelihoodAccumulator()),
        EvalContext{false}(),
    )
    return loglikelihood(accs)
end
function StatsAPI.loglikelihood(model::Model, latents)
    return StatsAPI.loglikelihood(model, to_latent_source(latents))
end

############################################################################################
# logjoint
############################################################################################

"""
    logjoint(result::ModelResult)

Get the log-joint (log-prior plus log-likelihood) from a [`ModelResult`](@ref).
"""
logjoint(result::ModelResult) = logprior(result) + loglikelihood(result)

"""
    logjoint(model::Model, latents)

Return the log-joint probability of `model` evaluated at the given latent values, in
original space.

`latents` is converted to a latent source with [`to_latent_source`](@ref), so it can also
be an `AbstractRNG` (to draw from the prior) or a `VarNamedTuple` of values.
"""
function logjoint(model::Model, latents::AbstractLatentSource)
    _, accs = evaluate(
        model,
        latents,
        OriginalSpace(),
        AccumulatorTuple(LogPriorAccumulator(), LogLikelihoodAccumulator()),
        EvalContext{false}(),
    )
    return logjoint(accs)
end
logjoint(model::Model, latents) = logjoint(model, to_latent_source(latents))
