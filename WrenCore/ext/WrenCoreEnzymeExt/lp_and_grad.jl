import DifferentiationInterface as DI

function rebuild_model_with_new_args_and_copy_argnames(model::Model, args, copy_argnames)
    return Model(
        model.name,
        args,
        model.stmts,
        model.mod;
        conditioned=model.conditioned,
        # sort names so that the same set of arguments always gives the same type (as in the
        # `@wren` macro).
        enzyme_copy_argnames=Val(Tuple(sort!(collect(Symbol, copy_argnames)))),
        # safe to reuse the evaluation function as the model body isn't changed.
        _unsafe_reuse_evaluation_fn=model.evaluation_fn,
    )
end

function get_enzyme_lps_and_grads(
    samples::AbstractVector{<:AbstractVector},
    model::WrenCore.Model,
    adtype::DI.AutoEnzyme,
    evaluation_fn_args::Tuple,
)
    isempty(samples) && error("empty `samples`, should not happen")
    contexts = (
        DI.Constant(model),
        DI.Constant.(evaluation_fn_args)...,
        DI.Constant(EvalContext{true}()),
    )
    prep = DI.prepare_gradient(WrenCore.vectorised_lp, adtype, samples[1], contexts...)
    return map(samples) do sample
        DI.value_and_gradient(WrenCore.vectorised_lp, prep, adtype, sample, contexts...)
    end
end

function enable_runtime_activity(::DI.AutoEnzyme{Nothing,FA}) where {FA}
    mode = set_runtime_activity(Reverse)  # promote to reverse mode if unknown.
    return DI.AutoEnzyme{typeof(mode),FA}(mode)
end
function enable_runtime_activity(adt::DI.AutoEnzyme{Mode,FA}) where {Mode,FA}
    mode = set_runtime_activity(adt.mode)
    return DI.AutoEnzyme{typeof(mode),FA}(mode)
end

function test_enzyme_lps_and_grads(
    samples::AbstractVector{<:AbstractVector},
    reference_lp_and_grads::AbstractVector{<:Tuple{Real,AbstractVector}},
    model::WrenCore.Model,
    adtype::DI.AutoEnzyme,
    evaluation_fn_args::Tuple,
)
    # returns:
    #
    # (true, adtype) if the Enzyme results with (model, adtype) match the
    # reference results;
    #
    # (false, adtype) if there's a correctness problem;
    #
    # (true, adtype_with_rta) if the results match the reference results after
    # enabling RTA.
    atol, rtol = 100 * eps(), sqrt(eps())
    err = try
        # Try without RTA first
        lps_and_grads = get_enzyme_lps_and_grads(samples, model, adtype, evaluation_fn_args)
        correct = all(
            isapprox(trial_lp, ref_lp; atol, rtol) &&
                isapprox(trial_grad, ref_grad; atol, rtol) for
            ((trial_lp, trial_grad), (ref_lp, ref_grad)) in
            zip(lps_and_grads, reference_lp_and_grads)
        )
        return (correct, adtype)
    catch err
        err
    end
    # Handle RTA
    if err isa Enzyme.Compiler.EnzymeRuntimeActivityError &&
       WrenCore.AUTO_RUNTIME_ACTIVITY[] !== false
        if WrenCore.AUTO_RUNTIME_ACTIVITY[] === nothing
            @info "enabling Enzyme runtime activity for model $(model.name)"
        end
        # just try again with RTA
        return test_enzyme_lps_and_grads(
            samples,
            reference_lp_and_grads,
            model,
            enable_runtime_activity(adtype),
            evaluation_fn_args,
        )
    end
    # Enzyme can't differentiate this trial (either there's a different problem -- e.g. a
    # genuine Enzyme issue, or it needs RTA but AUTO_RUNTIME_ACTIVITY was disabled). In such
    # a case we'll just signal that the trial failed.
    err isa Enzyme.Compiler.EnzymeError && return (false, adtype)
    # Some other error, which we probably don't want to silently ignore, so rethrow loudly.
    throw(err)
end

# List the path to every argument that is copied, including those inside submodels, e.g.
# `[(:z,), (:inner, :y)]`.
function copied_arg_paths(model::Model)
    paths = []
    for (k, arg) in pairs(model.args)
        if arg isa Model
            append!(paths, [(k, path...) for path in copied_arg_paths(arg)])
        elseif k in WrenCore._copied_args(model) && WrenCore._needs_copy_enzyme(typeof(arg))
            # checking against `_copied_args` helps us avoid testing args that are already
            # ruled out by dataflow analysis.
            push!(paths, (k,))
        end
    end
    return paths
end

# Return the same model, but without the copy at `path`.
function remove_copy(model::Model, path)
    k, rest... = path
    args, names = model.args, WrenCore._copied_args(model)
    if isempty(rest)
        names = filter(!=(k), names)
    else
        args = merge(args, (; k => remove_copy(args[k], rest)))
    end
    return rebuild_model_with_new_args_and_copy_argnames(model, args, names)
end

# Calculate the reference results for `model`, i.e., with all of its copies in place. Returns
# `(lps_and_grads, adtype)`, where the returned adtype has RTA enabled if that was needed.
#
# Unlike in `test_enzyme_lps_and_grads`, Enzyme errors are shown to the user here: if the
# model can't be differentiated even with all of its copies, there's nothing else to try.
function get_reference_lps_and_grads(
    samples::AbstractVector{<:AbstractVector},
    model::Model,
    adtype::DI.AutoEnzyme,
    evaluation_fn_args::Tuple,
)
    err, bt = try
        return get_enzyme_lps_and_grads(samples, model, adtype, evaluation_fn_args), adtype
    catch err
        err, catch_backtrace()
    end
    if err isa Enzyme.Compiler.EnzymeRuntimeActivityError &&
       WrenCore.AUTO_RUNTIME_ACTIVITY[] !== false
        if WrenCore.AUTO_RUNTIME_ACTIVITY[] === nothing
            @info "enabling Enzyme runtime activity for model $(model.name)"
        end
        return get_reference_lps_and_grads(
            samples,
            model,
            enable_runtime_activity(adtype),
            evaluation_fn_args,
        )
    end
    # Throw outside the `catch` block so that the error isn't shown with Enzyme's
    # internal stacktrace, or printed a second time as "caused by".
    if err isa Enzyme.Compiler.EnzymeError
        # `_module=WrenCore` so that this is enabled by `JULIA_DEBUG=WrenCore`, rather
        # than needing the name of this extension.
        @debug(
            "Enzyme error when differentiating model $(model.name)",
            exception=(err, bt),
            _module=WrenCore,
        )
        throw(WrenEnzymeError(err))
    else
        throw(err)
    end
end

function optimise_for_enzyme(
    model::Model,
    adtype::DI.AutoEnzyme,
    reduce_copies::Bool,
    sample::AbstractVector,
    evaluation_fn_args::Tuple,
)
    # There are two things we want to 'optimise' here: (1) enable RTA only if needed; and
    # (2) reduce as many copies as possible. The result will depend on the order in which we
    # do these things. Generally, copies are more expensive than RTA, so we want to reduce
    # copies as aggressively as possible.
    #
    # To that end, we basically try to remove as many copies as we can. If removing a copy
    # means that we need RTA, we enable it and carry on with the remaining copy elision.
    #
    # Note that, regardless of the value of `reduce_copies`, this also runs the gradient at
    # least once with the model and adtype that we return. This forces compilation of the
    # rules, so that subsequent calls are fast. (`DI.prepare_gradient` does not actually
    # force rule compilation.)
    samples = if reduce_copies
        _, parameter_space, vecinfo, _ = evaluation_fn_args
        source = FromPrior(Xoshiro(468))
        [
            WrenCore.impl_vector_parameters(
                model,
                source,
                parameter_space,
                vecinfo,
                sample,
            ) for _ in 1:10
        ]
    else
        # We only need to find out whether RTA is needed, so one point is enough.
        [sample]
    end
    reference, adtype =
        get_reference_lps_and_grads(samples, model, adtype, evaluation_fn_args)
    if !reduce_copies
        return model, adtype
    end
    # Try removing one copy at a time, keeping all previously accepted changes.
    for path in copied_arg_paths(model)
        trial_model = remove_copy(model, path)
        # test_enzyme_lps_and_grads returns a new adtype if RTA was needed for the trial.
        success, new_adtype = test_enzyme_lps_and_grads(
            samples,
            reference,
            trial_model,
            adtype,
            evaluation_fn_args,
        )
        # Only keep the new adtype if we also got rid of the copy.
        if success
            model, adtype = trial_model, new_adtype
        end
    end
    return model, adtype
end

struct EnzymeLpAndGradPrep{M<:WrenCore.Model,A<:DI.AutoEnzyme,P}
    model::M
    adtype::A
    prep::P
end
WrenCore.lp_and_grad_adtype(prep::EnzymeLpAndGradPrep) = prep.adtype
function WrenCore.prep_lp_and_grad(
    model::Model,
    adtype::DI.AutoEnzyme,
    reduce_copies::Bool,
    sample::AbstractVector,
    lp_function::Any,
    parameter_space::AbstractParameterSpace,
    vecinfo::WrenCore.VecInfo,
    accs::AccumulatorTuple,
)
    evaluation_fn_args = (lp_function, parameter_space, vecinfo, accs)
    new_model, new_adtype =
        optimise_for_enzyme(model, adtype, reduce_copies, sample, evaluation_fn_args)
    prep = DI.prepare_gradient(
        WrenCore.vectorised_lp,
        new_adtype,
        sample,
        DI.Constant(new_model),
        DI.Constant.(evaluation_fn_args)...,
        DI.Constant(EvalContext{true}()),
    )
    return EnzymeLpAndGradPrep(new_model, new_adtype, prep)
end

function WrenCore.impl_lp_and_grad(
    x::AbstractVector,
    lp_and_grad_prep::EnzymeLpAndGradPrep,
    ::Model, # don't use the original VecModel's model as we may have removed copies from it
    lp_function::Any,
    parameter_space::AbstractParameterSpace,
    vecinfo::WrenCore.VecInfo,
    accs::AccumulatorTuple,
)
    return DI.value_and_gradient(
        WrenCore.vectorised_lp,
        lp_and_grad_prep.prep,
        lp_and_grad_prep.adtype,
        x,
        DI.Constant(lp_and_grad_prep.model),
        DI.Constant(lp_function),
        DI.Constant(parameter_space),
        DI.Constant(vecinfo),
        DI.Constant(accs),
        DI.Constant(EvalContext{true}()),
    )
end
function WrenCore.impl_lp_and_grad!(
    grad::AbstractVector,
    x::AbstractVector,
    lp_and_grad_prep::EnzymeLpAndGradPrep,
    ::Model, # don't use the original VecModel's model as we may have removed copies from it
    lp_function::Any,
    parameter_space::AbstractParameterSpace,
    vecinfo::WrenCore.VecInfo,
    accs::AccumulatorTuple,
)
    return DI.value_and_gradient!(
        WrenCore.vectorised_lp,
        grad,
        lp_and_grad_prep.prep,
        lp_and_grad_prep.adtype,
        x,
        DI.Constant(lp_and_grad_prep.model),
        DI.Constant(lp_function),
        DI.Constant(parameter_space),
        DI.Constant(vecinfo),
        DI.Constant(accs),
        DI.Constant(EvalContext{true}()),
    )
end
