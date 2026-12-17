using StatsAPI: loglikelihood
using VarNames: VarNamedTuple, parameters

"""
    independent_mh(
        [rng::Random.AbstractRNG=default_rng()],
        model::WrenCore.Model,
        niters::Integer,
        nchains::Integer=1;
        progress::ProgressSpec=true,
        track=AllQuantities(),
        max_init_attempts::Integer=1000,
    ) -> FlexiChains.VNChain

Independent Metropolis–Hastings with prior proposals.

- `max_init_attempts` caps the prior draws used to find a finite starting log likelihood.
- The chain records `loglikelihood` and `accepted`.
"""
independent_mh(model::WrenCore.Model, niters::Integer, nchains::Integer=1; kwargs...) =
    independent_mh(Random.default_rng(), model, niters, nchains; kwargs...)
function independent_mh(
    rng::Random.AbstractRNG,
    model::WrenCore.Model,
    niters::Integer,
    nchains::Integer=1;
    progress::ProgressSpec=true,
    track=AllQuantities(),
    max_init_attempts::Integer=1000,
)
    _check_mh_arguments(niters, nchains, max_init_attempts)

    options = (; track=WrenCore.to_tq_spec(track), max_init_attempts)
    results, stats = _run_mh_chains(rng, model, nchains, progress) do chain_rng, run, j
        chain_model = WrenCore._copy_for_thread(model)
        _independent_mh_chain(chain_rng, chain_model, niters, run, j, options)
    end
    return WrenCore._to_flexichain(results, stats)
end

function _independent_mh_chain(rng, model, niters, run, j, options)
    (; track, max_init_attempts) = options
    source = WrenCore.FromPrior(rng)
    current, _ = _mh_start(max_init_attempts, "log likelihood") do _
        draw = _independent_mh_draw(source, model, track)
        return draw, draw.loglikelihood
    end
    results = Vector{VarNamedTuple}(undef, niters)
    stats = Vector{NamedTuple{(:accepted, :return_value, :loglikelihood)}}(undef, niters)
    _mh_phase(run, j, "Sampling", niters, current) do phase, current
        params = _recorded_parameters(current.accs)
        for i in 1:niters
            proposal = _independent_mh_draw(source, model, track)
            # The proposal density is the prior, so only the likelihood ratio remains.
            accepted = log(rand(rng)) < proposal.loglikelihood - current.loglikelihood
            if accepted
                current = proposal
                params = _recorded_parameters(current.accs)
            end
            results[i] = params
            stats[i] = (; accepted, current.return_value, current.loglikelihood)
            phase === nothing || advance!(phase, i)
        end
    end
    return results, stats
end

_recorded_parameters(accs) = merge(WrenCore.tracked_quantities(accs), parameters(accs))

function _independent_mh_record(source, model, track, scores...)
    return WrenCore.evaluate(
        model,
        source,
        WrenCore.OriginalSpace(),
        WrenCore.AccumulatorTuple(
            WrenCore.ParamsAccumulator(),
            WrenCore.TrackedQuantityAccumulator(track),
            scores...,
        ),
        WrenCore.EvalContext{false}(),
    )
end

function _independent_mh_draw(source, model, track)
    return_value, accs =
        _independent_mh_record(source, model, track, WrenCore.LogLikelihoodAccumulator())
    ll = loglikelihood(accs)
    ll < Inf || throw(DomainError(ll, "Expected finite log likelihood or -Inf"))
    return (; accs, return_value, loglikelihood=ll)
end
