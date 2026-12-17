using FlexiChains: Extra, VNChain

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
function independent_mh(args...; kwargs...)::VNChain
    results, stats = _mh_chains(_independent_chain, args...; kwargs...)
    # ImmutableDict iterates in reverse insertion order.
    extras = Base.ImmutableDict{Extra,Matrix}()
    for name in reverse(keys(first(stats)))
        extras = Base.ImmutableDict(extras, Extra(name) => map(s -> s[name], stats))
    end
    return merge(to_flexichain(results), VNChain(size(results)..., extras))
end

_recorded_parameters(accs) = merge(tracked_quantities(accs), parameters(accs))

function _independent_record(source, model, track, scores...)
    accs =
        AccumulatorTuple(ParamsAccumulator(), TrackedQuantityAccumulator(track), scores...)
    return evaluate(model, source, OriginalSpace(), accs, EvalContext{false}())
end

function _independent_chain(rng, model, chain, options)
    (; niters, max_init_attempts, track) = options
    source = FromPrior(rng)
    function draw(_)
        value, accs = _independent_record(source, model, track, LogLikelihoodAccumulator())
        ll = loglikelihood(accs)
        ll < Inf || throw(DomainError(ll, "Expected finite log likelihood or -Inf"))
        return (value, accs), ll
    end
    initial, ll = _mh_start(draw, max_init_attempts, "log likelihood")
    results = Vector{VarNamedTuple}(undef, niters)
    stats = Vector{NamedTuple{(:accepted, :return_value, :loglikelihood)}}(undef, niters)
    _mh_phase(chain, "Sampling", niters, initial, ll) do phase, current, score
        return_value, accs = current
        params = _recorded_parameters(accs)
        for i in 1:niters
            proposal, proposed = draw(i)
            # The prior cancels in the acceptance ratio.
            accepted = log(rand(rng)) < proposed - score
            if accepted
                return_value, accs = proposal
                params = _recorded_parameters(accs)
                score = proposed
            end
            results[i] = params
            stats[i] = (; accepted, return_value, loglikelihood=score)
            phase === nothing || advance!(phase, i)
        end
    end
    return results, stats
end
