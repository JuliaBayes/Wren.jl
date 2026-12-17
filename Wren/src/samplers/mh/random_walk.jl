using LinearAlgebra: Diagonal, lmul!

function _random_walk(
    alg,
    args...;
    step_size::Union{Nothing,Real}=nothing,
    warmup::Integer=0,
    kwargs...,
)
    warmup >= 0 || throw(ArgumentError("warmup must be nonnegative"))
    if step_size !== nothing && !(0 < step_size < Inf)
        throw(ArgumentError("step_size must be finite and positive"))
    end
    results, stats = _mh_chains(args...; kwargs...) do rng, model, chain, opts
        source = _ContinuousPrior(FromPrior(rng))
        vm = VecModel(model, nothing; latent_source=source)
        vm.dimension > 0 ||
            throw(ArgumentError("Random-walk samplers require latent variables"))
        _walk_chain(alg, source, vm, chain, (; opts..., step_size, warmup))
    end
    return to_flexichain(results, stats)
end

struct _ContinuousPrior{S<:FromPrior} <: AbstractLatentSource
    source::S
end

WrenCore.scope(source::_ContinuousPrior, ::VarName) = source

function WrenCore.get_latent(source::_ContinuousPrior, vn::VarName, dist, site::Val)
    continuous = WrenCore.Plaice.is_continuous
    if applicable(continuous, dist) && !continuous(dist)
        throw(ArgumentError("Random-walk samplers require continuous latents. Got `$vn`."))
    end
    return get_latent(source.source, vn, dist, site)
end

function _walk_chain(alg, source, vm, chain, options)
    (; niters, warmup, step_size, track, max_init_attempts) = options
    rng = source.source.rng
    logp = Base.Fix1(lp, vm)
    initial, score = _walk_start(vm, source, max_init_attempts) do x
        return x, _walk_density(logp, x)
    end
    step = _walk_step_size(initial, step_size)
    initial_factor = _random_walk_factor(alg, step, length(initial))
    state =
        (; x=copy(initial), density=score, factor=initial_factor, proposal=similar(initial))
    results = Vector{ModelResult}(undef, niters)
    stats = Vector{NamedTuple}(undef, niters)

    for (label, n, sampling) in (("Warmup", warmup, false), ("Sampling", niters, true))
        n == 0 && continue
        state = _mh_phase(chain, label, n, state) do phase, s
            (; x, density, factor, proposal) = s
            for i in 1:n
                next_density, accepted =
                    _walk_step!(rng, logp, x, density, factor, proposal)
                if accepted
                    x, proposal = proposal, x
                    density = next_density
                end
                if sampling
                    # Saved outputs may borrow the vector that holds the latents.
                    results[i] =
                        i == 1 || accepted ? simulate(vm, copy(x); track) : results[i-1]
                    stats[i] = (; accepted, log_density=density)
                end
                phase === nothing || advance!(phase, i)
            end
            return (; x, density, factor, proposal)
        end
    end
    return results, stats
end

function _walk_step_size(x, step_size)
    T = eltype(x)
    scale = T(2.38) / sqrt(T(length(x)))
    step = step_size === nothing ? scale : T(step_size)
    variance = abs2(step)
    0 < variance < Inf || throw(ArgumentError("step_size is out of range for $T"))
    return step
end

function _walk_start(score, vm, source, max_init_attempts)
    return _mh_start(max_init_attempts, "log density") do i
        candidate = i == 1 ? vm.sample : vector_parameters(vm, source)
        return score(candidate)
    end
end

function _walk_density(logp, x)
    all(isfinite, x) || return -Inf
    density = logp(x)
    density < Inf || throw(DomainError(density, "Expected finite log density or -Inf"))
    return density
end

function _walk_step!(rng, logp, x, density, factor, proposal)
    Random.randn!(rng, proposal)
    lmul!(factor, proposal)
    proposal .+= x
    proposed = _walk_density(logp, proposal)
    return proposed, log(rand(rng)) < min(0, proposed - density)
end
