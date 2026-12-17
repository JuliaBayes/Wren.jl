using LinearAlgebra: Diagonal, lmul!
using VarNames: VarName

function _random_walk(algorithm, model::WrenCore.Model, args...; kwargs...)
    return _random_walk(algorithm, Random.default_rng(), model, args...; kwargs...)
end

function _random_walk(
    algorithm,
    rng::Random.AbstractRNG,
    model::WrenCore.Model,
    niters::Integer,
    nchains::Integer=1;
    step_size::Union{Nothing,Real}=nothing,
    warmup::Integer=0,
    progress::ProgressSpec=true,
    track=AllQuantities(),
    max_init_attempts::Integer=1000,
)
    _check_mh_arguments(niters, nchains, max_init_attempts)
    warmup >= 0 || throw(ArgumentError("warmup must be nonnegative"))
    if step_size !== nothing && !(0 < step_size < Inf)
        throw(ArgumentError("step_size must be finite and positive"))
    end
    options = (; warmup, step_size, track=WrenCore.to_tq_spec(track), max_init_attempts)
    results, stats = _run_mh_chains(rng, model, nchains, progress) do chain_rng, run, j
        source = _ContinuousPrior(WrenCore.FromPrior(chain_rng))
        vm = WrenCore.VecModel(
            WrenCore._copy_for_thread(model),
            nothing;
            latent_source=source,
        )
        vm.dimension > 0 ||
            throw(ArgumentError("Random-walk samplers require latent variables"))
        _walk_chain(algorithm, source, vm, niters, run, j, options)
    end
    return WrenCore.to_flexichain(results, stats)
end

struct _ContinuousPrior{S<:WrenCore.FromPrior} <: WrenCore.AbstractLatentSource
    source::S
end

WrenCore.scope(source::_ContinuousPrior, ::VarName) = source

function WrenCore.get_latent(source::_ContinuousPrior, vn::VarName, dist, site::Val)
    continuous = WrenCore.Plaice.is_continuous
    if applicable(continuous, dist) && !continuous(dist)
        throw(ArgumentError("Random-walk samplers require continuous latents. Got `$vn`."))
    end
    return WrenCore.get_latent(source.source, vn, dist, site)
end

function _walk_chain(algorithm, source, vm, niters, run, j, options)
    (; warmup, step_size, track, max_init_attempts) = options
    rng = source.source.rng
    log_density = Base.Fix1(WrenCore.lp, vm)
    x, density = _random_walk_start(vm, source, max_init_attempts) do candidate
        return candidate, _random_walk_density(log_density, candidate)
    end
    x = copy(x)
    step = _walk_step_size(x, step_size)
    factor = _random_walk_factor(algorithm, step, length(x))
    proposal = similar(x)
    noise = similar(x)
    results = Vector{WrenCore.ModelResult}(undef, niters)
    stats = Vector{NamedTuple}(undef, niters)

    result = nothing

    for (label, n, sampling) in (("Warmup", warmup, false), ("Sampling", niters, true))
        n == 0 && continue
        phase =
            run === nothing ? nothing : open_phase!(chain_at(run, j), label, Determinate(n))
        try
            for i in 1:n
                next_density, accepted =
                    _walk_step!(rng, log_density, x, density, factor, proposal, noise)
                if accepted
                    x, proposal = proposal, x
                    density = next_density
                end
                if sampling
                    if i == 1 || accepted
                        # Saved outputs may borrow the vector that holds the latents.
                        result = WrenCore.simulate(vm, copy(x); track)
                    end
                    results[i] = result
                    stats[i] = (; accepted, log_density=density)
                end
                phase === nothing || advance!(phase, i)
            end
        finally
            phase === nothing || close_phase!(phase)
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

function _random_walk_start(score, vm, source, max_init_attempts)
    return _mh_start(max_init_attempts, "log density") do i
        candidate = i == 1 ? vm.sample : WrenCore.vector_parameters(vm, source)
        return score(candidate)
    end
end

function _random_walk_density(log_density, x)
    all(isfinite, x) || return -Inf
    density = log_density(x)
    density < Inf || throw(DomainError(density, "Expected finite log density or -Inf"))
    return density
end

function _random_walk_proposal!(proposal, x, L, noise)
    copyto!(proposal, noise)
    lmul!(L, proposal)
    proposal .+= x
    return proposal
end

function _walk_step!(rng, log_density, x, density, factor, proposal, noise)
    Random.randn!(rng, noise)
    _random_walk_proposal!(proposal, x, factor, noise)
    proposed = _random_walk_density(log_density, proposal)
    return proposed, log(rand(rng)) < min(0, proposed - density)
end
