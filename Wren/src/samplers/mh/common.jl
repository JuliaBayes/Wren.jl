using MCMCProgress: Determinate, advance!, chain_at, close_phase!, open_phase!
using Random: Random

function _check_mh_arguments(niters, nchains, max_init_attempts)
    niters > 0 || throw(ArgumentError("niters must be positive"))
    nchains > 0 || throw(ArgumentError("nchains must be positive"))
    max_init_attempts > 0 || throw(ArgumentError("max_init_attempts must be positive"))
    return nothing
end

function _mh_start(draw, max_init_attempts, quantity)
    for i in 1:max_init_attempts
        state, density = draw(i)
        isfinite(density) && return state, density
    end
    throw(ArgumentError("No finite $quantity after $max_init_attempts prior draws"))
end

function _mh_phase(f, run, j, label, n, args...)
    run === nothing && return f(nothing, args...)
    phase = open_phase!(chain_at(run, j), label, Determinate(n))
    try
        return f(phase, args...)
    finally
        close_phase!(phase)
    end
end

function _run_mh_chains(f, rng, model, nchains, progress)
    seeds = rand(rng, UInt64, nchains)
    backends = progress_backends(progress)
    outputs = with_progress(backends, "Sampling $(model.name)", nchains) do run
        tasks = @sync [Threads.@spawn f(Random.Xoshiro(seeds[j]), run, j) for j in 1:nchains]
        fetch.(tasks)
    end
    return stack(first.(outputs)), stack(last.(outputs))
end
