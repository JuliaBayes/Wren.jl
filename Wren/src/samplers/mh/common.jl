using Random: Xoshiro

_mh_chains(f, model::Model, args...; kwargs...) =
    _mh_chains(f, Random.default_rng(), model, args...; kwargs...)

function _mh_chains(
    f,
    rng::Random.AbstractRNG,
    model::Model,
    niters::Integer,
    nchains::Integer=1;
    progress::ProgressSpec=true,
    track=AllQuantities(),
    max_init_attempts::Integer=1000,
)
    niters > 0 || throw(ArgumentError("niters must be positive"))
    nchains > 0 || throw(ArgumentError("nchains must be positive"))
    max_init_attempts > 0 || throw(ArgumentError("max_init_attempts must be positive"))
    options = (; niters, max_init_attempts, track=WrenCore.to_tq_spec(track))
    seeds = rand(rng, UInt64, nchains)
    backends = progress_backends(progress)
    outputs = with_progress(backends, "Sampling $(model.name)", nchains) do run
        tasks = @sync map(1:nchains) do j
            Threads.@spawn begin
                chain = run === nothing ? nothing : chain_at(run, j)
                f(Xoshiro(seeds[j]), WrenCore._copy_for_thread(model), chain, options)
            end
        end
        fetch.(tasks)
    end
    return stack(first.(outputs)), stack(last.(outputs))
end

function _mh_start(draw, max_init_attempts, quantity)
    for i in 1:max_init_attempts
        state, density = draw(i)
        isfinite(density) && return state, density
    end
    throw(ArgumentError("No finite $quantity after $max_init_attempts prior draws"))
end

function _mh_phase(f, chain, label, n, args...)
    chain === nothing && return f(nothing, args...)
    phase = open_phase!(chain, label, Determinate(n))
    try
        return f(phase, args...)
    finally
        close_phase!(phase)
    end
end
