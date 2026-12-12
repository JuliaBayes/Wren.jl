# PosteriorDB: M0_data-M0_model, Mb_data-Mb_model, Mt_data-Mt_model, Mth_data-Mth_model and
# Mtbh_data-Mtbh_model. (Mh_data-Mh_model is in mh.jl.)
# Deviations: like Mh, detected/undetected partitioning is done at model construction time
# rather than inside the model loop.
module Capture

using PosteriorDB
using LogExpFunctions: log1pexp, logaddexp, logit
using WrenCore: @wren
using WrenDists: WrenDists as WD

load_data(name) = PosteriorDB.load(
    PosteriorDB.dataset(PosteriorDB.posterior(PosteriorDB.database(), name)),
)

# Indices of the detected and undetected individuals, and the linear indices into `y` of
# the detected individuals' capture histories.
function split_individuals(y)
    detected = findall(>(0), vec(sum(y; dims=2)))
    undetected = findall(==(0), vec(sum(y; dims=2)))
    entries = vec(LinearIndices(y)[detected, :])
    return detected, undetected, entries
end

# `previous[i, j]` is `y[i, j - 1]`, i.e. whether individual `i` was caught on the occasion
# before `j` (zero for the first occasion).
previous_captures(y) = hcat(zeros(Int, size(y, 1)), y[:, 1:(end-1)])

@wren function m0_model(s, T, n_undetected)
    omega ~ WD.Uniform(0.0, 1.0)
    p ~ WD.Uniform(0.0, 1.0)
    @batch for i in eachindex(s)
        @observe s[i] ~ WD.Binomial(T, p)
    end
    @addloglikelihood length(s) * log(omega) +
                      n_undetected * logaddexp(log(omega) + T * log1p(-p), log1p(-omega))
    @track omega_nd = (omega * (1 - p)^T) / (omega * (1 - p)^T + (1 - omega))
    return nothing
end

@wren function mb_model(y, previous, entries, n_undetected, T)
    omega ~ WD.Uniform(0.0, 1.0)
    p ~ WD.Uniform(0.0, 1.0)
    c ~ WD.Uniform(0.0, 1.0)
    # Capture probability is `c` if the individual was caught on the previous occasion.
    @track p_eff = (1 .- previous) .* p .+ previous .* c
    y_detected = y[entries]
    p_detected = p_eff[entries]
    @batch for n in eachindex(y_detected)
        @observe y_detected[n] ~ WD.Bernoulli(p_detected[n])
    end
    @addloglikelihood (length(entries) ÷ T) * log(omega) +
                      n_undetected * logaddexp(log(omega) + T * log1p(-p), log1p(-omega))
    @track omega_nd = (omega * (1 - p)^T) / (omega * (1 - p)^T + (1 - omega))
    @track trap_response = c - p
    return nothing
end

@wren function mt_model(y, occasion, entries, n_undetected, T)
    omega ~ WD.Uniform(0.0, 1.0)
    @iid p ~ WD.Uniform(0.0, 1.0) size=T
    y_detected = y[entries]
    p_detected = p[occasion[entries]]
    @batch for n in eachindex(y_detected)
        @observe y_detected[n] ~ WD.Bernoulli(p_detected[n])
    end
    @addloglikelihood (length(entries) ÷ T) * log(omega) +
                      n_undetected * logaddexp(log(omega) + sum(log1p.(-p)), log1p(-omega))
    @track pr = prod(1 .- p)
    @track omega_nd = (omega * pr) / (omega * pr + (1 - omega))
    return nothing
end

@wren function mth_model(y, entries, undetected, M, T)
    omega ~ WD.Uniform(0.0, 1.0)
    @iid mean_p ~ WD.Uniform(0.0, 1.0) size=T
    sigma ~ WD.Uniform(0.0, 5.0)
    @iid eps_raw ~ WD.Normal(0.0, 1.0) size=M
    @track eps = sigma .* eps_raw
    @track logit_p = eps .+ logit.(mean_p)'
    y_detected = y[entries]
    logit_p_detected = logit_p[entries]
    @batch for n in eachindex(y_detected)
        @observe y_detected[n] ~ WD.BernoulliLogit(logit_p_detected[n])
    end
    # Log-probability of an all-zero capture history for each undetected individual.
    lp_uncaught = -vec(sum(log1pexp.(logit_p[undetected, :]); dims=2))
    @addloglikelihood (M - length(undetected)) * log(omega) +
                      sum(logaddexp.(log(omega) .+ lp_uncaught, log1p(-omega)))
    return nothing
end

@wren function mtbh_model(y, previous, entries, undetected, M, T)
    omega ~ WD.Uniform(0.0, 1.0)
    @iid mean_p ~ WD.Uniform(0.0, 1.0) size=T
    gamma ~ WD.Normal(0.0, 10.0)
    sigma ~ WD.Uniform(0.0, 3.0)
    @iid eps_raw ~ WD.Normal(0.0, 1.0) size=M
    @track eps = sigma .* eps_raw
    @track logit_p = logit.(mean_p)' .+ eps .+ gamma .* previous
    y_detected = y[entries]
    logit_p_detected = logit_p[entries]
    @batch for n in eachindex(y_detected)
        @observe y_detected[n] ~ WD.BernoulliLogit(logit_p_detected[n])
    end
    # Log-probability of an all-zero capture history for each undetected individual.
    lp_uncaught = -vec(sum(log1pexp.(logit_p[undetected, :]); dims=2))
    @addloglikelihood (M - length(undetected)) * log(omega) +
                      sum(logaddexp.(log(omega) .+ lp_uncaught, log1p(-omega)))
    return nothing
end

const m0 = let
    y = load_data("M0_data-M0_model")["y"]
    detected, undetected, _ = split_individuals(y)
    s = vec(sum(y; dims=2))
    m0_model(s[detected], size(y, 2), length(undetected))
end

const mb = let
    y = load_data("Mb_data-Mb_model")["y"]
    _, undetected, entries = split_individuals(y)
    mb_model(y, previous_captures(y), entries, length(undetected), size(y, 2))
end

const mt = let
    y = load_data("Mt_data-Mt_model")["y"]
    _, undetected, entries = split_individuals(y)
    occasion = [j for _ in axes(y, 1), j in axes(y, 2)]
    mt_model(y, occasion, entries, length(undetected), size(y, 2))
end

const mth = let
    y = load_data("Mth_data-Mth_model")["y"]
    _, undetected, entries = split_individuals(y)
    mth_model(y, entries, undetected, size(y)...)
end

const mtbh = let
    y = load_data("Mtbh_data-Mtbh_model")["y"]
    _, undetected, entries = split_individuals(y)
    mtbh_model(y, previous_captures(y), entries, undetected, size(y)...)
end

end
