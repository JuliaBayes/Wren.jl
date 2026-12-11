# PosteriorDB: ecdc0401-covid19imperial_v2, ecdc0401-covid19imperial_v3,
# ecdc0501-covid19imperial_v2, ecdc0501-covid19imperial_v3. The v2 and v3 Stan models are
# identical, so there is one model per dataset.
# Deviations: `mu`'s `HalfNormal(3.28, kappa)` prior is normalised for the truncation at
# zero, but Stan's `normal(3.28, kappa)` isn't.
module CovidImperial

using PosteriorDB
using WrenCore: @wren
using WrenDists: WrenDists as WD

load_data(name) = PosteriorDB.load(
    PosteriorDB.dataset(PosteriorDB.posterior(PosteriorDB.database(), name)),
)

# Daily infections in each country, from the renewal equation adjusted for susceptibles.
function infections(y, Rt, pop, SI, N0)
    N2, M = size(Rt)
    prediction = zeros(promote_type(eltype(y), eltype(Rt)), N2, M)
    for m in 1:M
        prediction[1:N0, m] .= y[m]
        cumm_sum = (N0 - 1) * y[m]
        for i in (N0+1):N2
            convolution = zero(eltype(prediction))
            for j in 1:(i-1)
                convolution += prediction[j, m] * SI[i-j]
            end
            cumm_sum += prediction[i-1, m]
            prediction[i, m] = (pop[m] - cumm_sum) / pop[m] * Rt[i, m] * convolution
        end
    end
    return prediction
end

# Expected daily deaths, convolving infections with the infection-to-death distribution.
function expected_deaths(prediction, ifr_noise, f)
    N2, M = size(prediction)
    E_deaths = zeros(promote_type(eltype(prediction), eltype(ifr_noise)), N2, M)
    for m in 1:M
        E_deaths[1, m] = 1e-15 * prediction[1, m]
        for i in 2:N2
            for j in 1:(i-1)
                E_deaths[i, m] += prediction[j, m] * f[i-j, m]
            end
            E_deaths[i, m] *= ifr_noise[m]
        end
    end
    return E_deaths
end

# `X` has one row per (day, country) pair, ordered with days varying fastest. Only some
# deaths are observed: `deaths[i]` is the number of deaths on day `obs_idx[i]`.
@wren function covid19imperial(deaths, obs_idx, f, X, pop, SI, N0, N2, M, P)
    tau ~ WD.Exponential(1 / 0.03)
    @iid y ~ WD.Exponential(tau) size=M
    phi ~ WD.HalfNormal(0.0, 5.0)
    kappa ~ WD.HalfNormal(0.0, 0.5)
    @iid mu ~ WD.HalfNormal(3.28, kappa) size=M
    @iid alpha_hier ~ WD.Gamma(0.1667, 1.0) size=P
    @iid ifr_noise ~ WD.HalfNormal(1.0, 0.1) size=M
    @track alpha = alpha_hier .- log(1.05) / 6
    @track Rt = mu' .* exp.(-reshape(X * alpha, N2, M))
    @track prediction = infections(y, Rt, pop, SI, N0)
    @track E_deaths = expected_deaths(prediction, ifr_noise, f)
    expected = E_deaths[obs_idx]
    # Stan rejects non-positive means for `neg_binomial_2`, which happens if the
    # cumulative number of infections exceeds the population.
    if all(>(0), expected)
        # Stan's neg_binomial_2(expected, phi), in terms of the success probability.
        p = phi ./ (phi .+ expected)
        @batch for i in eachindex(deaths)
            @observe deaths[i] ~ WD.NegativeBinomial(phi, p[i])
        end
    else
        @addloglikelihood -Inf
    end
    return nothing
end

function covid19imperial(data::AbstractDict)
    M, N2, P = data["M"], data["N2"], data["P"]
    obs_idx = [
        CartesianIndex(day, m) for m in 1:M for day in data["EpidemicStart"][m]:data["N"][m]
    ]
    # data["X"][m, day, :] are the covariates of country m on that day.
    X = reshape(permutedims(Float64.(data["X"]), (2, 1, 3)), N2 * M, P)
    return covid19imperial(
        data["deaths"][obs_idx],
        obs_idx,
        data["f"],
        X,
        data["pop"],
        data["SI"],
        data["N0"],
        N2,
        M,
        P,
    )
end

const ecdc0401 = covid19imperial(load_data("ecdc0401-covid19imperial_v2"))
const ecdc0501 = covid19imperial(load_data("ecdc0501-covid19imperial_v2"))

end
