# PosteriorDB: the radon models. Each model is defined once and bound to both the
# Minnesota dataset (radon_mn) and the full dataset (radon_all).
module Radon

using PosteriorDB
using WrenCore: @wren
using WrenDists: WrenDists as WD

# All radon posteriors share one of these two datasets, so any posterior name that uses
# the right dataset will do here.
function load_data(name)
    pdb = PosteriorDB.database()
    return PosteriorDB.load(PosteriorDB.dataset(PosteriorDB.posterior(pdb, name)))
end
const data_mn = load_data("radon_mn-radon_pooled")
const data_all = load_data("radon_all-radon_pooled")

@wren function pooled(log_radon, floor_measure)
    alpha ~ WD.Normal(0.0, 10.0)
    beta ~ WD.Normal(0.0, 10.0)
    sigma_y ~ WD.HalfNormal(0.0, 1.0)
    mu = alpha .+ beta .* floor_measure
    @batch for i in eachindex(log_radon)
        @observe log_radon[i] ~ WD.Normal(mu[i], sigma_y)
    end
    return nothing
end
pooled(d::AbstractDict) = pooled(d["log_radon"], d["floor_measure"])

@wren function county_intercept(J, county_idx, floor_measure, log_radon)
    @iid alpha ~ WD.Normal(0.0, 10.0) size=J
    beta ~ WD.Normal(0.0, 10.0)
    sigma_y ~ WD.HalfNormal(0.0, 1.0)
    mu = alpha[county_idx] .+ beta .* floor_measure
    @batch for i in eachindex(log_radon)
        @observe log_radon[i] ~ WD.Normal(mu[i], sigma_y)
    end
    return nothing
end
county_intercept(d::AbstractDict) =
    county_intercept(d["J"], d["county_idx"], d["floor_measure"], d["log_radon"])

@wren function hierarchical_intercept_noncentered(
    J,
    county_idx,
    log_uppm,
    floor_measure,
    log_radon,
)
    @iid alpha_raw ~ WD.Normal(0.0, 1.0) size=J
    @iid beta ~ WD.Normal(0.0, 10.0) size=2
    mu_alpha ~ WD.Normal(0.0, 10.0)
    sigma_alpha ~ WD.HalfNormal(0.0, 1.0)
    sigma_y ~ WD.HalfNormal(0.0, 1.0)
    alpha = mu_alpha .+ sigma_alpha .* alpha_raw
    mu = alpha[county_idx] .+ beta[1] .* log_uppm .+ beta[2] .* floor_measure
    @batch for i in eachindex(log_radon)
        @observe log_radon[i] ~ WD.Normal(mu[i], sigma_y)
    end
    return nothing
end
hierarchical_intercept_noncentered(d::AbstractDict) = hierarchical_intercept_noncentered(
    d["J"],
    d["county_idx"],
    d["log_uppm"],
    d["floor_measure"],
    d["log_radon"],
)

@wren function partially_pooled_noncentered(J, county_idx, log_radon)
    @iid alpha_raw ~ WD.Normal(0.0, 1.0) size=J
    mu_alpha ~ WD.Normal(0.0, 10.0)
    sigma_alpha ~ WD.HalfNormal(0.0, 1.0)
    sigma_y ~ WD.HalfNormal(0.0, 1.0)
    alpha = mu_alpha .+ sigma_alpha .* alpha_raw
    mu = alpha[county_idx]
    @batch for i in eachindex(log_radon)
        @observe log_radon[i] ~ WD.Normal(mu[i], sigma_y)
    end
    return nothing
end
partially_pooled_noncentered(d::AbstractDict) =
    partially_pooled_noncentered(d["J"], d["county_idx"], d["log_radon"])

@wren function variable_intercept_noncentered(J, county_idx, floor_measure, log_radon)
    @iid alpha_raw ~ WD.Normal(0.0, 1.0) size=J
    beta ~ WD.Normal(0.0, 10.0)
    mu_alpha ~ WD.Normal(0.0, 10.0)
    sigma_alpha ~ WD.HalfNormal(0.0, 1.0)
    sigma_y ~ WD.HalfNormal(0.0, 1.0)
    alpha = mu_alpha .+ sigma_alpha .* alpha_raw
    mu = alpha[county_idx] .+ floor_measure .* beta
    @batch for i in eachindex(log_radon)
        @observe log_radon[i] ~ WD.Normal(mu[i], sigma_y)
    end
    return nothing
end
variable_intercept_noncentered(d::AbstractDict) = variable_intercept_noncentered(
    d["J"],
    d["county_idx"],
    d["floor_measure"],
    d["log_radon"],
)

@wren function variable_slope_noncentered(J, county_idx, floor_measure, log_radon)
    alpha ~ WD.Normal(0.0, 10.0)
    @iid beta_raw ~ WD.Normal(0.0, 1.0) size=J
    mu_beta ~ WD.Normal(0.0, 10.0)
    sigma_beta ~ WD.HalfNormal(0.0, 1.0)
    sigma_y ~ WD.HalfNormal(0.0, 1.0)
    beta = mu_beta .+ sigma_beta .* beta_raw
    mu = alpha .+ floor_measure .* beta[county_idx]
    @batch for i in eachindex(log_radon)
        @observe log_radon[i] ~ WD.Normal(mu[i], sigma_y)
    end
    return nothing
end
variable_slope_noncentered(d::AbstractDict) =
    variable_slope_noncentered(d["J"], d["county_idx"], d["floor_measure"], d["log_radon"])

@wren function variable_intercept_slope_noncentered(J, county_idx, floor_measure, log_radon)
    sigma_y ~ WD.HalfNormal(0.0, 1.0)
    sigma_alpha ~ WD.HalfNormal(0.0, 1.0)
    sigma_beta ~ WD.HalfNormal(0.0, 1.0)
    @iid alpha_raw ~ WD.Normal(0.0, 1.0) size=J
    @iid beta_raw ~ WD.Normal(0.0, 1.0) size=J
    mu_alpha ~ WD.Normal(0.0, 10.0)
    mu_beta ~ WD.Normal(0.0, 10.0)
    alpha = mu_alpha .+ sigma_alpha .* alpha_raw
    beta = mu_beta .+ sigma_beta .* beta_raw
    mu = alpha[county_idx] .+ floor_measure .* beta[county_idx]
    @batch for i in eachindex(log_radon)
        @observe log_radon[i] ~ WD.Normal(mu[i], sigma_y)
    end
    return nothing
end
variable_intercept_slope_noncentered(d::AbstractDict) =
    variable_intercept_slope_noncentered(
        d["J"],
        d["county_idx"],
        d["floor_measure"],
        d["log_radon"],
    )

# radon_mn-radon_pooled
const pooled_mn = pooled(data_mn)
# radon_all-radon_pooled
const pooled_all = pooled(data_all)
# radon_mn-radon_county_intercept
const county_intercept_mn = county_intercept(data_mn)
# radon_all-radon_county_intercept
const county_intercept_all = county_intercept(data_all)
# radon_mn-radon_hierarchical_intercept_noncentered
const hierarchical_intercept_noncentered_mn = hierarchical_intercept_noncentered(data_mn)
# radon_all-radon_hierarchical_intercept_noncentered
const hierarchical_intercept_noncentered_all = hierarchical_intercept_noncentered(data_all)
# radon_mn-radon_partially_pooled_noncentered
const partially_pooled_noncentered_mn = partially_pooled_noncentered(data_mn)
# radon_all-radon_partially_pooled_noncentered
const partially_pooled_noncentered_all = partially_pooled_noncentered(data_all)
# radon_mn-radon_variable_intercept_noncentered
const variable_intercept_noncentered_mn = variable_intercept_noncentered(data_mn)
# radon_all-radon_variable_intercept_noncentered
const variable_intercept_noncentered_all = variable_intercept_noncentered(data_all)
# radon_mn-radon_variable_slope_noncentered
const variable_slope_noncentered_mn = variable_slope_noncentered(data_mn)
# radon_all-radon_variable_slope_noncentered
const variable_slope_noncentered_all = variable_slope_noncentered(data_all)
# radon_mn-radon_variable_intercept_slope_noncentered
const variable_intercept_slope_noncentered_mn =
    variable_intercept_slope_noncentered(data_mn)
# radon_all-radon_variable_intercept_slope_noncentered
const variable_intercept_slope_noncentered_all =
    variable_intercept_slope_noncentered(data_all)

end
