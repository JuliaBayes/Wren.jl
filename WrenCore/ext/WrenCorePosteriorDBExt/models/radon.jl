# PosteriorDB: the radon models. Most models are defined once and bound to both the
# Minnesota dataset (radon_mn) and the full dataset (radon_all). radon_county uses its own
# dataset (radon_mod).
module Radon

using PosteriorDB
using WrenCore: @wren
using WrenDists: WrenDists as WD

# All radon_mn and radon_all posteriors share one of these two datasets, so any posterior
# name that uses the right dataset will do here.
function load_data(name)
    pdb = PosteriorDB.database()
    return PosteriorDB.load(PosteriorDB.dataset(PosteriorDB.posterior(pdb, name)))
end
const data_mn = load_data("radon_mn-radon_pooled")
const data_all = load_data("radon_all-radon_pooled")
const data_mod = load_data("radon_mod-radon_county")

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

@wren function hierarchical_intercept_centered(
    J,
    county_idx,
    log_uppm,
    floor_measure,
    log_radon,
)
    @iid alpha ~ WD.Flat() size=J
    @iid beta ~ WD.Normal(0.0, 10.0) size=2
    mu_alpha ~ WD.Normal(0.0, 10.0)
    sigma_alpha ~ WD.HalfNormal(0.0, 1.0)
    sigma_y ~ WD.HalfNormal(0.0, 1.0)
    @observe @iid alpha ~ WD.Normal(mu_alpha, sigma_alpha) size=J
    mu = alpha[county_idx] .+ beta[1] .* log_uppm .+ beta[2] .* floor_measure
    @batch for i in eachindex(log_radon)
        @observe log_radon[i] ~ WD.Normal(mu[i], sigma_y)
    end
    return nothing
end
hierarchical_intercept_centered(d::AbstractDict) = hierarchical_intercept_centered(
    d["J"],
    d["county_idx"],
    d["log_uppm"],
    d["floor_measure"],
    d["log_radon"],
)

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
    @track alpha = mu_alpha .+ sigma_alpha .* alpha_raw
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

@wren function partially_pooled_centered(J, county_idx, log_radon)
    @iid alpha ~ WD.Flat() size=J
    mu_alpha ~ WD.Normal(0.0, 10.0)
    sigma_alpha ~ WD.HalfNormal(0.0, 1.0)
    sigma_y ~ WD.HalfNormal(0.0, 1.0)
    @observe @iid alpha ~ WD.Normal(mu_alpha, sigma_alpha) size=J
    mu = alpha[county_idx]
    @batch for i in eachindex(log_radon)
        @observe log_radon[i] ~ WD.Normal(mu[i], sigma_y)
    end
    return nothing
end
partially_pooled_centered(d::AbstractDict) =
    partially_pooled_centered(d["J"], d["county_idx"], d["log_radon"])

@wren function partially_pooled_noncentered(J, county_idx, log_radon)
    @iid alpha_raw ~ WD.Normal(0.0, 1.0) size=J
    mu_alpha ~ WD.Normal(0.0, 10.0)
    sigma_alpha ~ WD.HalfNormal(0.0, 1.0)
    sigma_y ~ WD.HalfNormal(0.0, 1.0)
    @track alpha = mu_alpha .+ sigma_alpha .* alpha_raw
    mu = alpha[county_idx]
    @batch for i in eachindex(log_radon)
        @observe log_radon[i] ~ WD.Normal(mu[i], sigma_y)
    end
    return nothing
end
partially_pooled_noncentered(d::AbstractDict) =
    partially_pooled_noncentered(d["J"], d["county_idx"], d["log_radon"])

@wren function variable_intercept_centered(J, county_idx, floor_measure, log_radon)
    @iid alpha ~ WD.Flat() size=J
    beta ~ WD.Normal(0.0, 10.0)
    mu_alpha ~ WD.Normal(0.0, 10.0)
    sigma_alpha ~ WD.HalfNormal(0.0, 1.0)
    sigma_y ~ WD.HalfNormal(0.0, 1.0)
    @observe @iid alpha ~ WD.Normal(mu_alpha, sigma_alpha) size=J
    mu = alpha[county_idx] .+ beta .* floor_measure
    @batch for i in eachindex(log_radon)
        @observe log_radon[i] ~ WD.Normal(mu[i], sigma_y)
    end
    return nothing
end
variable_intercept_centered(d::AbstractDict) =
    variable_intercept_centered(d["J"], d["county_idx"], d["floor_measure"], d["log_radon"])

@wren function variable_intercept_noncentered(J, county_idx, floor_measure, log_radon)
    @iid alpha_raw ~ WD.Normal(0.0, 1.0) size=J
    beta ~ WD.Normal(0.0, 10.0)
    mu_alpha ~ WD.Normal(0.0, 10.0)
    sigma_alpha ~ WD.HalfNormal(0.0, 1.0)
    sigma_y ~ WD.HalfNormal(0.0, 1.0)
    @track alpha = mu_alpha .+ sigma_alpha .* alpha_raw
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

@wren function variable_slope_centered(J, county_idx, floor_measure, log_radon)
    alpha ~ WD.Normal(0.0, 10.0)
    @iid beta ~ WD.Flat() size=J
    mu_beta ~ WD.Normal(0.0, 10.0)
    sigma_beta ~ WD.HalfNormal(0.0, 1.0)
    sigma_y ~ WD.HalfNormal(0.0, 1.0)
    @observe @iid beta ~ WD.Normal(mu_beta, sigma_beta) size=J
    mu = alpha .+ beta[county_idx] .* floor_measure
    @batch for i in eachindex(log_radon)
        @observe log_radon[i] ~ WD.Normal(mu[i], sigma_y)
    end
    return nothing
end
variable_slope_centered(d::AbstractDict) =
    variable_slope_centered(d["J"], d["county_idx"], d["floor_measure"], d["log_radon"])

@wren function variable_slope_noncentered(J, county_idx, floor_measure, log_radon)
    alpha ~ WD.Normal(0.0, 10.0)
    @iid beta_raw ~ WD.Normal(0.0, 1.0) size=J
    mu_beta ~ WD.Normal(0.0, 10.0)
    sigma_beta ~ WD.HalfNormal(0.0, 1.0)
    sigma_y ~ WD.HalfNormal(0.0, 1.0)
    @track beta = mu_beta .+ sigma_beta .* beta_raw
    mu = alpha .+ floor_measure .* beta[county_idx]
    @batch for i in eachindex(log_radon)
        @observe log_radon[i] ~ WD.Normal(mu[i], sigma_y)
    end
    return nothing
end
variable_slope_noncentered(d::AbstractDict) =
    variable_slope_noncentered(d["J"], d["county_idx"], d["floor_measure"], d["log_radon"])

@wren function variable_intercept_slope_centered(J, county_idx, floor_measure, log_radon)
    sigma_y ~ WD.HalfNormal(0.0, 1.0)
    sigma_alpha ~ WD.HalfNormal(0.0, 1.0)
    sigma_beta ~ WD.HalfNormal(0.0, 1.0)
    @iid alpha ~ WD.Flat() size=J
    @iid beta ~ WD.Flat() size=J
    mu_alpha ~ WD.Normal(0.0, 10.0)
    mu_beta ~ WD.Normal(0.0, 10.0)
    @observe @iid alpha ~ WD.Normal(mu_alpha, sigma_alpha) size=J
    @observe @iid beta ~ WD.Normal(mu_beta, sigma_beta) size=J
    mu = alpha[county_idx] .+ beta[county_idx] .* floor_measure
    @batch for i in eachindex(log_radon)
        @observe log_radon[i] ~ WD.Normal(mu[i], sigma_y)
    end
    return nothing
end
variable_intercept_slope_centered(d::AbstractDict) = variable_intercept_slope_centered(
    d["J"],
    d["county_idx"],
    d["floor_measure"],
    d["log_radon"],
)

@wren function variable_intercept_slope_noncentered(J, county_idx, floor_measure, log_radon)
    sigma_y ~ WD.HalfNormal(0.0, 1.0)
    sigma_alpha ~ WD.HalfNormal(0.0, 1.0)
    sigma_beta ~ WD.HalfNormal(0.0, 1.0)
    @iid alpha_raw ~ WD.Normal(0.0, 1.0) size=J
    @iid beta_raw ~ WD.Normal(0.0, 1.0) size=J
    mu_alpha ~ WD.Normal(0.0, 10.0)
    mu_beta ~ WD.Normal(0.0, 10.0)
    @track alpha = mu_alpha .+ sigma_alpha .* alpha_raw
    @track beta = mu_beta .+ sigma_beta .* beta_raw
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

@wren function county(county, y, J)
    mu_a ~ WD.Normal(0.0, 1.0)
    sigma_a ~ WD.Uniform(0.0, 100.0)
    sigma_y ~ WD.Uniform(0.0, 100.0)
    @iid a ~ WD.Normal(mu_a, sigma_a) size=J
    y_hat = a[county]
    @batch for i in eachindex(y)
        @observe y[i] ~ WD.Normal(y_hat[i], sigma_y)
    end
    return nothing
end
county(d::AbstractDict) = county(d["county"], d["y"], d["J"])
# radon_mod-radon_county
const county_mod = county(data_mod)

# radon_mn-* posteriors (Minnesota dataset)
module MN
import ..Radon
const pooled = Radon.pooled(Radon.data_mn)
const county_intercept = Radon.county_intercept(Radon.data_mn)
const hierarchical_intercept_centered = Radon.hierarchical_intercept_centered(Radon.data_mn)
const hierarchical_intercept_noncentered =
    Radon.hierarchical_intercept_noncentered(Radon.data_mn)
const partially_pooled_centered = Radon.partially_pooled_centered(Radon.data_mn)
const partially_pooled_noncentered = Radon.partially_pooled_noncentered(Radon.data_mn)
const variable_intercept_centered = Radon.variable_intercept_centered(Radon.data_mn)
const variable_intercept_noncentered = Radon.variable_intercept_noncentered(Radon.data_mn)
const variable_slope_centered = Radon.variable_slope_centered(Radon.data_mn)
const variable_slope_noncentered = Radon.variable_slope_noncentered(Radon.data_mn)
const variable_intercept_slope_centered =
    Radon.variable_intercept_slope_centered(Radon.data_mn)
const variable_intercept_slope_noncentered =
    Radon.variable_intercept_slope_noncentered(Radon.data_mn)
end

# radon_all-* posteriors (full dataset)
module All
import ..Radon
const pooled = Radon.pooled(Radon.data_all)
const county_intercept = Radon.county_intercept(Radon.data_all)
const hierarchical_intercept_centered =
    Radon.hierarchical_intercept_centered(Radon.data_all)
const hierarchical_intercept_noncentered =
    Radon.hierarchical_intercept_noncentered(Radon.data_all)
const partially_pooled_centered = Radon.partially_pooled_centered(Radon.data_all)
const partially_pooled_noncentered = Radon.partially_pooled_noncentered(Radon.data_all)
const variable_intercept_centered = Radon.variable_intercept_centered(Radon.data_all)
const variable_intercept_noncentered = Radon.variable_intercept_noncentered(Radon.data_all)
const variable_slope_centered = Radon.variable_slope_centered(Radon.data_all)
const variable_slope_noncentered = Radon.variable_slope_noncentered(Radon.data_all)
const variable_intercept_slope_centered =
    Radon.variable_intercept_slope_centered(Radon.data_all)
const variable_intercept_slope_noncentered =
    Radon.variable_intercept_slope_noncentered(Radon.data_all)
end

end
