# PosteriorDB: irt_2pl-irt_2pl, sat-hier_2pl, lsat_data-lsat_model, and the latent
# regression models fims_Aus_Jpn_irt-2pl_latent_reg_irt, science_irt-grsm_latent_reg_irt
# and timssAusTwn_irt-gpcm_latent_reg_irt.
# Deviations: sat-hier_2pl's `lkj_corr_cholesky(4)` prior is written as the equivalent
# `Beta(4, 4)` prior on `(rho + 1) / 2`. The latent regression models' responses are shifted
# from `0:m` to `1:(m + 1)` so that they can be observed as `Categorical`.
module IRT

using PosteriorDB
using LinearAlgebra: LinearAlgebra
using LogExpFunctions: softmax
using Statistics: mean, std
using WrenCore: @wren
using WrenDists: WrenDists as WD

load_data(name) = PosteriorDB.load(
    PosteriorDB.dataset(PosteriorDB.posterior(PosteriorDB.database(), name)),
)

@wren function irt_2pl_model(y, I, J)
    sigma_theta ~ WD.HalfCauchy(0.0, 2.0)
    @iid theta ~ WD.Normal(0.0, sigma_theta) size=J
    sigma_a ~ WD.HalfCauchy(0.0, 2.0)
    @iid a ~ WD.LogNormal(0.0, sigma_a) size=I
    mu_b ~ WD.Normal(0.0, 5.0)
    sigma_b ~ WD.HalfCauchy(0.0, 2.0)
    @iid b ~ WD.Normal(mu_b, sigma_b) size=I
    # y[i, j] is person j's response to item i
    logit_p = a .* (theta' .- b)
    @batch for n in eachindex(y)
        @observe y[n] ~ WD.BernoulliLogit(logit_p[n])
    end
    return nothing
end

@wren function hier_2pl_model(y, ii, jj, I, J)
    @iid theta ~ WD.Normal(0.0, 1.0) size=J
    mu1 ~ WD.Normal(0.0, 1.0)
    mu2 ~ WD.Normal(0.0, 5.0)
    tau1 ~ WD.Exponential(1 / 0.1)
    tau2 ~ WD.Exponential(1 / 0.1)
    rho_unit ~ WD.Beta(4.0, 4.0)
    @track rho = 2 * rho_unit - 1
    # diag_pre_multiply(tau, L_Omega)
    L_Sigma = [
        tau1 zero(tau1)
        tau2*rho tau2*sqrt(1 - rho^2)
    ]
    @iid xi ~ WD.MvNormalScale([mu1, mu2], L_Sigma) size=I
    @track alpha = exp.(xi[1, :])
    @track beta = xi[2, :]
    logit_p = alpha[ii] .* (theta[jj] .- beta[ii])
    @batch for n in eachindex(y)
        @observe y[n] ~ WD.BernoulliLogit(logit_p[n])
    end
    return nothing
end

# The latent regression models centre the person covariates (except the intercept) and
# divide them by twice their standard deviation. The Stan source means to divide binary
# covariates by their range instead, but an operator precedence bug stops it; we match
# what it actually does.
function covariate_scales(W)
    return [k == 1 ? 1.0 : 2 * std(W[:, k]) for k in axes(W, 2)]
end
function adjusted_covariates(W)
    centres = [k == 1 ? 0.0 : mean(W[:, k]) for k in axes(W, 2)]
    return (W .- centres') ./ covariate_scales(W)'
end

@wren function latent_reg_2pl_model(y, ii, jj, W, W_adj, scales, I, K)
    @iid alpha ~ WD.LogNormal(1.0, 1.0) size=I
    @iid beta_free ~ WD.Normal(0.0, 3.0) size=(I - 1)
    # Stan gives all of beta a normal(0, 3) prior, including the last element.
    beta_last = -sum(beta_free)
    @observe beta_last ~ WD.Normal(0.0, 3.0)
    @track beta = [beta_free; beta_last]
    @iid lambda_adj ~ WD.TDist(3.0, 0.0, 1.0) size=K
    theta ~ WD.MvNormalScale(W_adj * lambda_adj, LinearAlgebra.I)
    logit_p = alpha[ii] .* theta[jj] .- beta[ii]
    @batch for n in eachindex(y)
        @observe y[n] ~ WD.BernoulliLogit(logit_p[n])
    end
    @track lambda = let
        slopes = lambda_adj[2:K] ./ scales[2:K]
        [W_adj[1, :]' * lambda_adj - W[1, 2:K]' * slopes; slopes]
    end
    return nothing
end

@wren function latent_reg_grsm_model(y, ii, jj, W_adj, I, m)
    @iid alpha ~ WD.LogNormal(1.0, 1.0) size=I
    @iid beta_free ~ WD.Normal(0.0, 3.0) size=(I - 1)
    @iid kappa_free ~ WD.Normal(0.0, 3.0) size=(m - 1)
    # Stan gives all of beta and kappa normal(0, 3) priors, including their last elements.
    beta_last = -sum(beta_free)
    @observe beta_last ~ WD.Normal(0.0, 3.0)
    kappa_last = -sum(kappa_free)
    @observe kappa_last ~ WD.Normal(0.0, 3.0)
    @track beta = [beta_free; beta_last]
    @track kappa = [kappa_free; kappa_last]
    @iid lambda_adj ~ WD.TDist(3.0, 0.0, 1.0) size=size(W_adj, 2)
    theta ~ WD.MvNormalScale(W_adj * lambda_adj, LinearAlgebra.I)
    # Response n is in category k with probability proportional to exp(scores[k, n]).
    steps = (theta[jj] .* alpha[ii] .- beta[ii])' .- kappa
    probs = softmax([zeros(1, length(y)); cumsum(steps; dims=1)]; dims=1)
    @batch for n in eachindex(y)
        @observe y[n] ~ WD.Categorical(probs[:, n])
    end
    return nothing
end

@wren function latent_reg_gpcm_model(y, ii, jj, W, W_adj, scales, m, pos, I, K)
    @iid alpha ~ WD.LogNormal(1.0, 1.0) size=I
    @iid beta_free ~ WD.Normal(0.0, 3.0) size=(sum(m) - 1)
    # Stan gives all of beta a normal(0, 3) prior, including the last element.
    beta_last = -sum(beta_free)
    @observe beta_last ~ WD.Normal(0.0, 3.0)
    @track beta = [beta_free; beta_last]
    @iid lambda_adj ~ WD.TDist(3.0, 0.0, 1.0) size=K
    theta ~ WD.MvNormalScale(W_adj * lambda_adj, LinearAlgebra.I)
    eta = theta[jj] .* alpha[ii]
    # Item i has m[i] steps, whose parameters are beta[pos[i]:(pos[i] + m[i] - 1)].
    for n in eachindex(y)
        steps = eta[n] .- beta[pos[ii[n]]:(pos[ii[n]]+m[ii[n]]-1)]
        @observe y[n] ~ WD.Categorical(softmax([zero(eta[n]); cumsum(steps)]))
    end
    @track lambda = let
        slopes = lambda_adj[2:K] ./ scales[2:K]
        [W_adj[1, :]' * lambda_adj - W[1, 2:K]' * slopes; slopes]
    end
    return nothing
end

@wren function lsat_model(r, T, N)
    @iid alpha ~ WD.Normal(0.0, 100.0) size=T
    @iid theta ~ WD.Normal(0.0, 1.0) size=N
    beta ~ WD.HalfNormal(0.0, 100.0)
    # r[k, j] is student j's response to question k
    logit_p = beta .* theta' .- alpha
    @batch for n in eachindex(r)
        @observe r[n] ~ WD.BernoulliLogit(logit_p[n])
    end
    @track a = alpha .- mean(alpha)
    return nothing
end

const irt_2pl = let
    data = load_data("irt_2pl-irt_2pl")
    irt_2pl_model(data["y"], data["I"], data["J"])
end

const sat = let
    data = load_data("sat-hier_2pl")
    hier_2pl_model(data["y"], data["ii"], data["jj"], data["I"], data["J"])
end

const fims = let
    data = load_data("fims_Aus_Jpn_irt-2pl_latent_reg_irt")
    W = data["W"]
    latent_reg_2pl_model(
        data["y"],
        data["ii"],
        data["jj"],
        W,
        adjusted_covariates(W),
        covariate_scales(W),
        data["I"],
        data["K"],
    )
end

const science = let
    data = load_data("science_irt-grsm_latent_reg_irt")
    y = data["y"]
    latent_reg_grsm_model(
        y .+ 1,
        data["ii"],
        data["jj"],
        adjusted_covariates(data["W"]),
        data["I"],
        maximum(y),
    )
end

const timss = let
    data = load_data("timssAusTwn_irt-gpcm_latent_reg_irt")
    y, ii, I, W = data["y"], data["ii"], data["I"], data["W"]
    # m[i] is the maximum response to item i, and pos[i] is the position of item i's first
    # step parameter in beta.
    m = [maximum(y[ii .== i]) for i in 1:I]
    pos = cumsum([1; m[1:(end-1)]])
    latent_reg_gpcm_model(
        y .+ 1,
        ii,
        data["jj"],
        W,
        adjusted_covariates(W),
        covariate_scales(W),
        m,
        pos,
        I,
        data["K"],
    )
end

const lsat = let
    data = load_data("lsat_data-lsat_model")
    # Each of the R response patterns is shared by students (culm[i - 1] + 1):culm[i].
    counts = diff([0; data["culm"]])
    r = reduce(
        hcat,
        (data["response"][i, :] for i in eachindex(counts) for _ in 1:counts[i]),
    )
    lsat_model(r, data["T"], data["N"])
end

end
