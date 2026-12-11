# PosteriorDB: mcycle_splines-accel_splines and mcycle_gp-accel_gp. Both are brms
# distributional regressions on the motorcycle acceleration data, where the mean and the
# log standard deviation are each modelled with splines or an approximate Gaussian process.
module Mcycle

using PosteriorDB
using WrenCore: @wren
using WrenDists: WrenDists as WD

load_data(name) = PosteriorDB.load(
    PosteriorDB.dataset(PosteriorDB.posterior(PosteriorDB.database(), name)),
)

@wren function accel_splines(Y, Xs, Zs_1_1, Xs_sigma, Zs_sigma_1_1, prior_only)
    Intercept ~ WD.TDist(3.0, -13.0, 36.0)
    @iid bs ~ WD.Flat() size=size(Xs, 2)
    @iid zs_1_1 ~ WD.Normal(0.0, 1.0) size=size(Zs_1_1, 2)
    sds_1_1 ~ WD.HalfTDist(3.0, 0.0, 36.0)
    Intercept_sigma ~ WD.TDist(3.0, 0.0, 10.0)
    @iid bs_sigma ~ WD.Flat() size=size(Xs_sigma, 2)
    @iid zs_sigma_1_1 ~ WD.Normal(0.0, 1.0) size=size(Zs_sigma_1_1, 2)
    sds_sigma_1_1 ~ WD.HalfTDist(3.0, 0.0, 36.0)
    @track s_1_1 = sds_1_1 .* zs_1_1
    @track s_sigma_1_1 = sds_sigma_1_1 .* zs_sigma_1_1
    if prior_only == 0
        mu = Intercept .+ Xs * bs .+ Zs_1_1 * s_1_1
        sigma = exp.(Intercept_sigma .+ Xs_sigma * bs_sigma .+ Zs_sigma_1_1 * s_sigma_1_1)
        @batch for n in eachindex(Y)
            @observe Y[n] ~ WD.Normal(mu[n], sigma[n])
        end
    end
    @track b_Intercept = Intercept
    @track b_sigma_Intercept = Intercept_sigma
    return nothing
end

# brms' Hilbert space approximate GP: the basis functions `X` are weighted by the square
# root of the squared exponential kernel's spectral density at `slambda`.
function approx_gp(X, sdgp, lscale, zgp, slambda)
    diag_spd = sdgp .* sqrt(sqrt(2pi) * lscale) .* exp.(-0.25 * lscale^2 .* slambda .^ 2)
    return X * (diag_spd .* zgp)
end

@wren function accel_gp(Y, Xgp_1, slambda_1, Xgp_sigma_1, slambda_sigma_1, prior_only)
    Intercept ~ WD.TDist(3.0, -13.0, 36.0)
    sdgp_1 ~ WD.HalfTDist(3.0, 0.0, 36.0)
    lscale_1 ~ WD.InverseGamma(1.124909, 0.0177)
    @iid zgp_1 ~ WD.Normal(0.0, 1.0) size=size(Xgp_1, 2)
    Intercept_sigma ~ WD.TDist(3.0, 0.0, 10.0)
    sdgp_sigma_1 ~ WD.HalfTDist(3.0, 0.0, 36.0)
    lscale_sigma_1 ~ WD.InverseGamma(1.124909, 0.0177)
    @iid zgp_sigma_1 ~ WD.Normal(0.0, 1.0) size=size(Xgp_sigma_1, 2)
    if prior_only == 0
        mu = Intercept .+ approx_gp(Xgp_1, sdgp_1, lscale_1, zgp_1, slambda_1)
        sigma = exp.(
            Intercept_sigma .+ approx_gp(
                Xgp_sigma_1,
                sdgp_sigma_1,
                lscale_sigma_1,
                zgp_sigma_1,
                slambda_sigma_1,
            ),
        )
        @batch for n in eachindex(Y)
            @observe Y[n] ~ WD.Normal(mu[n], sigma[n])
        end
    end
    @track b_Intercept = Intercept
    @track b_sigma_Intercept = Intercept_sigma
    return nothing
end

const splines = let
    data = load_data("mcycle_splines-accel_splines")
    accel_splines(
        data["Y"],
        data["Xs"],
        data["Zs_1_1"],
        data["Xs_sigma"],
        data["Zs_sigma_1_1"],
        data["prior_only"],
    )
end
const gp = let
    data = load_data("mcycle_gp-accel_gp")
    # The GPs are one-dimensional, so slambda is a vector.
    accel_gp(
        data["Y"],
        data["Xgp_1"],
        vec(data["slambda_1"]),
        data["Xgp_sigma_1"],
        vec(data["slambda_sigma_1"]),
        data["prior_only"],
    )
end

end
