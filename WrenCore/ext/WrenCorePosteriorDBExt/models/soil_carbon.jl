# PosteriorDB: soil_carbon-soil_incubation
# Deviations: Stan solves the ODE numerically, but it is linear, so we use the closed-form
# solution instead.
module SoilCarbon

using PosteriorDB
using WrenCore: @wren
using WrenDists: WrenDists as WD

const data = let
    pdb = PosteriorDB.database()
    PosteriorDB.load(
        PosteriorDB.dataset(PosteriorDB.posterior(pdb, "soil_carbon-soil_incubation")),
    )
end

# Total CO2 evolved by time `t`, i.e. `totalC_t0` minus the carbon remaining in both pools.
# The ODE's eigenvalues are `-mean_rate ± gap`, and the terms are arranged so that
# `exp(-mean_rate*t)` underflowing can't meet `cosh(gap*t)` overflowing.
function evolved_CO2(t, totalC_t0, gamma, k1, k2, alpha21, alpha12)
    mean_rate = (k1 + k2) / 2
    gap = sqrt(((k1 - k2) / 2)^2 + alpha12 * alpha21 * k1 * k2)
    slope =
        -k1 * gamma - k2 * (1 - gamma) + alpha21 * k1 * gamma + alpha12 * k2 * (1 - gamma)
    x = gap * t
    # exp(-mean_rate*t) * cosh(gap*t) = slow * (1 + fast) / 2
    slow = exp((gap - mean_rate) * t)
    fast = exp(-2x)
    # exp(-gap*t) * sinh(gap*t) / gap, using its Taylor series when `gap*t` is tiny
    scaled_sinh = abs(x) < 1e-4 ? t * (1 - x + 2x^2 / 3 - x^3 / 3) : -expm1(-2x) / (2gap)
    return totalC_t0 * (1 - slow * ((1 + fast) / 2 + (slope + mean_rate) * scaled_sinh))
end

@wren function soil_incubation(ts, eCO2mean, totalC_t0, t0)
    k1 ~ WD.HalfNormal(0.0, 1.0)
    k2 ~ WD.HalfNormal(0.0, 1.0)
    alpha21 ~ WD.HalfNormal(0.0, 1.0)
    alpha12 ~ WD.HalfNormal(0.0, 1.0)
    gamma ~ WD.Beta(10.0, 1.0)
    sigma ~ WD.HalfCauchy(0.0, 1.0)
    @track eCO2_hat = evolved_CO2.(ts .- t0, totalC_t0, gamma, k1, k2, alpha21, alpha12)
    @batch for t in eachindex(ts)
        @observe eCO2mean[t] ~ WD.Normal(eCO2_hat[t], sigma)
    end
    return nothing
end

const model = soil_incubation(data["ts"], data["eCO2mean"], data["totalC_t0"], data["t0"])

end
