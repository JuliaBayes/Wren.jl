# PosteriorDB: loss_curves-losscurve_sislob
module LossCurve

using LogExpFunctions: logistic
using PosteriorDB
using WrenCore: @wren
using WrenDists: WrenDists as WD

const data = let
    pdb = PosteriorDB.database()
    PosteriorDB.load(
        PosteriorDB.dataset(PosteriorDB.posterior(pdb, "loss_curves-losscurve_sislob")),
    )
end

# Equal to 1 - exp(-(t / theta)^omega), as in the Stan code, but more accurate when (t /
# theta)^omega is small.
growth_factor_weibull(t, omega, theta) = -expm1(-(t / theta)^omega)

# Equal to t^omega / (t^omega + theta^omega), as in the Stan code, but without overflow when
# omega is large.
growth_factor_loglogistic(t, omega, theta) = logistic(omega * log(t / theta))

# The observed losses, with each cohort projected forward from its last observation along
# the growth curve gf. The Stan code multiplies by the step ratio gf[j] / gf[j-1] one step
# at a time, but these ratios cancel out (!), which  means we can really just multiply by
# gf[j] / gf[m] directly, where m is the last observed time step.
function predicted_losses(loss, cohort_id, t_idx, cohort_maxtime, gf)
    T = promote_type(eltype(loss), eltype(gf))
    prediction = zeros(T, length(cohort_maxtime), length(gf))
    prediction[CartesianIndex.(cohort_id, t_idx)] = loss
    for (i, m) in enumerate(cohort_maxtime)
        prediction[i, (m+1):end] = prediction[i, m] .* gf[(m+1):end] ./ gf[m]
    end
    return prediction
end

@wren function losscurve_sislob(
    loss,
    cohort_id,
    t_idx,
    t_value,
    premium,
    cohort_maxtime,
    growth_factor,
)
    mu_LR ~ WD.Normal(0.0, 0.5)
    sd_LR ~ WD.LogNormal(0.0, 0.5)
    @iid LR ~ WD.LogNormal(mu_LR, sd_LR) size=length(premium)
    loss_sd ~ WD.LogNormal(0.0, 0.7)
    omega ~ WD.LogNormal(0.0, 0.5)
    theta ~ WD.LogNormal(0.0, 0.5)
    @track gf = growth_factor.(t_value, omega, theta)
    @track lm = LR[cohort_id] .* premium[cohort_id] .* gf[t_idx]
    sigma = loss_sd .* premium[cohort_id]
    @batch for i in eachindex(loss)
        @observe loss[i] ~ WD.Normal(lm[i], sigma[i])
    end

    @track loss_sample = (LR .* premium) .* gf'
    @track step_ratio = [1; gf[2:end] ./ gf[1:(end-1)]]
    @track loss_prediction = predicted_losses(loss, cohort_id, t_idx, cohort_maxtime, gf)
    @track mu_LR_exp = exp(mu_LR)
    @track ppc_minLR = minimum(LR)
    @track ppc_maxLR = maximum(LR)
    @track ppc_EFC = sum(
        loss_prediction[i, end] - loss_prediction[i, cohort_maxtime[i]] for
        i in eachindex(cohort_maxtime)
    )
end

const model = losscurve_sislob(
    data["loss"],
    data["cohort_id"],
    data["t_idx"],
    data["t_value"],
    data["premium"],
    data["cohort_maxtime"],
    data["growthmodel_id"] == 1 ? growth_factor_weibull : growth_factor_loglogistic,
)

end
