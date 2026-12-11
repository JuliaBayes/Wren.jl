# PosteriorDB: loss_curves-losscurve_sislob
module LossCurve

using PosteriorDB
using WrenCore: @wren
using WrenDists: WrenDists as WD

const data = let
    pdb = PosteriorDB.database()
    PosteriorDB.load(
        PosteriorDB.dataset(PosteriorDB.posterior(pdb, "loss_curves-losscurve_sislob")),
    )
end

growth_factor_weibull(t, omega, theta) = 1 - exp(-(t / theta)^omega)
growth_factor_loglogistic(t, omega, theta) = t^omega / (t^omega + theta^omega)

function step_ratios(gf, t_idx, n_cohort)
    n_time = length(gf)
    ratio = [one(eltype(gf)); gf[t_idx[2:n_time]] ./ gf[t_idx[1:(n_time-1)]]]
    return repeat(ratio', n_cohort)
end

# The observed losses, projected forward from each cohort's last observation.
function predicted_losses(loss, cohort_id, t_idx, cohort_maxtime, step_ratio)
    prediction = zeros(promote_type(eltype(loss), eltype(step_ratio)), size(step_ratio))
    for i in eachindex(loss)
        prediction[cohort_id[i], t_idx[i]] = loss[i]
    end
    for i in axes(prediction, 1), j in (cohort_maxtime[i]+1):size(prediction, 2)
        prediction[i, j] = prediction[i, j-1] * step_ratio[i, j]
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
    @track step_ratio = step_ratios(gf, t_idx, length(premium))
    @track loss_prediction =
        predicted_losses(loss, cohort_id, t_idx, cohort_maxtime, step_ratio)
    @track mu_LR_exp = exp(mu_LR)
    @track ppc_minLR = minimum(LR)
    @track ppc_maxLR = maximum(LR)
    @track ppc_EFC = sum(
        loss_prediction[i, end] - loss_prediction[i, cohort_maxtime[i]] for
        i in eachindex(cohort_maxtime)
    )
    return nothing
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
