# PosteriorDB: GLMM_data-GLMM1_model
module GLMM1

using PosteriorDB
using WrenCore: @wren
using WrenDists: WrenDists as WD

const data = let
    pdb = PosteriorDB.database()
    PosteriorDB.load(
        PosteriorDB.dataset(PosteriorDB.posterior(pdb, "GLMM_data-GLMM1_model")),
    )
end

@wren function glmm1_model(obs, obssite, nsite, nyear)
    mu_alpha ~ WD.Normal(0.0, 10.0)
    sd_alpha ~ WD.Uniform(0.0, 5.0)
    @iid alpha ~ WD.Normal(mu_alpha, sd_alpha) size=nsite
    # log_lambda[t, s] is the same for every year t.
    @track log_lambda = repeat(alpha', nyear)
    log_lambda_obs = alpha[obssite]
    @batch for i in eachindex(obs)
        @observe obs[i] ~ WD.PoissonLog(log_lambda_obs[i])
    end
    return nothing
end

const model = glmm1_model(data["obs"], data["obssite"], data["nsite"], data["nyear"])

end
