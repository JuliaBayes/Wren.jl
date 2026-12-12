# PosteriorDB: irt_2pl-irt_2pl and lsat_data-lsat_model.
module IRT

using PosteriorDB
using Statistics: mean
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
