# PosteriorDB: normal_2-normal_mixture, normal_5-normal_mixture_k and
# low_dim_gauss_mix_collapse-low_dim_gauss_mix_collapse
module Mixtures

using PosteriorDB
using LogExpFunctions: logaddexp, logsumexp
using WrenCore: @wren, logdensityof
using WrenDists: WrenDists as WD

load_data(name) = PosteriorDB.load(
    PosteriorDB.dataset(PosteriorDB.posterior(PosteriorDB.database(), name)),
)

@wren function normal_mixture(y)
    theta ~ WD.Uniform(0.0, 1.0)
    @iid mu ~ WD.Normal(0.0, 10.0) size=2
    for n in eachindex(y)
        @addloglikelihood logaddexp(
            log(theta) + logdensityof(WD.Normal(mu[1], 1.0), y[n]),
            log1p(-theta) + logdensityof(WD.Normal(mu[2], 1.0), y[n]),
        )
    end
    return nothing
end

@wren function normal_mixture_k(y, K)
    theta ~ WD.Dirichlet(ones(K))
    @iid mu ~ WD.Normal(0.0, 10.0) size=K
    @iid sigma ~ WD.Uniform(0.0, 10.0) size=K
    for n in eachindex(y)
        @addloglikelihood logsumexp(
            log.(theta) .+ logdensityof.(WD.Normal.(mu, sigma), y[n]),
        )
    end
    return nothing
end

@wren function gauss_mix_collapse(y)
    @iid sigma ~ WD.HalfNormal(0.0, 2.0) size=2
    @iid mu ~ WD.Normal(0.0, 2.0) size=2
    theta ~ WD.Beta(5.0, 5.0)
    for n in eachindex(y)
        @addloglikelihood logaddexp(
            log(theta) + logdensityof(WD.Normal(mu[1], sigma[1]), y[n]),
            log1p(-theta) + logdensityof(WD.Normal(mu[2], sigma[2]), y[n]),
        )
    end
    return nothing
end

const normal_2 = normal_mixture(load_data("normal_2-normal_mixture")["y"])
const normal_5 = let
    data = load_data("normal_5-normal_mixture_k")
    normal_mixture_k(data["y"], data["K"])
end
const low_dim_gauss_mix_collapse = gauss_mix_collapse(
    load_data("low_dim_gauss_mix_collapse-low_dim_gauss_mix_collapse")["y"],
)

end
