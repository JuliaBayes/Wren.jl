module Mixtures

using PosteriorDB
using WrenCore: @wren
using WrenDists

load_data(name) = PosteriorDB.load(
    PosteriorDB.dataset(PosteriorDB.posterior(PosteriorDB.database(), name)),
)

@wren function normal_mixture(N)
    theta ~ Uniform()
    @iid mu ~ Normal(0.0, 10.0) size=2
    @iid y ~ Mixture([theta, 1 - theta], Normal, mu) size=N
end

@wren function normal_mixture_k(N, K)
    theta ~ Dirichlet(ones(K))
    @iid mu ~ Normal(0.0, 10.0) size=K
    @iid sigma ~ Uniform(0.0, 10.0) size=K
    @iid y ~ Mixture(theta, Normal, mu, sigma) size=N
end

@wren function gauss_mix_collapse(N)
    @iid mu ~ Normal(0.0, 2.0) size=2
    @iid sigma ~ HalfNormal(0.0, 2.0) size=2
    theta ~ Beta(5.0, 5.0)
    @iid y ~ Mixture([theta, 1 - theta], Normal, mu, sigma) size=N
end

const normal_2 = let y = load_data("normal_2-normal_mixture")["y"]
    normal_mixture(length(y)) | (; y)
end
const normal_5 = let data = load_data("normal_5-normal_mixture_k")
    normal_mixture_k(length(data["y"]), data["K"]) | (; y=data["y"])
end
const gauss_mix =
    let y = load_data("low_dim_gauss_mix_collapse-low_dim_gauss_mix_collapse")["y"]
        gauss_mix_collapse(length(y)) | (; y)
    end

end
