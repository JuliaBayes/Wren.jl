# PosteriorDB: mnist_100-nn_rbm1bJ10, a neural network with one hidden layer of tanh units.
module MNIST

using PosteriorDB
using LogExpFunctions: softmax
using WrenCore: @wren
using WrenDists: WrenDists as WD

const data = let
    pdb = PosteriorDB.database()
    PosteriorDB.load(
        PosteriorDB.dataset(PosteriorDB.posterior(pdb, "mnist_100-nn_rbm1bJ10")),
    )
end

@wren function rbm_model(y, x, M, K, J, nu_alpha, s2_0_alpha, nu_beta, s2_0_beta)
    sigma2_alpha ~ WD.InverseGamma(nu_alpha / 2, nu_alpha * s2_0_alpha / 2)
    sigma2_beta ~ WD.InverseGamma(nu_beta / 2, nu_beta * s2_0_beta / 2)
    @iid alpha ~ WD.Normal(0.0, sqrt(sigma2_alpha)) size=(M, J)
    @iid beta ~ WD.Normal(0.0, sqrt(sigma2_beta)) size=(J, K - 1)
    @iid alpha1 ~ WD.Normal(0.0, 1.0) size=J
    @iid beta1 ~ WD.Normal(0.0, 1.0) size=(K - 1)
    hidden = tanh.(alpha1' .+ x * alpha)
    # The first category's logit is fixed to 1.
    v = hcat(ones(size(x, 1)), beta1' .+ hidden * beta)
    probs = softmax(v; dims=2)
    @batch for n in eachindex(y)
        @observe y[n] ~ WD.Categorical(probs[n, :])
    end
    return nothing
end

const model = let
    M = data["M"]
    J = 10
    nu_alpha = 0.5
    nu_beta = 0.5
    s2_0_alpha = (0.05 / M^(1 / nu_alpha))^2
    s2_0_beta = (0.05 / J^(1 / nu_beta))^2
    rbm_model(
        data["y"],
        float.(data["x"]),
        M,
        data["K"],
        J,
        nu_alpha,
        s2_0_alpha,
        nu_beta,
        s2_0_beta,
    )
end

end
