# PosteriorDB: iohmm_reg_simulated-iohmm_reg
# Like the Stan source, the forward algorithm uses `logA[t, i]` for every transition out of
# state `i`, whichever state comes next.
module IOHMMReg

using PosteriorDB
using LogExpFunctions: logsumexp
using WrenCore: @wren, logdensityof
using WrenDists: WrenDists as WD

const data = let
    pdb = PosteriorDB.database()
    PosteriorDB.load(
        PosteriorDB.dataset(PosteriorDB.posterior(pdb, "iohmm_reg_simulated-iohmm_reg")),
    )
end

@wren function iohmm_reg_model(y, u, K, M)
    pi1 ~ WD.Dirichlet(ones(K))
    # w[:, k] and b[:, k] are the regression coefficients of state k
    @iid w ~ WD.Normal(0.0, 5.0) size=(M, K)
    @iid b ~ WD.Normal(0.0, 5.0) size=(M, K)
    @iid sigma ~ WD.HalfNormal(0.0, 3.0) size=K
    # logA[t, k] is the log-probability of a transition out of state k at time t
    unA = u * w
    logA = unA .- logsumexp(unA; dims=2)
    # logoblik[t, k] is the log-likelihood of y[t] in state k
    logoblik = logdensityof.(WD.Normal.(u * b, sigma'), y)
    logalpha = log.(pi1) .+ logoblik[1, :]
    for t in 2:length(y)
        logalpha = logsumexp(logalpha .+ logA[t, :]) .+ logoblik[t, :]
    end
    @addloglikelihood logsumexp(logalpha)
    return nothing
end

const model = iohmm_reg_model(data["y"], data["u"], data["K"], data["M"])

end
