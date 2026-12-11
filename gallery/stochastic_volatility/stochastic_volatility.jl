# NumPyro: https://github.com/pyro-ppl/numpyro/blob/master/examples/stochastic_volatility.py
# `stochastic_volatility_centered` follows NumPyro: the log volatility is a random walk,
# sampled directly. `stochastic_volatility_noncentered` is the same model with the log
# volatility written as the cumulative sum of iid steps.
module StochasticVolatility

using WrenCore: @wren
using WrenDists: WrenDists as WD

# Daily S&P 500 returns in percent, from https://github.com/pyro-ppl/datasets
const data = let
    rows = readlines(joinpath(@__DIR__, "SP500.csv"))[2:end]
    Dict("returns" => [parse(Float64, split(row, ',')[3]) for row in rows])
end

@wren function stochastic_volatility_centered(returns)
    sigma ~ WD.Exponential(0.02)
    nu ~ WD.Exponential(10.0)
    log_volatility = zeros(length(returns))
    log_volatility[1] ~ WD.Normal(0.0, sigma)
    for t in 2:length(returns)
        log_volatility[t] ~ WD.Normal(log_volatility[t-1], sigma)
    end
    volatility = exp.(log_volatility)
    @batch for t in eachindex(returns)
        @observe returns[t] ~ WD.TDist(nu, 0.0, volatility[t])
    end
    return nothing
end

@wren function stochastic_volatility_noncentered(returns)
    sigma ~ WD.Exponential(0.02)
    nu ~ WD.Exponential(10.0)
    @iid steps ~ WD.Normal(0.0, 1.0) size=length(returns)
    volatility = exp.(cumsum(sigma .* steps))
    @batch for t in eachindex(returns)
        @observe returns[t] ~ WD.TDist(nu, 0.0, volatility[t])
    end
    return nothing
end

const centered = stochastic_volatility_centered(data["returns"])
const noncentered = stochastic_volatility_noncentered(data["returns"])

end
