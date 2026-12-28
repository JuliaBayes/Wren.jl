module WrenGallery

include("stochastic_volatility/stochastic_volatility.jl")

const MODELS = [
    "stochastic_volatility-centered" => StochasticVolatility.centered,
    "stochastic_volatility-noncentered" => StochasticVolatility.noncentered,
]
include("harness.jl")

end # module WrenGallery
