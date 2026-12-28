# https://github.com/JuliaBayes/Wren.jl/issues/471.
module Submodel

using WrenCore, WrenDists

@wren function inner(y)
    @iid x ~ Normal(0.0, 1.0) size = (1, size(y, 1))
    return x * Y
end

@wren function outer(submodel)
    f = (s ~ submodel)
    @addloglikelihood -sum(abs2, f)
end

# make some fake data deterministically (don't want to pull in StableRNGs just for this)
const model = outer(inner([sin(i * j) for i in 1:45, j in 1:120]))

end
