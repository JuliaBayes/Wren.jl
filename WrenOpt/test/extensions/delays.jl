module WrenOptDelayTests

include("common.jl")
import CensoredDistributions
import Distributions as D

@testset "Censored delays" begin
    for family in (D.Gamma, D.LogNormal, D.Weibull, (a, b) -> D.Exponential(a + b))
        check(reports(family))
    end
end

end
