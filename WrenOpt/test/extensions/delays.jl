module WrenOptDelayTests

include("common.jl")
import CensoredDistributions
import Distributions as D

@testset "Censored delays" begin
    for family in (D.Gamma, D.LogNormal, D.Weibull, (a, b) -> D.Exponential(a + b))
        check(reports(family))
    end
end

@testset "LogNormal delay tails" begin
    # The shifted CDF can underflow, or the censored CDF can round above one.
    # Compare each bin since a norm can hide a change from positive mass to zero.
    for (a, b, n) in ((256.0, 30.0, 2), (1.0, 0.4, 68))
        model = delays(D.LogNormal, n)
        p = VarNamedTuple(; a, b)
        expected = return_value(simulate(model, p))
        actual = return_value(simulate(optimize_model(model), p))
        @test all(isapprox.(actual, expected))
    end
end

end
