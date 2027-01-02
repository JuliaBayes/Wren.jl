module WrenOptGammaTests

include("common.jl")
import CensoredDistributions
import Distributions as D
import EpiAwareADTools

@testset "Gamma boundary moments" begin
    @test Base.get_extension(WrenOpt, :WrenOptGammaExt) !== nothing
    check(reports(D.Gamma))
    # A long tail leaves mass outside the window. A concentrated law
    # puts almost all the mass into the first few bins.
    m = delays(D.Gamma, 32)
    fast = optimize_model(m)
    for (a, b) in ((0.15, 1.3), (25.0, 0.2), (1.5, 50.0))
        p = VarNamedTuple(; a, b)
        @test return_value(simulate(fast, p)) ≈ return_value(simulate(m, p))
    end
end

end
