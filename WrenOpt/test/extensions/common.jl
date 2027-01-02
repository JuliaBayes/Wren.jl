using Test
using Random: Xoshiro
using LinearAlgebra: I
using WrenCore, WrenDists, WrenOpt
import Enzyme, ForwardDiff
import ComposableRecurrences as CR

@wren function delays(family, n)
    a ~ Exponential()
    b ~ Exponential()
    return CR.delay_masses(family(a, b), n)
end

@wren function reports(family)
    p = (lags ~ delays(family, 12))
    @addloglikelihood -sum(abs2, p)
    return p
end

function check(model)
    fast = optimize_model(model)
    @test fast !== model
    seed = FromPrior(Xoshiro(42))
    ref = VecModel(model, AutoForwardDiff(); latent_source=seed)
    vm = VecModel(fast, DEFAULT_AD; latent_source=FromValues(parameters(ref, ref.sample)))
    for v in (ref.sample, ref.sample .+ 0.3)
        p = parameters(ref, v)
        expected = return_value(simulate(model, p))
        actual = return_value(simulate(fast, p))
        @test typeof(actual) === typeof(expected)
        @test actual ≈ expected
        s, g = lp_and_grad(ref, v)
        t, h = lp_and_grad(vm, v)
        @test t ≈ s
        @test h ≈ g
    end
    return fast
end
