module WrenOptHMMTests

using Test
using WrenCore, WrenDists, WrenOpt
using HiddenMarkovModels: AbstractHMM, HMM, viterbi
import Enzyme, ForwardDiff

struct Sequence{H<:AbstractHMM}
    hmm::H
    n::Int
end
WrenCore.logdensityof(d::Sequence, y) = logdensityof(d.hmm, y)

@wren function sequence(y, init, trans)
    m ~ Normal()
    h = HMM(init, trans, Normal.([m, -m], 1.0))
    @track path = first(viterbi(h, y))
    y ~ Sequence(h, length(y))
end

@wren function tracked(y, init, trans)
    m ~ Normal()
    @track h = HMM(init, trans, Normal.(m .+ eachindex(init), 1.0))
    y ~ h
end

struct Weighted{H<:AbstractHMM}
    hmm::H
end
WrenCore.logdensityof(d::Weighted, y) = 2 * logdensityof(d.hmm, y)

@wren function custom(h)
    y ~ Weighted(h)
end

@wren function observed(y, init, trans)
    m ~ Normal()
    @observe y ~ HMM(init, trans, [Normal(m), Normal()])
end

@wren function fixed(y, h)
    @observe y ~ h
end

@testset "Hidden Markov likelihoods" begin
    init = [0.6, 0.4]
    trans = [0.7 0.3; 0.2 0.8]
    y = [0.1, -0.5]
    model = sequence(zeros(2), init, trans) | (; y)
    fast = optimize_model(model)
    @test fast !== model
    p = VarNamedTuple(m=0.8)
    sim = simulate(fast, p)
    d = Normal.([0.8, -0.8], 1.0)
    prob = sum(
        init[i] * trans[i, j] * exp(logdensityof(d[i], y[1]) + logdensityof(d[j], y[2])) for i in 1:2, j in 1:2
    )
    @test loglikelihood(sim) ≈ log(prob)
    @test tracked_quantities(sim) == tracked_quantities(simulate(model, p))
    @test return_value(sim) == y
    ref = VecModel(model, AutoForwardDiff(); latent_source=FromValues(p))
    vm = WrenCore._copy_for_thread(VecModel(fast, DEFAULT_AD; latent_source=FromValues(p)))
    for v in (ref.sample, -ref.sample)
        s, g = lp_and_grad(ref, v)
        t, h = lp_and_grad(vm, v)
        @test t ≈ s
        @test h ≈ g
    end

    for k in (4, 6)
        v = fill(1 / k, k)
        A = [Float64(i == j) for i in 1:k, j in 1:k]
        original = tracked(y, v, A) | (; y)
        reduced = optimize_model(original)
        if k == 4
            @test reduced !== original
        end
        result = simulate(reduced, p)
        @test loglikelihood(result) ≈ loglikelihood(simulate(original, p))
        h = tracked_quantities(result)[@vn(h)]
        @test logdensityof(h, y) ≈ loglikelihood(result)
    end
    weighted = custom(HMM(init, trans, d)) | (; y)
    @test optimize_model(weighted) === weighted

    direct = observed(y, init, trans)
    @test optimize_model(direct) !== direct
    for model in (direct, direct | (; y=Float32.(y)))
        a = simulate(model, p)
        b = simulate(optimize_model(model), p)
        @test parameters(b) == parameters(a)
        @test loglikelihood(b) ≈ loglikelihood(a)
    end

    h = HMM(init, trans, [Exponential(1.0), Exponential(2.0)])
    positive = abs.(y)
    @test loglikelihood(simulate(optimize_model(fixed(positive, h)))) ≈
          logdensityof(h, positive)
end

end
