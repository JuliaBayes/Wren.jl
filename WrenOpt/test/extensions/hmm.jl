module WrenOptHMMTests

using Test
using WrenCore, WrenDists, WrenOpt
using HiddenMarkovModels: AbstractHMM, HMM, viterbi
using StaticArrays: SMatrix, SVector
import Enzyme, ForwardDiff
import Distributions as D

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

@wren function external(y, init, trans)
    m ~ Normal()
    @track h = HMM(init, trans, D.Normal.([m, -m], 1.0))
    y ~ h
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

struct Parameters{I,T,D}
    init::I
    trans::T
    dists::D
end
as_hmm(d::Parameters) = HMM(d.init, d.trans, d.dists)
WrenCore.logdensityof(d::Parameters, y) = logdensityof(as_hmm(d), y)

@wren function trials(lengths, init, trans)
    p ~ Beta()
    dists = SVector(Categorical([p, 1-p]), Categorical([0.3, 0.7]))
    y = Vector{Vector{Int}}(undef, length(lengths))
    for i in eachindex(lengths)
        y[i] ~ Parameters(init, trans, dists)
    end
    return y
end

@wren function histories(lengths, init, trans)
    p ~ Beta()
    h = HMM(init, trans, [Categorical([p, 1-p]), Categorical([0.3, 0.7])])
    y = Vector{Vector{Int}}(undef, length(lengths))
    for i in eachindex(lengths)
        y[i] ~ h
    end
    return y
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
    other = optimize_model(external(zeros(2), init, trans) | (; y))
    @test tracked_quantities(simulate(other, p))[@vn(h)].dists isa Vector{<:D.Normal}
    converted = VecModel(other, DEFAULT_AD; latent_source=FromValues(p))
    for v in (ref.sample, -ref.sample, zero(ref.sample))
        s, g = lp_and_grad(ref, v)
        for candidate in (vm, converted)
            t, h = lp_and_grad(candidate, v)
            @test t ≈ s
            @test h ≈ g
        end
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

    # Conversion is local to the filter. A zero scale is a point mass.
    for (emissions, observations) in (
        ([D.Normal(0.0, 0.0), D.Normal()], y),
        ([D.Categorical([0.8, 0.2]), D.Categorical([0.3, 0.7])], [1, 2, 2, 1]),
    )
        h = HMM(init, trans, emissions)
        reduced = optimize_model(fixed(observations, h))
        @test typeof(reduced.args.h) === typeof(h)
        @test loglikelihood(simulate(reduced)) ≈ logdensityof(h, observations)
    end

    h = HMM(init, trans, [Exponential(1.0), Exponential(2.0)])
    positive = abs.(y)
    @test loglikelihood(simulate(optimize_model(fixed(positive, h)))) ≈
          logdensityof(h, positive)

    # Restart at the initial probabilities, even for a one-observation sequence.
    labels = [[1], [2, 1, 2, 1, 2]]
    repeated = trials(length.(labels), SVector{2}(init), SMatrix{2,2}(trans)) | (; y=labels)
    optimized = optimize_model(repeated)
    @test optimized !== repeated
    @test conditioned(optimized).y[1] !== first(labels)
    point = VarNamedTuple(p=0.8)
    @test return_value(simulate(optimized, point)) == labels
    expected = HMM(init, trans, [Categorical([0.8, 0.2]), Categorical([0.3, 0.7])])
    @test loglikelihood(optimized, point) ≈ sum(y -> logdensityof(expected, y), labels)
    ref = VecModel(repeated, AutoForwardDiff(); latent_source=FromValues(point))
    vm = VecModel(optimized, DEFAULT_AD; latent_source=FromValues(point))
    @test last(lp_and_grad(vm, ref.sample)) ≈ last(lp_and_grad(ref, ref.sample))

    # A history can end at an internal node or appear more than once.
    panel = [[1], [1, 2], [1, 2, 1], [1, 2, 2], [1, 2, 1], [2, 1], [2, 1, 1], [2, 1]]
    data = histories(length.(panel), init, trans) | (; y=panel)
    fast = optimize_model(data)
    @test fast !== data
    @test return_value(simulate(fast, point)) == panel
    @test loglikelihood(fast, point) ≈ sum(y -> logdensityof(expected, y), panel)
    reference = VecModel(data, AutoForwardDiff(); latent_source=FromValues(point))
    reduced = WrenCore._copy_for_thread(
        VecModel(fast, DEFAULT_AD; latent_source=FromValues(point)),
    )
    for z in (reference.sample, reference.sample .- 0.3)
        @test all(isapprox.(lp_and_grad(reference, z), lp_and_grad(reduced, z)))
    end
    changed = [reverse(v) for v in panel]
    again = optimize_model(data | (; y=changed))
    @test again.evaluation_fn.rgf.evaluate === fast.evaluation_fn.rgf.evaluate
    @test loglikelihood(again, point) ≈ sum(y -> logdensityof(expected, y), changed)
    @test loglikelihood(fast | (; y=changed), point) ≈
          sum(y -> logdensityof(expected, y), changed)

    # A missing symbol may have zero probability in every state.
    sparse = HMM(init, trans, [Categorical([1.0, 0.0]), Categorical([1.0, 0.0])])
    @test loglikelihood(simulate(optimize_model(fixed(ones(6), sparse)))) ≈ 0.0 atol=1e-14
end

end
