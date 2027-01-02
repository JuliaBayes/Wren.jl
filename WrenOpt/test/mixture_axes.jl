import FlexiChains

@testset "Dirichlet mixtures with a large vocabulary" begin
    @wren function corpus(w, doc, α, β)
        @iid θ ~ Dirichlet(α) size=2
        @iid φ ~ Dirichlet(β) size=length(α)
        p = φ * θ
        @batch for i in eachindex(w)
            @observe w[i] ~ Categorical(p[:, doc[i]])
        end
        return p
    end
    α = [0.8, 1.4]
    β = collect(0.5:0.1:1.4)
    words = [1, 2, 1, 10, 4, 6, 8, 3, 5, 1, 7, 9]
    doc = repeat(1:2; inner=6)
    m = corpus(words, doc, α, β)
    small, restore = marginalize(m)
    @test_throws ArgumentError marginalize(m, :θ)
    @test_throws ArgumentError marginalize(corpus(words, doc, [sum(β)/2, 1.0], β))

    # Append two independent sets of Gamma totals to a known draw. Exchanging
    # their roles moves the simplexes to the other axis of the count table.
    function check_axes(α, model, reduced)
        k = length(α)
        local point = parameters(model, Xoshiro(29))
        θ, φ = point[@vn(θ)], point[@vn(φ)]
        S, C = [3.0, 5.0], [7.0, 2.0, 4.0][1:k]
        T = θ .* S'
        G = C + vec(sum(T; dims=2))
        D = [T'; C'] ./ G'
        Y = φ' .* G
        H = vec(sum(Y; dims=1))
        U = Y ./ H'
        ρ = sum(β) .- 2α
        X = log.(D[1:2, :] ./ D[3:3, :] .* (ρ ./ α)')
        Z = log.(U[1:(end-1), :] ./ U[end:end, :])
        # Binary odds use one reference. For k>2 the orthogonal basis
        # adds a determinant of sqrt(k) to each column.
        if k>2
            Z .-= sum(Z; dims=1) ./ (k+sqrt(k))
        end
        local p = VarNamedTuple(; φ=vec(Z), θ=vec(X))
        gamma(x, a) = logdensityof(Gamma(a, 1.0), x)
        left = logjoint(model, point)+sum(gamma.(S, sum(α)+6))+sum(gamma.(C, ρ))
        jac = (k-1)*(sum(log, S)-sum(log, H))+(length(β)-3)*sum(log, G)
        shape = k*β + [count(==(j), words) for j in eachindex(β)]
        right = logjoint(reduced, p)+sum(gamma.(H, shape))+jac-sum(log, D)-sum(log, U)
        @test left ≈ right - (k==2 ? 0.0 : length(β)*log(k)/2)
        return p, point
    end
    p, point = check_axes(α, m, small)
    a = [0.5, 1.5, 1.0]
    three = corpus(words, doc, a, β)
    reduced, reconstruct = marginalize(three)
    p3, _ = check_axes(a, three, reduced)
    @test size(reconstruct(Xoshiro(42), p3)[@vn(φ)]) == (length(β), 3)
    # Two distinct ratios can have equal sums at lower precision.
    z=repeat(Float32[-1e8, 0, -1e8, 1], length(β)÷2)
    restored_topics(T) = reconstruct(Xoshiro(42), VarNamedTuple(; φ=T.(z), θ=zeros(T, 6)))
    @test restored_topics(Float32)[@vn(φ)] ≈ restored_topics(Float64)[@vn(φ)]

    check_marginal(reduced)

    at(T) = VarNamedTuple(; φ=zeros(T, length(β)), θ=fill(T(-30), 4))
    @test logjoint(small, at(Float32)) ≈ logjoint(small, at(Float64)) rtol=1e-6
    extreme = VarNamedTuple(; φ=fill(-900.0, length(β)), θ=[-1000.0, 1.0, 1.0, -1000.0])
    ref = VecModel(small, AutoForwardDiff(); latent_source=FromValues(p))
    @test length(ref.sample) == length(β)+4
    for ad in ALL_BACKENDS
        vm = VecModel(small, ad; latent_source=FromValues(p))
        check_gradient(vm, ref, ref.sample)
        check_gradient(vm, ref, zeros(length(ref.sample)))
        check_gradient(vm, ref, vector_parameters(ref, FromValues(extreme)))
    end
    # With equal logits, the two word distributions coincide for every
    # draw of the omitted totals. The document proportions stay fixed.
    tied = VarNamedTuple(; φ=zeros(length(β)), θ=zeros(4))
    full = restore(Xoshiro(8), tied)
    @test keys(full) == keys(point)
    chain = WrenCore.to_flexichain([simulate(small, p) for i in 1:3, j in 1:2])
    restored = restore(Xoshiro(1), chain)
    rng = Xoshiro(1)
    for i in CartesianIndices((3, 2))
        draw = restore(rng, p)
        @test restored[:θ][i] == draw[@vn(θ)]
        @test restored[:φ][i] == draw[@vn(φ)]
        @test restored[:logjoint][i] ≈ logjoint(m, draw)
    end
    @test full[@vn(φ)][:, 1] ≈ full[@vn(φ)][:, 2]
    @test full[@vn(θ)] ≈ repeat(α ./ sum(α), 1, 2)
    @test return_value(m, full) ≈ full[@vn(φ)]*full[@vn(θ)]
    @test isfinite(logjoint(small, extreme))
    rare = restore(Xoshiro(42), extreme)
    @test vec(sum(rare[@vn(φ)]; dims=1)) ≈ ones(2)
    @test vec(sum(rare[@vn(θ)]; dims=1)) ≈ ones(2)
end
