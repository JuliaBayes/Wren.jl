@testset "Persistence and innovation variance" begin
    @wren function variance_model(y)
        μ ~ Flat()
        a ~ PositiveFlat()
        b ~ Uniform(0.0, 1.0)
        c ~ TruncatedFlat(0.0, 1-b)
        s = zeros(typeof(μ), length(y))
        s[1] = 1.0
        for i in 2:length(y)
            s[i] = sqrt(c * abs2(s[i-1]) + a + b * (y[i-1] - μ)^2)
        end
        @batch for t in eachindex(y)
            @observe y[t] ~ Normal(μ, s[t])
        end
    end
    y = sin.(1:17)
    m = variance_model(y)
    fast = optimize_model(m; aggressive=true)
    @test parameters(m, Xoshiro(7)) == parameters(fast, Xoshiro(7))
    p = VarNamedTuple(; μ=0.1, a=0.25, b=0.2, c=0.4)
    ref = VecModel(m, AutoForwardDiff(); latent_source=FromValues(p))
    for ad in ALL_BACKENDS
        vm = WrenCore._copy_for_thread(VecModel(fast, ad; latent_source=FromValues(p)))
        @test vm.sample[4] != ref.sample[4]
        for point in (p, VarNamedTuple(; μ=-0.2, a=0.01, b=0.4, c=0.599))
            x = vector_parameters(vm, FromValues(point))
            raw = vector_parameters(ref, FromValues(point))
            @test x[1:3] == raw[1:3]
            @test parameters(vm, x)[@vn(c)] ≈ point[@vn(c)]
            expected, g = lp_and_grad(ref, raw)
            value, grad = lp_and_grad(vm, x)
            @test value ≈ expected
            g[2] -= 2g[4]
            @test grad ≈ g
        end
    end
    for other in (variance_model(ones(8)), m | (; a=0.25))
        v = FromValues(p)
        opt = optimize_model(other; aggressive=true)
        @test vector_parameters(VecModel(opt, nothing), v) ≈
              vector_parameters(VecModel(other, nothing), v)
    end
end
