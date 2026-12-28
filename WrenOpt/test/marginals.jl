@testset "Bounded Poisson intercept" begin
    @wren function rates(y, x)
        a ~ Uniform(-1.0, 1.0)
        b ~ Normal()
        @track r = a .+ b .* x
        @batch for i in eachindex(y)
            @observe y[i] ~ PoissonLog(r[i])
        end
        return r
    end
    m=rates([1, 0], ones(2))
    small, restore=marginalize(m, :a)
    # With one event the total rate has a truncated exponential law.
    for b in (-800.0, 0.2, 7.0)
        point=VarNamedTuple(; b)
        target =
            b < -700 ? b+log(exp(1)-exp(-1))-log(2) :
            -2exp(b-1)+log(-expm1(-2exp(b-1)*expm1(2.0)))-log(4)
        @test loglikelihood(small, point) ≈ target
        full=restore(Xoshiro(5), point)
        @test -1<=full[@vn(a)]<=1
        @test return_value(m, full)≈fill(full[@vn(a)]+b, 2)
    end
    check_marginal(small; point=[0.2])
    # Put the upper limit near the mode so its derivative matters even
    # when the conditional Gamma has a large shape.
    large = marginalize(rates([600, 600], ones(2)), :a).model
    check_marginal(large; point=[log(601.0)-1])
    @test_throws ArgumentError marginalize(rates([0, 0], ones(2)), :a)
end

@testset "A Gaussian input to an affine recurrence" begin
    @wren function sequence(y)
        μ ~ Normal(0.5, 2.0)
        b ~ Normal()
        f=zeros(typeof(μ), length(y))
        f[1]=μ+b*μ
        for t in 2:length(y)
            f[t]=μ+b*(y[t-1]-f[t-1])
        end
        @batch for t in eachindex(y)
            @observe y[t] ~ Normal(f[t], 0.7)
        end
    end
    y=[1.0, 0.7, 0.4, -0.5]
    m=sequence(y)
    small, restore=marginalize(m, :μ)
    for b in (0.4, 1.2)
        point=VarNamedTuple(; b)
        g=[1+b]
        r=copy(y)
        for t in 2:length(y)
            push!(g, 1-b*g[end])
            r[t]-=b*r[t-1]
        end
        law=MvNormalScale(0.5 .* g, cholesky(Symmetric(0.49I+4 .* (g*g'))).L)
        @test loglikelihood(small, point)≈logdensityof(law, r)
        v=inv(0.25+sum(abs2, g)/0.49)
        conditional=Normal(v*(0.125+sum(r .* g)/0.49), sqrt(v))
        @test restore(Xoshiro(7), point)[@vn(μ)]≈rand(Xoshiro(7), conditional)
    end
    check_marginal(small; point=[0.4])
    # A diffuse prior must not erase the first reading by cancellation.
    @wren function persistence(y)
        μ ~ Normal(1.0e17, 1.0e17)
        f=zeros(typeof(μ), length(y))
        f[1]=μ
        for t in 2:length(y)
            f[t]=f[t-1]
        end
        @batch for t in eachindex(y)
            @observe y[t] ~ Normal(f[t], 1.0)
        end
    end
    _, restore=marginalize(persistence([1.0, 1.0]), :μ)
    @test restore(Xoshiro(7), VarNamedTuple())[@vn(μ)]≈rand(
        Xoshiro(7),
        Normal(1.0, sqrt(0.5)),
    )
end
