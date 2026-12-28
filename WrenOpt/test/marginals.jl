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
