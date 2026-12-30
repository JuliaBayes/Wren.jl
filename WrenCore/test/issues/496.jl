module Issue496

using Distributions
using Enzyme
using Test
using WrenCore

@wren function inner(p)
    @track q = p.a
    @addloglikelihood p.b * sum(p.a)
end
@wren function outer()
    x ~ product_distribution((a=MvNormal(zeros(2), I), b=Normal()))
    s ~ inner(x)
end

@testset "#496 NamedTuple argument to a submodel" begin
    @testset "tracked quantities don't retain the other draws" begin
        vm = VecModel(outer(), nothing)
        # `nuts` evaluates each draw as a column view of the matrix of all draws.
        draws = randn(length(vector_parameters(vm)), 10_000)
        tq = tracked_quantities(simulate(vm, view(draws, :, 1)))
        @test Base.summarysize(tq) < sizeof(draws) ÷ 10
    end

    @testset "Enzyme gradient" begin
        vm = VecModel(outer(), AutoEnzyme(; mode=Reverse))
        a1, a2, b = 0.1, 0.2, 0.3
        _, grad = lp_and_grad(vm, [a1, a2, b])
        @test grad ≈ [b - a1, b - a2, a1 + a2 - b]
    end
end

end
