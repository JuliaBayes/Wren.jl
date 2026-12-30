module Issue495

using Distributions
using Enzyme
using Test
using WrenCore

@testset "#495 Enzyme gradient through a NamedTuple parameter" begin
    # Constructing the distribution inside the model avoids differentiating with
    # respect to model arguments.
    @wren function inner()
        x ~ product_distribution((a=MvNormal(zeros(2), I), b=Normal()))
    end
    @wren function outer(submodel)
        s ~ submodel
        x = s[@vn(x)]
        @addloglikelihood x.b * sum(x.a)
    end
    vm = VecModel(outer(inner()); lp_and_grad=AutoEnzyme(; mode=Reverse))
    a1, a2, b = 0.1, 0.2, 0.3
    _, grad = lp_and_grad(vm, [a1, a2, b])
    @test grad ≈ [b - a1, b - a2, a1 + a2 - b]
end

end
