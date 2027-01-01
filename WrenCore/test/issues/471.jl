module Issue471

using Chairmarks
using Enzyme
using Test
using WrenCore
using WrenDists

@testset "#471 unnecessary copies of submodel arguments" begin
    @wren function inner(x)
        @iid y ~ Normal() size = (1, size(x, 1))
        return y * x
    end
    @wren function outer(submodel)
        z = (a ~ submodel)
        @addloglikelihood -sum(abs2, z)
    end

    x = randn(45, 120)
    vm = VecModel(outer(inner(x)); lp_and_grad=WrenCore.DEFAULT_AD)
    params = vector_parameters(vm)
    bm = @b lp_and_grad($vm, $params)
    # Copying x would allocate at least sizeof(x), so this checks that it isn't copied.
    @test bm.bytes < sizeof(x)
end

end
