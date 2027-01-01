module Issue69

using WrenCore
using WrenDists
using Enzyme
using FiniteDifferences
using Random
using Test
using DifferentiationInterface

@testset "#69 Enzyme.Const differentiable data" begin
    @wren function f(x, y, N)
        @batch for i in 1:N
            x[i] ~ Normal()
            @observe y[i] ~ Normal(x[i])
        end
    end

    N = 10
    x, y = randn(N), randn(N)
    model = f(x, y, N)

    vm_fd = VecModel(model; lp_and_grad=AutoFiniteDifferences(; fdm=central_fdm(5, 1)))

    # Make sure that `reduce_copies` doesn't jeopardise correctness.
    for reduce_copies in (true, false)
        vm_enz =
            VecModel(model; lp_and_grad=WrenCore.DEFAULT_AD, reduce_copies=reduce_copies)

        for i in 1:5
            params = vector_parameters(vm_enz)
            lp_enz, grad_enz = lp_and_grad(vm_enz, params)
            lp_fd, grad_fd = lp_and_grad(vm_fd, params)

            @test lp_enz ≈ lp_fd
            @test grad_enz ≈ grad_fd
        end
    end
end

end
