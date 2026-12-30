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

    @testset "without copies" begin
        # This should give incorrect gradients with Enzyme.
        # https://github.com/EnzymeAD/Enzyme.jl/issues/2344
        #
        # Technically this is not a Wren test, and in principle if Enzyme magically fixes
        # the const 'issue' this test will fail. But given that it's documented /
        # intentional behaviour in Enzyme, I think this should be reasonably reliable to
        # keep.
        model_nocopy = WrenCore._with_copied_args(model, ())
        vm_nocopy = VecModel(model_nocopy; lp_and_grad=WrenCore.DEFAULT_AD)
        # The gradient of the likelihood, which is what goes missing, is `y - params`. Don't
        # use random params here: `@testset` resets the RNG, so they can end up equal to `y`.
        params = y .+ 1

        _, grad_nocopy = lp_and_grad(vm_nocopy, params)
        _, grad_fd = lp_and_grad(vm_fd, params)

        # Should be wrong.
        @test maximum(abs.(grad_nocopy .- grad_fd)) > 1e-4
    end

end

end
