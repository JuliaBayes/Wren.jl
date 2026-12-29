@testset "Crossed Poisson log rates" begin
    @wren function grid(y, g, h)
        @iid a ~ Normal() size=2
        @iid b ~ Normal() size=3
        @track η = a[g] .+ b[h]
        @batch for i in eachindex(y)
            @observe y[i] ~ PoissonLog(η[i])
        end
        return nothing
    end
    g = [1, 2, 1, 2, 1, 2]
    h = [2, 3, 1, 2, 3, 1]
    y = [0, 4, 2, 1, 0, 3]
    m = grid([y; reverse(y)], repeat(g, 2), repeat(h, 2))
    fast = check_model(m)
    # Neither margin can be exponentiated separately at these shifts.
    point = VarNamedTuple(a=[1000.0, 1000.5], b=[-999.0, -1001.0, -1000.0])
    @test loglikelihood(fast, point) ≈ loglikelihood(m, point)
    @test tracked_quantities(fast, point) == tracked_quantities(m, point)

    @wren function inline_grid(y, g, h)
        @iid a ~ Normal() size=2
        @iid b ~ Normal() size=3
        for i in eachindex(y)
            @observe y[i] ~ PoissonLog(a[g[i]] + b[h[i]])
        end
    end
    check_model(inline_grid(y, g, h); aggressive=true, backends=(DEFAULT_AD,))

    # The margins have the right sizes but two cells are missing.
    missing = grid(y, g, [1, 2, 1, 3, 2, 3])
    @test loglikelihood(optimize_model(missing), point) ≈ loglikelihood(missing, point)
    invalid = grid([-1; y[2:end]], g, h)
    @test loglikelihood(optimize_model(invalid), point) == -Inf
    zero_rates = VarNamedTuple(a=fill(-Inf, 2), b=zeros(3))
    @test loglikelihood(optimize_model(grid(zeros(Int, 6), g, h)), zero_rates) == 0
    large = grid(fill(10^12, 6), g, h)
    mode = VarNamedTuple(a=fill(log(1e12), 2), b=zeros(3))
    @test loglikelihood(optimize_model(large), mode) ≈ loglikelihood(large, mode)
end
