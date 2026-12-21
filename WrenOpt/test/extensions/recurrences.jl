module WrenOptRecurrenceTests

include("common.jl")

@wren function rates(n, kernel, coupling=I)
    @iid x ~ Normal() size=n
    r = CR.growth(CR.Recurrence(kernel; coupling), CR.PerStratum(exp.(x))).rate
    @addloglikelihood -sum(abs2, r)
    return r
end

@wren function population(n, kernel)
    r = (initial ~ rates(n, kernel))
    return r
end

@wren function remaining(k, n)
    a ~ Normal()
    p = CR.Convolution(a .* k)'(ones(2, n))
    @addloglikelihood -sum(abs2, p)
    return p
end

@wren function dated(kernel)
    return CR.growth(CR.Recurrence(kernel), at=2)
end

@testset "Recurrences and observation windows" begin
    k = [0.1, 0.2, 0.3]
    for n in (1, 2)
        check(population(n, k))
    end
    for days in (2, 5)
        fast = check(remaining(k, days))
        p = VarNamedTuple(a=1.0)
        @test return_value(simulate(fast, p)) ==
              return_value(simulate(remaining(k, days), p))
    end
    model = dated(k)
    @test optimize_model(model) === model
end

end
