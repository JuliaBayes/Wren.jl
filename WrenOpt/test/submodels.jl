@wren function child_readings(μ, n)
    @iid y ~ Normal(μ, 2.0) size=n
    return y
end

module Trials
using WrenCore, WrenDists
@wren function toss(n)
    p ~ Beta(2.0, 2.0)
    @iid y ~ Binomial(n, p) size=2
end
end
const ExtraTrial = (; toss=n -> Trials.toss(n+1))

@testset "Submodel observations" begin
    @wren function readings(n)
        μ ~ Normal()
        @iid y ~ Normal(μ, 2.0) size=n
        return y
    end
    @wren function twice(sub)
        left ~ sub
        return right ~ sub
    end
    y = [0.25, 1.5, 2.0]
    other = [-1.0, 3.0, 1.0]
    model = twice(readings(3) | (; y)) | (; right=(; y=other))
    fast = optimize_model(model)
    @test fast !== model
    p = VarNamedTuple(left=VarNamedTuple(μ=1.0), right=VarNamedTuple(μ=-0.5))
    vm = VecModel(fast, DEFAULT_AD; latent_source=FromValues(p))
    value, grad = lp_and_grad(vm, vector_parameters(vm, p))
    @test value ≈ logjoint(model, p)
    @test grad ≈ [(sum(y)-3)/4-1, (sum(other)+1.5)/4+0.5]
    ref = VecModel(model, AutoForwardDiff(); latent_source=FromValues(p))
    for ad in (REACTANT_AD, AutoMooncake())
        check_gradient(VecModel(fast, ad; latent_source=FromValues(p)), ref, ref.sample)
    end
    @test return_value(simulate(fast, p)) == other
    replacement = (; right=(; y=reverse(y)))
    @test logjoint(fast | replacement, p) ≈ logjoint(model | replacement, p)
    restored = decondition(fast, @vn(right.y))
    @test logjoint(restored, p) ≈ logjoint(decondition(model, :right), p)
    y[1] = other[1] = 9.0
    @test first(return_value(fast, p)) == -1.0
    @test first(return_value(restored, p)) == 0.25

    @wren function observed(data)
        μ ~ Normal()
        @observe @iid data ~ Normal(μ)
    end
    supplied = twice(observed(y))
    prepared = optimize_model(supplied)
    @test prepared !== supplied
    @test logjoint(prepared, p) ≈ logjoint(supplied, p)

    @wren function inline_readings(n)
        μ ~ Normal()
        return child ~ child_readings(μ, n)
    end
    nested = inline_readings(3) | (; child=(; y))
    inline = check_model(nested; backends=ALL_BACKENDS)
    @test return_value(simulate(inline, VarNamedTuple(μ=0.1))) == y

    @wren function sibling(sub, n)
        child ~ sub
        μ ~ Normal()
        @iid z ~ Normal(μ) size=n
    end
    @wren single_reading() = x ~ Normal()
    check_model(
        sibling(single_reading(), 3) | (; child=(; x=1.0), z=y);
        backends=(DEFAULT_AD,),
    )
    for shared in (
        sibling(readings(3), 3) | (; child=(; y), z=y),
        sibling(readings(3) | (; y), 3) | (; z=y),
    )
        @test optimize_model(shared) === shared
    end

    @wren function changed_readings(y)
        μ ~ Normal()
        change_first!(y)
        @observe @iid y ~ Normal(μ)
    end
    @wren function rebound(sub, other)
        sub = other
        return child ~ sub
    end
    for m in (twice(changed_readings(y)), rebound(readings(3) | (; y), single_reading()))
        @test optimize_model(m) === m
    end

    @wren function shadowed(n)
        Trials = ExtraTrial
        return child ~ Trials.toss(n)
    end
    local_call = shadowed(3) | (; child=(; y=[1, 2]))
    params = VarNamedTuple(child=VarNamedTuple(p=0.43))
    @test logjoint(optimize_model(local_call), params) ≈ logjoint(local_call, params)

    # A supplied child can write to the observations of an inline sibling.
    @wren function change_data(y)
        change_first!(y)
        return nothing
    end
    @wren function mixed_children(sub, n)
        aux ~ sub
        μ ~ Normal()
        return child ~ child_readings(μ, n)
    end
    mixed = mixed_children(change_data(y) | (; y), 3) | (; child=(; y,))
    @test optimize_model(mixed) === mixed
end
