module WrenCoreReactantTests

@info "testing reactant.jl"

import ForwardDiff
using Reactant
using Test
using WrenCore
using WrenDists
using FillArrays: Fill
import PosteriorDB

# submodel needs to be defined at top level so that it's visible
@wren function inner()
    x ~ Normal()
    return x
end

# penelopeysm: I think it would be 'nicer' to test against Enzyme. But Enzyme notably can't
# differentiate `@allowscalar`, so ForwardDiff it is.
const REF_ADTYPE = AutoForwardDiff()

function test_reactant(model)
    # Check that we can draw from the prior
    model_rx = Reactant.to_rarray(model)
    prior_rx = Reactant.@compile simulate(model_rx)
    @test prior_rx(model_rx) isa ModelResult
    # Check correctness on direct model evaluation at a given point
    vnt = parameters(model)
    simulate_rx = Reactant.@compile simulate(model_rx, vnt)
    result_rx = simulate_rx(model_rx, vnt)
    result = simulate(model, vnt)
    @test Float64(logprior(result_rx)) ≈ logprior(result)
    @test Float64(loglikelihood(result_rx)) ≈ loglikelihood(result)
    # Check AD
    @test test_ad(model, REACTANT_AD, reference=WithBackend(REF_ADTYPE)) isa Any
end

@testset "Reactant - direct model evaluation" begin
    @testset "compiled simulate behaviour" begin
        @wren function two_normal(y)
            x ~ Normal()
            @observe y ~ Normal(x)
        end
        y = 3.0

        model = two_normal(y)
        model_rx = Reactant.to_rarray(model)
        make_rng(seed) = Reactant.ReactantRNG(Reactant.to_rarray(UInt64[seed, seed+1]))
        rng_rx = make_rng(468)
        simulate_rx = Reactant.@compile simulate(model_rx, rng_rx)

        @testset "it runs" begin
            @test simulate_rx(model_rx, make_rng(468)) isa Any
        end

        @testset "without rng" begin
            simulate_rx_no_rng = Reactant.@compile simulate(model_rx)
            x1 = parameters(simulate_rx_no_rng(model_rx))[@vn(x)]
            # Running it again should give the same result, because the rng is
            # not traced.
            x2 = parameters(simulate_rx_no_rng(model_rx))[@vn(x)]
            @test Float64(x1) == Float64(x2)
        end

        @testset "obeys rng" begin
            # These use the same rng so the first call should advance its state
            rng_rx = make_rng(468)
            res1 = simulate_rx(model_rx, rng_rx)
            res2 = simulate_rx(model_rx, rng_rx)
            @test Float64(parameters(res1)[@vn(x)]) != Float64(parameters(res2)[@vn(x)])

            # These use fresh RNG objects so they should produce the same result
            res3 = simulate_rx(model_rx, make_rng(468))
            res4 = simulate_rx(model_rx, make_rng(468))
            @test Float64(parameters(res3)[@vn(x)]) == Float64(parameters(res4)[@vn(x)])
            # Using a different seed should produce a different result
            res5 = simulate_rx(model_rx, make_rng(469))
            @test Float64(parameters(res3)[@vn(x)]) != Float64(parameters(res5)[@vn(x)])
        end

        @testset "log-densities are correctly tabulated" begin
            for x in (-1.0, 0.0, 1.0)
                vnt = VarNamedTuple(x=x)
                expected_logprior = logdensityof(Normal(), x)
                expected_loglike = logdensityof(Normal(x), y)
                logprior_rx = @compile logprior(model_rx, vnt)
                loglike_rx = @compile loglikelihood(model_rx, vnt)

                @test logprior_rx(model_rx, vnt) ≈ expected_logprior
                @test loglike_rx(model_rx, vnt) ≈ expected_loglike
            end
        end
    end

    @testset "behaviour with non-compiled model" begin
        @wren function f_obs(y)
            @observe y ~ Normal()
        end

        y1 = 1.0
        model = f_obs(y1)
        simulate_rx = @compile simulate(model)
        @test Float64(logjoint(simulate_rx(model))) ≈ logdensityof(Normal(), y1)

        # We should be able to make a new model with a different value of `y`.
        y2 = 2.0
        model2 = f_obs(y2)
        # However, `simulate_rx` should already have the old value of `y` baked into it.
        @test Float64(logjoint(simulate_rx(model))) ≈ logdensityof(Normal(), y1)
    end

    @testset "reusing compiled function" begin
        @wren function g1(y)
            x ~ Normal()
            @observe y ~ Normal(x)
        end
        @wren function g2(y)
            x ~ Normal()
            @observe y ~ Normal(x)
        end

        function test_output_is_consistent(mr::ModelResult, y)
            x = parameters(mr)[@vn(x)]
            @test logprior(mr) ≈ logdensityof(Normal(), x)
            @test loglikelihood(mr) ≈ logdensityof(Normal(x), y)
        end

        y1 = 1.0
        model1_rx = Reactant.to_rarray(g1(y1); track_numbers=true)
        simulate_rx = @compile simulate(model1_rx)
        test_output_is_consistent(simulate_rx(model1_rx), y1)

        @testset "with the same model but converted again (should work)" begin
            model1_rx_again = Reactant.to_rarray(g1(y1); track_numbers=true)
            test_output_is_consistent(simulate_rx(model1_rx_again), y1)
            # and with a different value of `y`. Note that we need track_numbers=true
            # in order to make the scalar `y` be traced.
            y2 = 2.0
            model1_rx_new_y = Reactant.to_rarray(g1(y2); track_numbers=true)
            test_output_is_consistent(simulate_rx(model1_rx_new_y), y2)
        end

        @testset "with a different model (should throw)" begin
            # Reusing the compiled function with a different model should throw (under the
            # hood, the evaluation function is baked into the compiled function so we really
            # shouldn't reuse it!). We don't really care what it throws as long as it does.
            # We also don't care that g2 and g1 actually have the same body.
            model2_rx = Reactant.to_rarray(g2(y1); track_numbers=true)
            @test_throws Exception simulate_rx(model2_rx)
        end
    end

    @testset "conversion preserves aliases between args/conditioned" begin
        @wren function aliased_argument(pair, extra)
            @allowscalar begin
                pair[1][1] += 1
                return pair[2][1] + extra[1]
            end
        end
        shared = [0.0]
        model = aliased_argument((shared, shared), [0.0])
        conditioned = model | (pair=(shared, shared), extra=shared)
        for m in (model, conditioned)
            retval = return_value(deepcopy(m)) # evaluation mutates the model
            m_rx = Reactant.to_rarray(m)
            retval_rx = Reactant.@compile return_value(m_rx)
            @test Float64(retval_rx(m_rx)) == retval
        end
    end
end

@testset "Reactant - VecModel" begin
    @testset "can pass different array types as argument" begin
        @wren function prep_model()
            x ~ Normal()
        end
        vecmodel = VecModel(prep_model(), REACTANT_AD)
        params = vector_parameters(vecmodel)
        @test lp(vecmodel, view(params, :)) isa Float64
        @test lp_and_grad(vecmodel, view(params, :)) isa Tuple{Float64,Vector{Float64}}
        @test lp(vecmodel, Fill(1.0, 1)) isa Float64
        @test lp_and_grad(vecmodel, Fill(1.0, 1)) isa Tuple{Float64,Vector{Float64}}
    end

    @testset "traced if is independent of VecModel preparation" begin
        # This model is already tested elsewhere in this file, but the point of this testset
        # is to additionally make sure that the result does not depend on the point at which
        # we prepare the VecModel.
        @wren function traced_if_again(y)
            x ~ Normal()
            @trace if x > 0
                @observe y ~ Normal(x)
            end
        end

        # we prepare the VecModel at a specific point
        for prep_x in [-1.0, 2.0]
            initial = FromValues(VarNamedTuple(x=prep_x))
            vm_rx = VecModel(traced_if_again(2.0), REACTANT_AD; latent_source=initial)
            vm_ref = VecModel(traced_if_again(2.0), REF_ADTYPE; latent_source=initial)

            # the lp/grad should match ForwardDiff regardless of which branch we take.
            for x in [-2.0, 2.0]
                # test lp separately from lp_and_grad because they are different compiled
                # functions.
                @test lp(vm_rx, [x]) ≈ lp(vm_ref, [x])
                lp_rx, grad_rx = lp_and_grad(vm_rx, [x])
                lp_ref, grad_ref = lp_and_grad(vm_ref, [x])
                @test lp_rx ≈ lp_ref
                @test grad_rx ≈ grad_ref
            end
        end
    end
end

@testset "Reactant - general model testing" begin
    @testset "handling of different key / value types" begin
        @wren function weird()
            x ~ Normal()
            @iid y ~ Normal() size=(2, 3)
            # TODO(penelopeysm): This breaks if we use z = (; a = [1.0, 2.0]). This
            # almost certainly needs a VarNamesReactantExt to handle VNT.
            # https://github.com/JuliaBayes/VarNames.jl/issues/46
            z = (; a=[1.0])
            z.a[1] ~ Normal()
            k = zeros(5)
            for i in eachindex(k)
                k[i] ~ Normal()
            end
        end
        test_reactant(weird())
    end

    @testset "conditioned model" begin
        @wren function with_conditioned_scalar()
            x ~ Normal()
            y ~ Normal(x)
        end
        model = with_conditioned_scalar() | (; y=2.0)
        test_reactant(model)

        @wren function with_conditioned_array(y)
            x ~ Normal()
            @iid y ~ Normal(x)
        end
        model = with_conditioned_array(zeros(2)) | (; y=[2.0, 3.0])
        test_reactant(model)
    end

    @testset "traced if" begin
        @wren function traced_if(y)
            x ~ Normal()
            @trace if x > 0
                @observe y ~ Normal(x)
            end
        end
        test_reactant(traced_if(2.0))
    end

    @testset "parameter-dependent bounds" begin
        @wren function bounded_model(count)
            upper ~ Exponential()
            rate ~ Uniform(0.0, upper)
            @observe count ~ Poisson(rate)
        end
        test_reactant(bounded_model(3))
    end

    @testset "traced for loop over observes" begin
        @wren function linreg_trace(x, y)
            σ ~ Exponential()
            @allowscalar @trace for i in eachindex(y)
                @observe y[i] ~ Normal(x[i], σ)
            end
        end
        test_reactant(linreg_trace(randn(10), randn(10)))
    end

    @testset "batched for loop" begin
        @wren function linreg_batch(x, y)
            σ ~ Exponential()
            @batch force=true for i in eachindex(y)
                @observe y[i] ~ Normal(x[i], σ)
            end
        end
        test_reactant(linreg_batch(randn(10), randn(10)))
    end

    @testset "submodel" begin
        @testset "constructed directly in model" begin
            @wren function outer_construct()
                x = y ~ inner()
                a ~ Normal(x)
            end
            test_reactant(outer_construct())
        end

        @testset "passed as argument" begin
            @wren function outer_argument(inner_model)
                x = y ~ inner_model
                a ~ Normal(x)
            end
            test_reactant(outer_argument(inner()))
        end

        @testset "passed as part of a nasty struct" begin
            # This mostly tests that `Reactant.to_rarray` is capable of recursively
            # converting the weird model argument that has a submodel nested somewhere
            # inside it.
            struct Wut{M}
                wut::Tuple{M}
            end
            @wren function outer_argument_struct(wut)
                x = y ~ wut.wut[1]
                a ~ Normal(x)
            end
            test_reactant(outer_argument_struct(Wut((inner(),))))
        end
    end

    @testset "selected PosteriorDB models" begin
        # The selection is very arbitrary. Feel free to suggest changes. But note that quite
        # a few of them will fail for various reasons! Obviously this is not ideal, if you
        # can fix them that's even better!
        for model_name in (
            "eight_schools-eight_schools_noncentered",
            "eight_schools-eight_schools_centered",
            "sblri-blr",
            "kidiq-kidscore_momiq",
        )
            model = WrenCore.posteriordb_model(model_name)
            test_reactant(model)
        end
    end
end


#=
Fixtures for the prepared batch tests. These need to be defined at top level.
=#

function guarded_batch(container, points, enabled)
    Reactant.@trace if sum(enabled) > 0
        result = container.batch(view(points, :, :))
    else
        result = container.batch(-points)
    end
    return result
end

struct CounterAccumulator{V} <: AbstractAccumulator
    values::V
end
WrenCore.accumulator_name(::Type{<:CounterAccumulator}) = :counter
Base.copy(acc::CounterAccumulator) = CounterAccumulator(copy(acc.values))
function WrenCore.accumulate_assume!!(acc::CounterAccumulator, args...)
    Reactant.@allowscalar acc.values[1] += 1
    return acc
end
WrenCore.accumulate_observe!!(acc::CounterAccumulator, args...) = acc

const offset = 0.3
shift(x) = x + offset

@wren function batch_rate_model(count)
    rate ~ Exponential()
    @observe count ~ Poisson(rate)
end

@wren function batch_fallback_model(y)
    x ~ Normal()
    @batch for i in eachindex(y)
        @observe y[i] ~ Normal(x + i)
    end
end

@wren function batch_bounded_model(count)
    upper ~ Exponential()
    rate ~ Uniform(0.0, upper)
    @observe count ~ Poisson(rate)
end

@wren function batch_bounded_array_model(count)
    upper ~ Exponential()
    rate ~ iid(Uniform(0.0, upper), 2)
    @observe count ~ Poisson(sum(rate))
end

@wren function batch_nested_model(child)
    a ~ child
end

@wren function batch_branch_model(y)
    x ~ Normal()
    @trace if x > 0
        mu = shift(x)
    else
        mu = 2x - 1
    end
    @allowscalar for i in eachindex(y)
        @trace if x > 0
            @observe y[i] ~ Normal(mu)
        end
    end
    n = length(y)
    @allowscalar @observe y[n] ~ Normal(mu, 2.0)
end

@wren function batch_control_model(y, flag)
    x ~ Normal()
    if flag
        return x
    end
    @trace if x > 0
        @trace if x > 1
            @observe y ~ Normal(x)
        end
    end
end

@wren function batch_mutating_model(buffer, count)
    rate ~ Exponential()
    @allowscalar buffer[1] += rate
    @allowscalar @observe count ~ Poisson(buffer[1])
end

@wren function batch_array_branch(y)
    beta ~ iid(Normal(), 2)
    @allowscalar @trace if beta[1] > 0
        @observe y ~ Normal(sum(beta))
    else
        @observe y ~ Normal(2beta[1] - beta[2])
    end
end

batch_vecmodel(model, values; adtype=nothing) =
    VecModel(model, adtype; latent_source=FromValues(values))

@testset "Reactant - prepared parameter batches" begin
    X = reshape(log.([0.5, 1.5, 3.0, 5.0]), 1, :)
    rates = exp.(vec(X))
    rate_values = VarNamedTuple(rate=1.5)
    normal_values = VarNamedTuple(x=1.0)
    adtype = AutoReactant(AutoEnzyme(; mode=Reverse))
    reverse = AutoEnzyme(; mode=Reverse)
    forward = AutoEnzyme(; mode=Forward)
    vm = batch_vecmodel(batch_rate_model(3), rate_values)
    batch = prepare_batch(vm, X)
    expected = vcat(reshape(-rates, 1, :), reshape(3vec(X) - rates .- log(6.0), 1, :), -X)
    @test Array(batch(X)) ≈ expected
    joint = prepare_batch(vm, X, logjoint_transformed; adtype=reverse)
    values, gradients = joint(X)
    @test vec(Array(values)) ≈ vec(expected[1, :] + expected[2, :] - expected[3, :])
    @test vec(Array(gradients)) ≈ 4 .- 2rates
    resident = Reactant.to_rarray(X[:, [4, 2, 1, 3]])
    @test Array(batch(resident)) ≈ expected[:, [4, 2, 1, 3]]
    @test Array(resident) == X[:, [4, 2, 1, 3]]
    @test vec(Array(last(joint(resident)))) ≈ (4 .- 2rates)[[4, 2, 1, 3]]
    container, enabled = (; batch), Reactant.to_rarray([1])
    compiled = Reactant.@compile guarded_batch(container, resident, enabled)
    @test Array(compiled(container, resident, enabled)) ≈ expected[:, [4, 2, 1, 3]]
    @test Array(compiled(container, Reactant.to_rarray(X), enabled)) ≈ expected
    @test Array(compiled(container, resident, Reactant.to_rarray([0]))) ≈
          Array(batch(-X[:, [4, 2, 1, 3]]))
    joint_container = (; batch=joint)
    compiled_joint = Reactant.@compile guarded_batch(joint_container, resident, enabled)
    values, gradients = compiled_joint(joint_container, resident, enabled)
    @test vec(Array(values)) ≈
          vec(expected[1, :] + expected[2, :] - expected[3, :])[[4, 2, 1, 3]]
    @test vec(Array(gradients)) ≈ (4 .- 2rates)[[4, 2, 1, 3]]
    GC.gc()
    @test Array(batch(X)) ≈ expected
    @test size(prepare_batch(vm, zeros(1, 0))(zeros(1, 0))) == (3, 0)
    empty_batch = prepare_batch(vm, zeros(1, 0), loglikelihood; adtype=reverse)
    empty_values, empty_gradients = empty_batch(zeros(1, 0))
    @test (size(empty_values), size(empty_gradients)) == ((1, 0), (1, 1, 0))
    fixed = batch_vecmodel(batch_rate_model(3) | (rate=2.0,), VarNamedTuple())
    values, gradients =
        prepare_batch(fixed, zeros(0, 3), loglikelihood; adtype=reverse)(zeros(0, 3))
    @test vec(Array(values)) ≈ fill(lp(fixed, Float64[]), 3)
    @test size(gradients) == (1, 0, 3)
    empty_outputs = prepare_batch(vm, X, accs -> Float64[]; adtype=forward)
    values, gradients = empty_outputs(X)
    @test size(values) == (0, 4)
    @test size(gradients) == (0, 1, 4)
    empty_container = (; batch=empty_outputs)
    compiled_empty = Reactant.@compile guarded_batch(empty_container, resident, enabled)
    values, gradients = compiled_empty(empty_container, resident, enabled)
    @test size(values) == (0, 4) && size(gradients) == (0, 1, 4)
    selected(accs) = vcat(parameters(accs)[@vn(rate)], loglikelihood(accs))
    selected_accs = AccumulatorTuple(ParamsAccumulator(), LogLikelihoodAccumulator())
    with_params = prepare_batch(vm, X, selected; accs=selected_accs)
    @test Array(with_params(X)) ≈ vcat(reshape(rates, 1, :), expected[2:2, :])
    seed = CounterAccumulator([7.0])
    counter =
        prepare_batch(vm, X, accs -> accs[:counter].values; accs=AccumulatorTuple(seed))
    seed.values[1] = 99.0
    counter_container = (; batch=counter)
    compiled_counter = Reactant.@compile guarded_batch(counter_container, resident, enabled)
    for _ in 1:2
        @test Array(counter(X)) == fill(8.0, 1, 4)
        @test Array(compiled_counter(counter_container, resident, enabled)) ==
              fill(8.0, 1, 4)
    end
    differentiated_counter = prepare_batch(
        vm,
        X,
        accs -> accs[:counter].values;
        accs=AccumulatorTuple(CounterAccumulator([7.0])),
        adtype=forward,
    )
    for _ in 1:2
        values, gradients = differentiated_counter(X)
        @test Array(values) == fill(8.0, 1, 4)
        @test Array(gradients) == zeros(1, 1, 4)
    end

    points = reshape([-2.0, -0.5, 0.5, 2.0], 1, :)
    y = [0.2, 0.4]
    branches = batch_vecmodel(batch_branch_model(y), normal_values)
    expected_branch = map(vec(points)) do x
        prior = logdensityof(Normal(), x)
        if x > 0
            mu = shift(x)
            prior += sum(logdensityof.(Ref(Normal(mu)), y))
        else
            mu = 2x - 1
        end
        prior + logdensityof(Normal(mu, 2.0), last(y))
    end
    @test vec(Array(prepare_batch(branches, points, logjoint_transformed)(points))) ≈
          expected_branch
    for backend in (forward, reverse)
        constant_batch = prepare_batch(branches, points, logjac; adtype=backend)
        values, gradients = constant_batch(points)
        @test Array(values) == zeros(1, 4)
        @test Array(gradients) == zeros(1, 1, 4)
    end

    fallback = batch_vecmodel(batch_fallback_model(y), normal_values)
    expected_fallback = [
        logdensityof(Normal(), x) +
        sum(logdensityof(Normal(x + i), y[i]) for i in eachindex(y)) for
        x in vec(points)
    ]
    @test vec(Array(prepare_batch(fallback, points, logjoint_transformed)(points))) ≈
          expected_fallback

    bounded_values = VarNamedTuple(upper=2.0, rate=0.75)
    bounded = batch_vecmodel(batch_bounded_model(3), bounded_values)
    BX = [-0.7 0.2 1.0 0.5; -1.0 0.5 1.5 -0.2]
    upper = exp.(BX[1, :])
    fraction = 1 ./ (1 .+ exp.(-BX[2, :]))
    rate = upper .* fraction
    expected_bounded = vcat(
        reshape(-upper - log.(upper), 1, :),
        reshape(3log.(rate) - rate .- log(6.0), 1, :),
        reshape(-2BX[1, :] - log.(fraction) - log1p.(-fraction), 1, :),
    )
    @test Array(prepare_batch(bounded, BX)(BX)) ≈ expected_bounded
    component_batch = prepare_batch(bounded, BX; adtype=forward)
    values, gradients = component_batch(BX)
    expected_gradients = zeros(3, 2, 4)
    expected_gradients[1, 1, :] = -upper .- 1
    expected_gradients[2, 1, :] = 3 .- rate
    expected_gradients[2, 2, :] = (3 .- rate) .* (1 .- fraction)
    expected_gradients[3, 1, :] .= -2
    expected_gradients[3, 2, :] = 2fraction .- 1
    @test Array(values) ≈ expected_bounded
    @test Array(gradients) ≈ expected_gradients
    component_container = (; batch=component_batch)
    component_points = Reactant.to_rarray(BX)
    compiled_components =
        Reactant.@compile guarded_batch(component_container, component_points, enabled)
    values, gradients = compiled_components(component_container, component_points, enabled)
    @test Array(values) ≈ expected_bounded
    @test Array(gradients) ≈ expected_gradients

    arrays = batch_vecmodel(
        batch_bounded_array_model(3),
        VarNamedTuple(upper=2.0, rate=[0.5, 0.75]),
    )
    AX = vcat(BX, 0.25 .- BX[2:2, :])
    expected_arrays = reduce(hcat, map(eachcol(AX)) do x
        _, accs = evaluate(arrays, x)
        vcat(logprior(accs), loglikelihood(accs), logjac(accs))
    end)
    array_batch = prepare_batch(arrays, AX)
    @test Array(array_batch(AX)) ≈ expected_arrays
    array_container, array_points = (; batch=array_batch), Reactant.to_rarray(AX)
    compiled_arrays =
        Reactant.@compile guarded_batch(array_container, array_points, enabled)
    @test Array(compiled_arrays(array_container, array_points, enabled)) ≈ expected_arrays

    # Model preparation already evaluated the += once, leaving the prepared seed at 3.5.
    expected_mutation = 3log.(3.5 .+ rates) - (3.5 .+ rates) .- log(6.0)
    for model in
        (batch_mutating_model([2.0], 3), batch_mutating_model([0.0], 3) | (buffer=[2.0],))
        mutating = batch_vecmodel(model, rate_values)
        isolated = prepare_batch(mutating, X, loglikelihood)
        for _ in 1:2
            @test vec(Array(isolated(X))) ≈ expected_mutation
        end
        differentiated = prepare_batch(mutating, X, loglikelihood; adtype=reverse)
        for _ in 1:2
            values, gradients = differentiated(X)
            @test vec(Array(values)) ≈ expected_mutation
            @test vec(Array(gradients)) ≈ rates .* (3 ./ (3.5 .+ rates) .- 1)
        end
    end

    nested_values = @vnt a.x := 1.0
    for model in (
        batch_nested_model(batch_branch_model(y)),
        batch_nested_model(batch_branch_model([0.1])) | (child=batch_branch_model(y),),
    )
        nested = prepare_batch(
            batch_vecmodel(model, nested_values),
            points,
            logjoint_transformed,
        )
        @test vec(Array(nested(points))) ≈ expected_branch
    end

    early = batch_vecmodel(batch_control_model(0.2, true), normal_values)
    normal_prior = logdensityof.(Ref(Normal()), vec(points))
    @test vec(Array(prepare_batch(early, points, logjoint_transformed)(points))) ≈
          normal_prior
    nested_if = batch_vecmodel(batch_control_model(0.2, false), normal_values)
    nested_expected = copy(normal_prior)
    nested_expected[end] += logdensityof(Normal(2.0), 0.2)
    @test vec(Array(prepare_batch(nested_if, points, logjoint_transformed)(points))) ≈
          nested_expected

    # A final conditional has an implicit accumulator/nothing return value.
    control_ad = batch_vecmodel(batch_control_model(0.2, false), normal_values; adtype)
    for x in (-2.0, 0.5, 2.0)
        @test evaluate(control_ad, [x]) == evaluate(nested_if, [x])
    end

    array_vm = batch_vecmodel(batch_array_branch(0.2), VarNamedTuple(beta=[1.0, 0.5]))
    array_points = vcat(points, [0.3 -0.1 0.2 0.4])
    array_batch =
        prepare_batch(array_vm, array_points, logjoint_transformed; adtype=reverse)
    values, gradients = array_batch(array_points)
    @test vec(Array(values)) ≈ [lp(array_vm, x) for x in eachcol(array_points)]
    @test dropdims(Array(gradients); dims=1) ≈ [11.0 2.7 -1.0 -4.2; -4.8 -1.0 -0.7 -2.6]

    nonfinite = accs -> [-Inf, loglikelihood(accs)]
    values, gradients = prepare_batch(vm, X, nonfinite; adtype=forward)(X)
    @test all(Array(values)[1, :] .== -Inf)
    @test Array(values)[2, :] ≈ expected[2, :]
    @test Array(gradients) ≈ reshape(vcat(zeros(1, 4), (3 .- rates)'), 2, 1, 4)
end

end # module WrenCoreReactantTests
