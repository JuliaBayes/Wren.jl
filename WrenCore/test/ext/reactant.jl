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
        vecmodel = VecModel(prep_model(); lp=REACTANT_AD, lp_and_grad=REACTANT_AD)
        params = vector_parameters(vecmodel)
        @test lp(vecmodel, view(params, :)) isa Float64
        @test lp_and_grad(vecmodel, view(params, :)) isa Tuple{Float64,Vector{Float64}}
        @test lp(vecmodel, Fill(1.0, 1)) isa Float64
        @test lp_and_grad(vecmodel, Fill(1.0, 1)) isa Tuple{Float64,Vector{Float64}}
    end

    @testset "lp and lp_and_grad can be prepared separately" begin
        @wren function separate_preps()
            x ~ Normal()
        end
        params = [0.5]
        expected = logdensityof(Normal(), 0.5)

        vm_lp_only = VecModel(separate_preps(); lp=REACTANT_AD)
        @test lp(vm_lp_only, params) ≈ expected
        @test_throws ArgumentError lp_and_grad(vm_lp_only, params)

        vm_grad_only = VecModel(separate_preps(); lp_and_grad=REACTANT_AD)
        @test lp(vm_grad_only, params) ≈ expected
        value, grad = lp_and_grad(vm_grad_only, params)
        @test value ≈ expected
        @test grad ≈ [-0.5]
    end

    @testset "lp without a backend can be traced" begin
        # The @trace is important: Reactant can't trace it inside the model's usual
        # evaluation function, so this checks that the Reactant-compatible one is used.
        @wren function traced_if_no_backend(y)
            x ~ Normal()
            @trace if x > 0
                @observe y ~ Normal(x)
            end
        end
        vm = VecModel(traced_if_no_backend(2.0))
        vm_lp(params) = lp(vm, params)
        lp_rx = @compile vm_lp(Reactant.to_rarray([1.0]))
        for x in [-2.0, 2.0]
            @test Float64(lp_rx(Reactant.to_rarray([x]))) ≈ lp(vm, [x])
        end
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
            vm_rx = VecModel(
                traced_if_again(2.0);
                lp=REACTANT_AD,
                lp_and_grad=REACTANT_AD,
                latent_source=initial,
            )
            vm_ref = VecModel(
                traced_if_again(2.0);
                lp_and_grad=REF_ADTYPE,
                latent_source=initial,
            )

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

end # module WrenCoreReactantTests
