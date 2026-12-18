module WrenCoreReactantTests

@info "testing reactant.jl"

using ADTypes: AutoReactant
using Reactant
using Test
using WrenCore
using WrenDists

const offset = 0.3
shift(x) = x + offset

const adtype = AutoReactant(DEFAULT_AD)

@testset "Reactant" begin

    @testset "compiled simulate" begin
        @wren function two_normal(y)
            x ~ Normal()
            @observe y ~ Normal(x)
        end
        y = 3.0

        model = two_normal(y)
        model_rx = Reactant.to_rarray(model)
        make_rng() = Reactant.ReactantRNG(Reactant.to_rarray(UInt64[1, 2]))
        rng_rx = make_rng()
        simulate_rx = Reactant.@compile simulate(model_rx, rng_rx)

        @testset "it runs" begin
            @test simulate_rx(model_rx, make_rng()) isa Any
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
            rng_rx = make_rng()

            res1 = simulate_rx(model_rx, rng_rx)
            res2 = simulate_rx(model_rx, rng_rx)
            @test Float64(parameters(res1)[@vn(x)]) != Float64(parameters(res2)[@vn(x)])

            res3 = simulate_rx(model_rx, make_rng())
            res4 = simulate_rx(model_rx, make_rng())
            @test Float64(parameters(res3)[@vn(x)]) == Float64(parameters(res4)[@vn(x)])
        end

        @testset "log-densities are correct" begin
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

        @testset "with the same model but converted again" begin
            model1_rx_again = Reactant.to_rarray(g1(y1); track_numbers=true)
            test_output_is_consistent(simulate_rx(model1_rx_again), y1)
            # and with a different value of `y`. Note that we need track_numbers=true
            # in order to make the scalar `y` be traced.
            y2 = 2.0
            model1_rx_new_y = Reactant.to_rarray(g1(y2); track_numbers=true)
            test_output_is_consistent(simulate_rx(model1_rx_new_y), y2)
        end

        @testset "with a different model" begin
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
        model_rx = Reactant.to_rarray(weird())
        simulate_rx = Reactant.@compile simulate(model_rx)
        # TODO(penelopeysm): Instead of testing that this just _runs_, we should _really_
        # like to test that the output (i.e. log-densities, when evaluated at a particular
        # point) are correct. However, calling `to_rarray(parameters(weird()))` already
        # fails. Much work is needed.
        @test simulate_rx(model_rx) isa Any
    end

    @testset "parameter-dependent bounds" begin
        @wren function bounded_model(count)
            upper ~ Exponential()
            rate ~ Uniform(0.0, upper)
            @observe count ~ Poisson(rate)
        end

        bounded = VecModel(
            bounded_model(3),
            adtype;
            latent_source=FromValues(VarNamedTuple(upper=2.0, rate=0.75)),
        )
        x = [0.2, 0.5]
        upper, fraction = exp(x[1]), 1 / (1 + exp(-x[2]))
        rate = upper * fraction
        value, gradient = lp_and_grad(bounded, x)
        @test value ≈
              -upper + x[1] + log(fraction) + log1p(-fraction) + 3log(rate) - rate -
              log(6.0)
        @test gradient ≈ [4 - upper - rate, 1 - 2fraction + (3 - rate) * (1 - fraction)]
    end

    @testset "repeated evaluation with mutable arguments" begin
        @wren function mutating_model(buffer, count)
            rate ~ Exponential()
            @allowscalar begin
                buffer[1] += rate
                @observe count ~ Poisson(buffer[1])
            end
        end

        mutating = VecModel(
            mutating_model([2.0], 3),
            adtype;
            lp_function=loglikelihood,
            latent_source=FromValues(VarNamedTuple(rate=1.5)),
        )
        x = [log(0.5)]
        value, gradient = lp_and_grad(mutating, x)
        repeated_value, repeated_gradient = lp_and_grad(mutating, x)
        @test value ≈ repeated_value
        @test gradient ≈ repeated_gradient
    end

    @testset "static and traced returns" begin
        @wren function control_model(y, flag)
            x ~ Normal()
            if flag
                return x
            end
            @trace if x > 0
                if x > 1
                    @observe y ~ Normal(x)
                end
            end
        end

        initial = FromValues(VarNamedTuple(x=1.0))
        early = VecModel(control_model(0.2, true), adtype; latent_source=initial)
        @test lp(early, [2.0]) ≈ logdensityof(Normal(), 2.0)
        terminal = VecModel(control_model(0.2, false), adtype; latent_source=initial)
        @test last(lp_and_grad(terminal, [2.0])) ≈ [-3.8]
    end

    @testset "model with branches" begin
        @wren function branch_model(y)
            x ~ Normal()
            @trace mu = if x > 0
                shift(x)
            else
                2x - 1
            end
            @trace for i in eachindex(y)
                @trace if x > 0
                    @observe y[i] ~ Normal(mu)
                end
            end
            n = length(y)
            @allowscalar @observe y[n] ~ Normal(mu, 2.0)
        end

        @testset "log density and gradient with branches" begin
            @wren function reactant_submodel(inner)
                x ~ inner
            end
            @wren function reactant_wrapped_submodel(wrapper)
                x ~ only(wrapper)
            end
            @wren function array_branch(y)
                beta ~ iid(Normal(), 2)
                @trace if beta[1] > 0
                    @observe y ~ Normal(sum(beta))
                else
                    @observe y ~ Normal(2beta[1] - beta[2])
                end
            end

            initial = FromValues(VarNamedTuple(x=1.0))
            y = [0.2, 0.4]
            conditioned = branch_model(zeros(length(y))) | (; y)
            branches = VecModel(conditioned, adtype; latent_source=initial)
            native_branches =
                VecModel(branch_model(y), AutoEnzyme(; mode=Reverse); latent_source=initial)
            nested = VecModel(
                reactant_submodel(branch_model(y)),
                adtype;
                latent_source=FromValues(@vnt x.x := 1.0),
            )
            wrapped = VecModel(
                reactant_wrapped_submodel((branch_model(y),)),
                adtype;
                latent_source=FromValues(@vnt x.x := 1.0),
            )
            for x in (-0.5, 0.5)
                mu = x > 0 ? shift(x) : 2x - 1
                expected =
                    logdensityof(Normal(), x) + logdensityof(Normal(mu, 2.0), last(y))
                expected_gradient = -x + (last(y) - mu) * (x > 0 ? 1 : 2) / 4
                if x > 0
                    expected += sum(logdensityof.(Ref(Normal(mu)), y))
                    expected_gradient += sum(y .- mu)
                end
                @test lp(branches, [x]) ≈ expected
                @test logjoint(simulate(branches, [x])) ≈ expected
                for vm in (branches, native_branches, nested, wrapped)
                    value, gradient = lp_and_grad(vm, [x])
                    @test value ≈ expected
                    @test gradient ≈ [expected_gradient]
                end
            end

            array_model = VecModel(
                array_branch(0.2),
                adtype;
                latent_source=FromValues(VarNamedTuple(beta=[1.0, 0.5])),
            )
            @test last(lp_and_grad(array_model, [0.5, 0.2])) ≈ [-1.0, -0.7]
        end

        @testset "direct model conversion" begin
            y = [0.2, 0.4]
            model = branch_model(y)
            function compile_joint(model, input)
                converted = Reactant.to_rarray(model)
                joint(m, x) =
                    Reactant.@allowscalar logjoint(simulate(m, VarNamedTuple(x=x[1])))
                return converted, Reactant.@compile joint(converted, input)
            end
            converted, compiled_joint = compile_joint(model, Reactant.to_rarray([0.5]))
            for x in (-0.5, 0.5)
                expected = logjoint(simulate(model, VarNamedTuple(x=x)))
                @test Float64(compiled_joint(converted, Reactant.to_rarray([x]))) ≈ expected
            end
        end
    end

end

end # module WrenCoreReactantTests
