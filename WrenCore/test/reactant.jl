module WrenReactantTests

@info "testing reactant.jl"

using ADTypes: AutoReactant
using Enzyme: Enzyme
using Reactant
using Test
using WrenCore
using WrenDists

const offset = 0.3
shift(x) = x + offset

@testset "Reactant" begin
    adtype = AutoReactant(AutoEnzyme(; mode=Reverse))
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
            @observe y[n] ~ Normal(mu, 2.0)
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

    @testset "conversion preserves aliases" begin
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

    @testset "compiled prior draws" begin
        @wren function normal_prior()
            x ~ Normal()
            return x
        end

        model = Reactant.to_rarray(normal_prior())
        make_rng() = Reactant.ReactantRNG(Reactant.to_rarray(UInt64[1, 2]))
        rng = make_rng()
        draw = Reactant.@compile simulate(model, rng)
        draw_pair(rng) = ntuple(_ -> Float64(return_value(draw(model, rng))), 2)

        draws = draw_pair(rng)
        @test draws[1] != draws[2]
        @test draws == draw_pair(make_rng())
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
            buffer[1] += rate
            @observe count ~ Poisson(buffer[1])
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
end

end # module WrenReactantTests
