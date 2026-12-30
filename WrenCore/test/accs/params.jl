module WrenAccsParamsTests

@info "testing accs/params.jl"

using WrenCore
using Test

# we don't ever draw from / calculate log-densities here -- it just exists so that
# we can pass some params through the model.
struct DummyDist end

@testset "collected parameters are independent copies: $name" for (name, x, get_array) in (
    ("vector", view(zeros(6), 1:4), identity),
    ("matrix", reshape(view(zeros(6), 1:4), 2, 2), identity),
    ("NamedTuple", (a=view(zeros(6), 1:4), b=0.0), x -> x.a),
    ("Tuple", (view(zeros(6), 1:4), 0.0), first),
    ("nested NamedTuple", (a=(b=view(zeros(6), 1:4), c=0.0), d=0.0), x -> x.a.b),
)
    @wren function mutates_latent(get_array)
        x ~ DummyDist()
        get_array(x)[1] = 100.0
    end
    params = parameters(mutates_latent(get_array), VarNamedTuple(; x))

    @testset "later mutation in the model is not visible" begin
        @test get_array(params[@vn(x)])[1] == 0.0
    end
    # test that views are resolved into Arrays - see _safe_copy in accs/params.jl
    @testset "not stored as a view" begin
        @test get_array(params[@vn(x)]) isa Array
    end
end

@testset "collected parameters are independent copies: view of non-numbers" begin
    # this tests the fallback method `_safe_copy(val::ArrayView) = deepcopy(collect(val))`
    @wren function mutates_nested_latent()
        x ~ DummyDist()
        x[1][1] = 100.0
    end
    values = [[0.0], [0.0], [0.0]]
    latents = FromValues(VarNamedTuple(; x=view(values, 1:2)))
    params = parameters(mutates_nested_latent(), latents)

    @testset "later mutation in the model is not visible" begin
        @test params[@vn(x)][1] == [0.0]
    end
    @testset "not stored as a view" begin
        @test params[@vn(x)] isa Array
    end
end

end # module WrenAccsParamsTests
