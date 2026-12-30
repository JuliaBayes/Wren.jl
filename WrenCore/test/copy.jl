module WrenCopyTests

@info "testing copy.jl"

using WrenCore
using Test

# `copy` on an AbstractArray subtype like this returns a plain Array.
struct WrappedMatrix <: AbstractMatrix{Float64}
    data::Matrix{Float64}
end
Base.size(w::WrappedMatrix) = size(w.data)
Base.getindex(w::WrappedMatrix, i::Int, j::Int) = w.data[i, j]
Base.setindex!(w::WrappedMatrix, val, i::Int, j::Int) = (w.data[i, j] = val)

struct Record
    x::Vector{Float64}
end

# These are internal functions, but copying too much still gives correct results (just more
# slowly), so problems with them are hard to detect by only running models.
@testset "copy.jl" begin
    parent_array = zeros(10_000)
    v = view(parent_array, 1:2)
    w = WrappedMatrix(zeros(2, 2))

    # Each case has the argument to copy, a function to get an array out of it, and the
    # expected type of the copy made on model construction.
    cases = (
        ("array", zeros(2), identity, Vector{Float64}),
        ("view", v, identity, Vector{Float64}),
        ("reshaped view", reshape(v, 2, 1), identity, Matrix{Float64}),
        ("view of arrays", view([[0.0], [0.0]], 1:1), first, Vector{Vector{Float64}}),
        ("custom array", w, identity, WrappedMatrix),
        ("struct", Record(zeros(2)), r -> r.x, Record),
        ("tuple", (v, 1.0), first, Tuple{Vector{Float64},Float64}),
        (
            "nested tuples",
            (; a=(w, v)),
            nt -> nt.a[1],
            @NamedTuple{a::Tuple{WrappedMatrix,Vector{Float64}}},
        ),
    )

    @testset "$f" for f in (
        WrenCore._copy_on_model_construction,
        WrenCore._copy_on_model_evaluation_enzyme,
    )
        @testset "$name" for (name, arg, get_array, _) in cases
            copied = @inferred f(arg)
            @test get_array(copied) == get_array(arg)
            # Parents of views should not be copied.
            @test Base.summarysize(copied) < sizeof(parent_array)
            # Writing to the copy should not affect the original.
            get_array(copied)[1] = 1.0
            @test get_array(arg)[1] == 0.0
        end

        @testset "$(typeof(arg))" for arg in (1, :hello, "hello")
            @test @inferred(f(arg)) == arg
        end
    end

    @testset "type of copy on model construction: $name" for (name, arg, _, T) in cases
        @test WrenCore._copy_on_model_construction(arg) isa T
    end
end

end # module WrenCopyTests
