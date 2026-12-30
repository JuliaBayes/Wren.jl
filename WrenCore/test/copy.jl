module WrenCopyTests

@info "testing copy.jl"

using PDMats: PDMat
using WrenCore
using Test

get_matrix(p::PDMat) = p.mat
get_matrix(m::Matrix) = m

# These are internal functions, but copying too much still gives correct results (just more
# slowly), so problems with them are hard to detect by only running models.
@testset "copy.jl" begin
    parent_array = zeros(10_000)
    v = view(parent_array, 1:2)
    pdmat = PDMat([2.0 0.0; 0.0 2.0])
    struct Record
        x::Vector{Float64}
    end

    # Each case has the argument to copy, a function to get a (mutable) array out of it, and
    # the expected type of the copy made on model construction.
    cases = (
        ("array", zeros(2), identity, Vector{Float64}),
        ("view", v, identity, Vector{Float64}),
        ("reshaped view", reshape(v, 2, 1), identity, Matrix{Float64}),
        ("view of arrays", view([[0.0], [0.0]], 1:1), first, Vector{Vector{Float64}}),
        # PDMats: https://github.com/JuliaBayes/Wren.jl/issues/507
        ("PDMat", pdmat, get_matrix, typeof(pdmat)),
        ("struct", Record(zeros(2)), r -> r.x, Record),
        ("tuple", (v, 1.0), first, Tuple{Vector{Float64},Float64}),
        (
            "nested tuples",
            (; a=(pdmat, v)),
            nt -> get_matrix(nt.a[1]),
            @NamedTuple{a::Tuple{typeof(pdmat),Vector{Float64}}},
        ),
    )

    @testset "$name" for (name, arg, get_array, T) in cases
        @test WrenCore._copy_on_model_construction(arg) isa T

        @testset "$f" for f in (
            WrenCore._copy_on_model_construction,
            WrenCore._copy_on_model_evaluation_enzyme,
        )
            copied = @inferred f(arg)
            # Copying should not change underlying data
            @test get_array(copied) == get_array(arg)
            # Parents of views should not be copied
            @test Base.summarysize(copied) < sizeof(parent_array)
            # Writing to the copy should not affect the original
            get_array(copied)[1] += 1.0
            @test get_array(copied) != get_array(arg)
        end
    end
end

end # module WrenCopyTests
