module GalleryTests

import Enzyme, ForwardDiff, Mooncake
using StableRNGs: StableRNG
using Test
using WrenCore

# Each entry is a file defining a module with a `MODELS` named tuple.
const GALLERY_ENTRIES = ["stochastic_volatility/stochastic_volatility.jl"]

const ADTYPES = [DEFAULT_AD, AutoMooncake()]

@testset verbose=true "gallery" begin
    @testset "$entry" for entry in GALLERY_ENTRIES
        mod = include(joinpath(@__DIR__, entry))
        @testset "$name" for (name, model) in pairs(mod.MODELS)
            @testset "$adtype" for adtype in ADTYPES
                # Compares log density and gradient against ForwardDiff (the default
                # reference), and throws if they don't match.
                @test test_ad(
                    model,
                    adtype;
                    latent_source=FromPrior(StableRNG(468)),
                    verbose=false,
                ) isa ADTestResult
            end
        end
    end
end

end # module GalleryTests
