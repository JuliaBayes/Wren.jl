module WrenOptFlexiChainsExt

import FlexiChains
import WrenCore
import WrenOpt

whole_site(vn::WrenCore.VarName{S}) where {S} = vn == WrenCore.VarName{S}() ? S : nothing

function (r::WrenOpt.Reconstruction)(rng, chain::FlexiChains.VNChain)
    sites = FlexiChains.parameters(chain)
    names = Tuple(map(whole_site, sites))
    results = if nothing in names
        # A chain can store separate entries such as b[1] and b[2].
        map(FlexiChains.parameters_at(chain)) do params
            WrenCore.simulate(r.original, r(rng, params))
        end
    else
        # Read each column once, then specialize the draw loop on its types.
        columns = NamedTuple{names}(map(vn -> chain[vn], sites))
        reconstruct_columns(r, rng, columns, size(chain))
    end
    return WrenCore.to_flexichain(
        results;
        iter_indices=FlexiChains.iter_indices(chain),
        chain_indices=FlexiChains.chain_indices(chain),
    )
end

function reconstruct_columns(r, rng, columns, dims)
    return map(CartesianIndices(dims)) do i
        params = WrenCore.VarNamedTuple(; map(col -> col[i], columns)...)
        WrenCore.simulate(r.original, r(rng, params))
    end
end

end
