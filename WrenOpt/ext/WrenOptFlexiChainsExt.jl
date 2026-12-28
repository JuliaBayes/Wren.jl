module WrenOptFlexiChainsExt

import FlexiChains
import WrenCore
import WrenOpt

whole_site(vn::WrenCore.VarName{S}) where {S} = vn == WrenCore.VarName{S}() ? S : nothing

function replay(r, rng, params, model)
    values = if r.conditional isa WrenOpt.RegressionConditional
        # simulate already collects the parameters in model order.
        retained = WrenCore.parameters(r.reduced, params)
        WrenOpt.regression_draw(r.original, r.conditional, rng, retained)
    else
        r(rng, params)
    end
    return WrenCore.simulate(model, values)
end

function (r::WrenOpt.Reconstruction)(rng, chain::FlexiChains.VNChain)
    sites = FlexiChains.parameters(chain)
    names = Tuple(map(whole_site, sites))
    # Prepare the full, normalized score once for every draw in the chain.
    model =
        r.conditional isa WrenOpt.RegressionConditional ?
        WrenOpt.optimize_model(r.original) : r.original
    results = if nothing in names
        # A chain can store separate entries such as b[1] and b[2].
        map(FlexiChains.parameters_at(chain)) do params
            replay(r, rng, params, model)
        end
    else
        # Read each column once, then specialize the draw loop on its types.
        columns = NamedTuple{names}(map(vn -> chain[vn], sites))
        reconstruct_columns(r, rng, columns, size(chain), model)
    end
    return WrenCore.to_flexichain(
        results;
        iter_indices=FlexiChains.iter_indices(chain),
        chain_indices=FlexiChains.chain_indices(chain),
    )
end

function reconstruct_columns(r, rng, columns, dims, model)
    return map(CartesianIndices(dims)) do i
        params = WrenCore.VarNamedTuple(; map(col -> col[i], columns)...)
        replay(r, rng, params, model)
    end
end

end
