module WrenOptFlexiChainsExt

import FlexiChains
using OrderedCollections: OrderedDict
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
    model = WrenOpt.optimize_model(r.original)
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
    return reconstructed_chain(
        results;
        iter_indices=FlexiChains.iter_indices(chain),
        chain_indices=FlexiChains.chain_indices(chain),
    )
end

function reconstructed_chain(results; labels...)
    isempty(results) && return WrenCore.to_flexichain(results; labels...)
    # Match WrenCore's precedence when a parameter is also tracked.
    params = map(results) do r
        WrenCore.VarNames.densify!!(
            merge(WrenCore.tracked_quantities(r), WrenCore.parameters(r)),
        )
    end
    names = keys(first(params))
    # A partial array can have a different set of indices in each draw.
    # Leave missing entries and nested structures to WrenCore.
    if any(vn -> isnothing(whole_site(vn)), names) || !all(p -> keys(p) == names, params)
        return WrenCore.to_flexichain(results; labels...)
    end
    # Write one matrix per column instead of a dictionary per draw.
    data = OrderedDict{FlexiChains.ParameterOrExtra{<:WrenCore.VarName},Matrix}()
    for vn in names
        data[FlexiChains.Parameter(vn)] = map(p -> p[vn], params)
    end
    data[FlexiChains.Extra(:return_value)] = map(WrenCore.return_value, results)
    data[FlexiChains.Extra(:logprior)] = map(WrenCore.logprior, results)
    data[FlexiChains.Extra(:loglikelihood)] = map(WrenCore.loglikelihood, results)
    data[FlexiChains.Extra(:logjoint)] = map(WrenCore.logjoint, results)
    structures = map(WrenCore.VarNames.skeleton, params)
    return FlexiChains.VNChain(size(results)..., data; structures, labels...)
end

function reconstruct_columns(r, rng, columns, dims, model)
    return map(CartesianIndices(dims)) do i
        params = WrenCore.VarNamedTuple(; map(col -> col[i], columns)...)
        replay(r, rng, params, model)
    end
end

end
