# A loop of indexed draws can share a Normal normalizer. Keep the loop of
# individual sample sites for simulation, named values and custom accumulators.
struct NormalLoop <: AbstractWrenExpr
    loop::WrenExpr
    site::Sample
    location::Union{Number,Symbol,Nothing}
    standardize::Bool
end

innovation(site) = WrenCore._with_rhs(site, :($Innovation($(syntax(site.rhs)))))

function normal_loop(scope, stmt, output, previous)
    header, body = stmt.args
    isexpr(header, :(=), 2) && isexpr(body, :block) || return nothing
    idx, iters = header.args
    idx isa Symbol && isexpr(iters, :call) && simple_argument(iters) || return nothing
    f = binding(scope, first(iters.args))
    (f === (:) || f === eachindex) || return nothing
    sites = filter(x -> !(x isa LineNumberNode), body.args)
    length(sites) == 1 || return nothing
    site = only(sites)
    site isa Sample && distribution(scope, site.rhs) === WD.Normal || return nothing
    name = indexed(site.lhs, idx)
    name in scope.buffers && name !== idx && length(site.rhs.args) == 3 || return nothing
    _, μ, σ = site.rhs.args
    σ !== idx && parameter_shape(scope, σ) == () || return nothing
    # A missing fixed location denotes the preceding state in a random walk.
    if isexpr(μ, :ref, 2) && first(μ.args) === name
        k = last(μ.args)
        isexpr(k, :call, 3) &&
        binding(scope, first(k.args)) === (-) &&
        k.args[2] === idx &&
        k.args[3] === 1 || return nothing
        μ = nothing
    else
        μ !== idx && parameter_shape(scope, μ) == () || return nothing
    end
    standardize = scope.aggressive && isbits(scope.conditioned) && sampled_scale(scope, σ)
    if standardize && μ === nothing && previous !== nothing
        start = output[previous]
        if start isa Sample &&
           indexed(start.lhs, 1) === name &&
           distribution(scope, start.rhs) === WD.Normal &&
           length(start.rhs.args) == 3 &&
           last(start.rhs.args) === σ
            output[previous] = innovation(start)
        end
    end
    return NormalLoop(stmt, site, μ, standardize)
end

function WrenCore.emit_model_expr(plan::NormalLoop, accs, conditioned, source, space, ctx)
    (; loop, site, location, standardize) = plan
    name = site.lhs_top_level_symbol
    σ = last(site.rhs.args)
    @gensym rows block
    header, body = loop.args
    idx, iters = header.args
    indices = WrenCore.emit_model_expr(iters, accs, conditioned, source, space, ctx)
    standardize && (body = WrenExpr(:block, Any[innovation(site)]))
    inner = WrenCore.emit_model_expr(body, accs, conditioned, source, space, ctx)
    return quote
        $rows = $indices
        $block =
            if $score_only($accs) &&
               $source isa $(WrenCore.FromVector{Vector{Float64}}) &&
               $space isa $(WrenCore.UnconstrainedSpace) &&
               $rows isa $(AbstractUnitRange{Int}) &&
               $(isempty)($rows) === false &&
               $name isa $(Vector{Float64}) &&
               $σ isa $(Union{Float64,Int}) &&
               $location isa $(Union{Float64,Int,Nothing})
                $state_range($source.vecinfo, $(Val(name)), $rows)
            end
        if $block === nothing
            for $idx in $rows
                $inner
            end
        else
            $accs = $normal_steps!(
                $name,
                $rows,
                $location,
                $σ,
                $(view)($source.params, $block),
                $(Val(standardize)),
                $accs,
            )
            nothing
        end
    end
end

# The vector layout belongs to Wren. Check its map before reading a block.
function state_range(info, ::Val{sym}, rows) where {sym}
    start = 0
    for i in rows
        vn = WrenCore.VarName{sym}(WrenCore.VarNames.Index((i,), (;)))
        entry = info.varname_to_rat[vn]
        entry.transform isa WrenCore.AsUnconstrainedVec || return nothing
        i == first(rows) && (start = first(entry.range))
        length(entry.range) == 1 && first(entry.range) - start == i-first(rows) ||
            return nothing
    end
    return start:(start+length(rows)-1)
end

function normal_steps!(x, indices, μ, σ, raw, ::Val{standardize}, accs) where {standardize}
    previous = μ === nothing ? x[first(indices)-1] : μ
    ss = 0.0
    for j in eachindex(raw)
        center = μ === nothing ? previous : μ
        if standardize
            z = raw[j]
            previous = center + σ * z
        else
            previous = raw[j]
            z = (previous - center) / σ
        end
        ss += abs2(z) / 2
        x[indices[j]] = previous
    end
    n = length(indices)
    jac = -n * log(σ)
    prior = WrenCore.getacc(accs, Val(:LogPrior))
    j = WrenCore.getacc(accs, Val(:LogJacobian))
    accs = WrenCore.setacc!!(accs, WrenCore.acclogp(prior, jac - ss - n * WD.log2π / 2))
    return WrenCore.setacc!!(accs, WrenCore.acclogp(j, standardize ? jac : 0.0))
end
