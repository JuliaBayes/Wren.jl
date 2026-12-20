function rewrite(scope, stmts)
    output = copy(stmts)
    prune!(scope, output)
    merge_trials!(scope, output)
    final = findlast(s -> !(s isa LineNumberNode), output)
    previous = nothing
    for (i, stmt) in pairs(output)
        stmt isa LineNumberNode && continue
        if stmt isa Union{IID,Observe,Sample}
            output[i] = rewrite_iid(scope, stmt, i == final)
        elseif stmt isa Batch || isexpr(stmt, :for, 2)
            output[i] = rewrite_loop(scope, stmt, output, previous)
        end
        previous = i
    end
    for i in eachindex(output)
        output[i] === stmts[i] || continue
        if isexpr(output[i], :(=), 2)
            name = first(output[i].args)
            if scope.uses[name] == 1 && get(scope.observed, name, nothing) !== nothing
                output[i] = OtherStatement(nothing)
                continue
            end
        end
        folded = fold_data(scope, output[i])
        output[i] =
            folded isa Union{AbstractWrenExpr,LineNumberNode} ? folded :
            OtherStatement(folded)
    end
    return output
end

# These reductions can dominate a grouped likelihood even after its rows are
# compressed. A precomputed dimension also stays static under Reactant tracing.
fold_data(scope, x) = x
function fold_data(scope, x::AddLogLikelihood)
    expr = fold_data(scope, simplify_penalty(scope, x.expr))
    return expr === x.expr ? x : AddLogLikelihood(x.name, expr)
end
function fold_data(scope, x::IID)
    dims = fold_data(scope, x.size)
    tilde = fold_data(scope, x.tilde)
    return dims === x.size && tilde === x.tilde ? x : IID(tilde, dims)
end
function fold_data(scope, x::Union{Observe,Sample})
    rhs = fold_data(scope, x.rhs)
    return rhs === x.rhs ? x : WrenCore._with_rhs(x, rhs)
end
function fold_data(scope, x::Union{Expr,WrenExpr})
    if unary_broadcast(x)
        return repeated_map(scope, x)
    elseif isexpr(x, :call)
        f = binding(scope, first(x.args))
        if length(x.args) == 2 && f in (sum, prod, minimum, maximum)
            data = fixed(scope, last(x.args))
            data isa DataArray && !isempty(data) && return f(data)
        elseif f === sum && length(x.args) == 3 && binding(scope, x.args[2]) in (abs, abs2)
            data = fixed(scope, last(x.args))
            data isa DataArray &&
                !isempty(data) &&
                return sum(binding(scope, x.args[2]), data)
        end
    end
    x.head in (:call, :(=), :tuple) || return x
    args = map(a -> fold_data(scope, a), x.args)
    all(i -> args[i] === x.args[i], eachindex(args)) && return x
    return x isa Expr ? Expr(x.head, args...) : WrenExpr(x.head, args)
end

function distribution(scope, rhs, family=WD.UnivariateDist)
    isexpr(rhs, :call) && simple_argument(rhs) || return nothing
    D = binding(scope, first(rhs.args))
    return D isa Type && D <: family ? D : nothing
end

function fixed_parameter(scope, rhs)
    return length(rhs.args) == 1 ? 1 : fixed(scope, rhs.args[2])
end

function rewrite_iid(scope, stmt, final)
    site = stmt isa IID ? stmt.tilde : stmt
    name = site.lhs
    name isa Symbol || return stmt
    y = observations(scope, site, name)
    data = y
    if y isa DataNumber && !(stmt isa IID)
        # A single binomial site still has a fixed log binomial coefficient.
        rhs, dims = site.rhs, nothing
        distribution(scope, rhs) in (WD.Binomial, WD.BinomialLogit) || return stmt
        data = (y,)
    elseif !(y isa DataArray && length(y) > 1)
        return stmt
    elseif stmt isa IID
        rhs, dims = site.rhs, stmt.size
    else
        isexpr(site.rhs, :call, 3) || return stmt
        f, rhs, dims = site.rhs.args
        binding(scope, f) === WrenCore.iid || return stmt
    end
    D = distribution(scope, rhs, WD.WrenDist)
    D === nothing && return stmt
    if dims !== nothing
        shape = dimensions(scope, dims)
        shape isa Int && (shape = (shape,))
        shape isa Dims || return stmt
        if D <: WD.MultivariateDist
            y isa Array && ndims(y) >= 2 && size(y, 1) > 0 || return stmt
            shape == Base.tail(size(y)) || return stmt
            data = reshape(y, size(y, 1), :)
            size(data, 2) > 1 || return stmt
        else
            shape == size(y) || return stmt
        end
    elseif D <: WD.MultivariateDist ||
           (stmt isa IID && site isa Sample && !haskey(scope.args, name))
        return stmt
    end
    stats = summarize(D, data, fixed_parameter(scope, rhs))
    stats === nothing && return stmt
    value = :($score($(syntax(rhs)), $(QuoteNode(stats))))
    term = AddLogLikelihood(site.name, value)
    # A final observation returns the array. Earlier observations only need
    # the summary, so the conversion can disappear if nothing else reads it.
    if !final && D !== WD.Multinomial && get(scope.observed, name, nothing) !== nothing
        drop_reads!(scope, name)
        drop_reads!(scope, dims)
        return term
    end
    # A tilde also binds a conditioned sample and evaluates to its observed value.
    result = site isa Sample ? :($name = $(QuoteNode(y))) : name
    block = WrenExpr(:block, Any[term, result])
    if D === WD.Multinomial
        # Rounding per-column factorials in Float32 can change the mass substantially.
        p = last(rhs.args)
        p isa Symbol || return stmt
        return Rewrite(stmt, block, scope.conditioned, :($wide_slope($p)))
    end
    return block
end

# Replacing a vector gather by scalar reads can hide invalid indexing.
# In Julia a scalar accepts x[1] but rejects x[[1, 1]].
function known_gathers(scope, x)
    x isa Union{Expr,WrenExpr} || return true
    if isexpr(x, :ref)
        return parameter_shape(scope, first(x.args)) isa Tuple{Int}
    end
    return all(arg -> known_gathers(scope, arg), x.args)
end

function observation_loop(scope, stmt)
    if stmt isa Batch
        idx, iters, body = stmt.loop_idx, stmt.loop_iters, stmt.body
    else
        header, body = stmt.args
        isexpr(header, :(=), 2) || return nothing
        idx, iters = header.args
    end
    isexpr(body, :block) || return nothing
    sites = filter(x -> !(x isa LineNumberNode), body.args)
    length(sites) == 1 || return nothing
    site = only(sites)
    site isa Union{Observe,Sample} || return nothing
    isexpr(site.lhs, :ref, 2) && last(site.lhs.args) === idx || return nothing
    name = first(site.lhs.args)
    y = observations(scope, site, name)
    y isa DataArray && full_range(scope, iters, y) || return nothing
    return (; site, idx, iters, y)
end

function rewrite_loop(scope, stmt, output, previous)
    loop = observation_loop(scope, stmt)
    loop === nothing && return stmt
    (; site, idx, y) = loop
    length(y) > 1 || return stmt
    D = distribution(scope, site.rhs)
    D === nothing && return stmt
    rhs = syntax(site.rhs)
    if !WrenCore.occurs_in_expr(rhs, idx)
        stats = summarize(D, y, fixed_parameter(scope, rhs))
        stats === nothing && return stmt
        if get(scope.observed, first(site.lhs.args), nothing) !== nothing
            drop_reads!(scope, site.lhs)
            drop_reads!(scope, loop.iters)
        end
        return AddLogLikelihood(site.name, :($score($rhs, $(QuoteNode(stats)))))
    end
    stmt isa Batch && stmt.force && return stmt
    if stmt isa Batch
        value = indexed_score(scope, D, rhs, idx, y)
        value === nothing || return AddLogLikelihood(site.name, value)
    end
    # Inline a predictor only when this observation is its sole consumer.
    # Keep a tracked predictor available on request.
    assigned = nothing
    prior = previous === nothing ? nothing : output[previous]
    replacement = OtherStatement(nothing)
    if prior isa TrackedQuantity
        name = prior.name
        if scope.writes[name] == 1 &&
           get(scope.uses, name, 0) == 1 &&
           rhs.args[2] == :($name[$idx]) &&
           known_gathers(scope, prior.expr)
            assigned = prior.expr
            replacement =
                TrackedQuantity(name, assigned, false, prior.tqs_triggering_evaluation)
        end
    elseif isexpr(prior, :(=), 2)
        name, expr = prior.args
        if scope.writes[name] == 1 && scope.uses[name] == 2
            if rhs.args[2] == :($name[$idx])
                assigned = expr
            elseif D === WD.Categorical && length(rhs.args) == 2
                value = categorical_product(scope, name, expr, rhs.args[2], idx, y)
                if value !== nothing
                    output[previous] = OtherStatement(nothing)
                    return AddLogLikelihood(site.name, value)
                end
            end
        end
    end
    if y isa Vector
        term = fixed_rows(scope, D, rhs, idx, y, assigned)
        if term !== nothing
            assigned === nothing || (output[previous] = replacement)
            return Rewrite(
                stmt,
                AddLogLikelihood(site.name, term.value),
                scope.conditioned,
                term.guard,
            )
        end
    end
    if D === WD.Normal && y isa Vector
        reg = regression(scope, assigned, rhs, idx, y)
        if reg === nothing && assigned !== nothing
            reg = grouped_regression(scope, assigned, y, rhs, idx)
            reg === nothing && (reg = crossed_regression(scope, assigned, y, rhs, idx))
        end
        if reg !== nothing
            # The assignment and its only consumer must take the same path.
            if assigned !== nothing
                output[previous] =
                    Rewrite(output[previous], replacement, scope.conditioned, reg.guard)
            end
            return Rewrite(
                stmt,
                AddLogLikelihood(site.name, reg.value),
                scope.conditioned,
                reg.guard,
            )
        end
    end
    reduced = group_observations(scope, stmt, site, D, idx, rhs, y, assigned)
    if reduced === stmt && assigned !== nothing
        value = predictor_score(scope, D, assigned, rhs, idx, y)
        value === nothing || (reduced = AddLogLikelihood(site.name, value))
    end
    if reduced !== stmt && assigned !== nothing
        output[previous] = replacement
    end
    return reduced
end

# A fixed selector such as μ[group[i]] partitions the rows into independent
# likelihoods. Use one gather of the distinct labels on array backends.
function group_observations(scope, stmt, site, D, idx, rhs, y, assigned)
    length(rhs.args) >= 2 || return stmt
    parameter = assigned === nothing ? rhs.args[2] : assigned
    isexpr(parameter, :ref, 2) || return stmt
    source, key = parameter.args
    source isa Symbol && source !== idx || return stmt
    if assigned === nothing
        isexpr(key, :ref, 2) && last(key.args) === idx || return stmt
        key = first(key.args)
    end
    shared = rhs.args[3:end]
    any(arg -> WrenCore.occurs_in_expr(arg, idx), shared) && return stmt
    selector = fixed(scope, key)
    selector isa Array{<:Base.BitInteger} && length(selector) == length(y) || return stmt
    groups = group_statistics(D, y, selector)
    groups === nothing && return stmt
    expr = :($group_score($D, $source, $(QuoteNode(groups)), $(shared...)))
    return AddLogLikelihood(site.name, expr)
end

function partition_rows(selector)
    groups = Dict{eltype(selector),Vector{Int}}()
    for (i, label) in enumerate(selector)
        rows = get!(Vector{Int}, groups, label)
        push!(rows, i)
        2 * length(groups) > length(selector) && return nothing
    end
    isempty(groups) && return nothing
    return groups
end

function group_statistics(::Type{D}, y, selector) where {D}
    groups = partition_rows(selector)
    groups === nothing && return nothing
    # Store dense groups in parameter order. This removes a gather and its
    # reverse-mode scatter when every parameter has observations.
    dense = Base.OneTo(length(groups))
    labels =
        eltype(selector) <: Integer && all(i -> haskey(groups, i), dense) ? dense :
        collect(keys(groups))
    stats = map(label -> summarize(D, view(y, groups[label])), labels)
    all(s -> s isa NamedTuple, stats) || return nothing
    return (; labels, stats)
end

function group_score(::Type{D}, params, groups, shared...) where {D}
    labels, stats = groups.labels, groups.stats
    if WD.within_compile()
        names = keys(first(stats))
        columns = map(name -> getproperty.(stats, name), names)
        selected =
            labels isa Base.OneTo && axes(params) == (labels,) ? params : params[labels]
        cells = broadcast(selected, columns...) do x, fields...
            score(D(x, shared...), NamedTuple{names}(fields))
        end
        return sum(cells)
    end
    result = score(D(params[first(labels)], shared...), first(stats))
    for j in 2:length(labels)
        result += score(D(params[labels[j]], shared...), stats[j])
    end
    return result
end
