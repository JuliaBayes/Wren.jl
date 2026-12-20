function rewrite(scope, stmts)
    output = copy(stmts)
    definitions = prune!(scope, output)
    merge_trials!(scope, output)
    final = findlast(s -> !(s isa LineNumberNode), output)
    previous = nothing
    for (i, stmt) in pairs(output)
        stmt isa LineNumberNode && continue
        if stmt isa Union{IID,Observe,Sample}
            output[i] = rewrite_iid(scope, stmt, i == final)
        elseif independent_batch(stmt)
            output[i] = rewrite_batch(scope, stmt, output, definitions, i)
        elseif stmt isa Batch || isexpr(stmt, :for, 2)
            output[i] = rewrite_loop(scope, stmt, output, previous, definitions, i)
        elseif stmt isa AddLogLikelihood
            fuse_penalty!(scope, output, definitions, stmt, i)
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
    D isa Type || return nothing
    return D <: family || exponential_family(D) !== nothing ? D : nothing
end

function fixed_parameter(scope, D, rhs)
    if D === WD.TDist && length(rhs.args) >= 2
        return length(rhs.args) == 2 ? 0.0 : fixed(scope, rhs.args[3])
    elseif D in (WD.Cauchy, WD.Logistic, WD.Laplace) && length(rhs.args) == 1
        return 0.0
    end
    return length(rhs.args) == 1 ? 1 : fixed(scope, rhs.args[2])
end

function rewrite_iid(scope, stmt, final)
    site = stmt isa IID ? stmt.tilde : stmt
    name = site.lhs
    name isa Symbol || return stmt
    y = observations(scope, site, name)
    y isa DataNumber || (y isa DataArray && length(y) > 1) || return stmt
    info = site_call(scope, stmt)
    info === nothing && return stmt
    (; D, rhs, shape, dims) = info
    if y isa DataNumber
        # A single binomial site still has a fixed log binomial coefficient.
        isempty(shape) && D in (WD.Binomial, WD.BinomialLogit) || return stmt
        data = (y,)
    elseif D <: WD.MultivariateDist
        y isa Array && ndims(y) >= 2 && size(y, 1) > 0 || return stmt
        shape == Base.tail(size(y)) || return stmt
        data = reshape(y, size(y, 1), :)
        size(data, 2) > 1 || return stmt
    else
        shape == size(y) || return stmt
        data = y
    end
    stats = summarize(D, data, fixed_parameter(scope, D, rhs))
    stats === nothing && return stmt
    value = summary_expr(rhs, stats)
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
        return Rewrite(stmt, block, scope, :($wide_slope($p)))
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
    name = indexed(site.lhs, idx)
    y = observations(scope, site, name)
    y isa DataArray && full_range(scope, iters, y) || return nothing
    return (; site, idx, iters, y)
end

# Wren evaluates a batch one site at a time. Observations bind no names,
# so each can use a different reduction. Keep samples and forced batches intact.
function independent_batch(stmt)
    stmt isa Batch && !stmt.force || return false
    n = 0
    for site in stmt.body.args
        site isa LineNumberNode && continue
        site isa Observe &&
        indexed(site.lhs, stmt.loop_idx) isa Symbol &&
        simple_argument(site.rhs) || return false
        n += 1
    end
    return n > 1
end

function batch_parts(stmt)
    return (
        Batch(
            stmt.name,
            stmt.loop_idx,
            stmt.loop_iters,
            stmt.size,
            WrenExpr(:block, Any[site]),
            false,
            stmt.has_explicit_name,
        ) for site in stmt.body.args if site isa Observe
    )
end

function rewrite_batch(scope, stmt, output, definitions, i)
    parts = Any[]
    changed = false
    for part in batch_parts(stmt)
        reduced = rewrite_loop(scope, part, output, nothing, definitions, i; split=true)
        changed |= reduced !== part
        push!(parts, reduced)
    end
    return changed ? WrenExpr(:block, parts) : stmt
end

function rewrite_loop(scope, stmt, output, previous, definitions, i; split=false)
    loop = observation_loop(scope, stmt)
    loop === nothing && return stmt
    (; site, idx, y) = loop
    length(y) > 1 || return stmt
    D = distribution(scope, site.rhs)
    D === nothing && return stmt
    rhs = syntax(fold_data(scope, site.rhs))
    if !WrenCore.occurs_in_expr(rhs, idx)
        # Wren's batched Normal subtracts before promotion by the scale.
        # An integer difference can change if the summary promotes it first.
        stmt isa Batch && D === WD.Normal && eltype(y) <: Integer && return stmt
        stats = summarize(D, y, fixed_parameter(scope, D, rhs))
        stats === nothing && return stmt
        if !split && get(scope.observed, first(site.lhs.args), nothing) !== nothing
            drop_reads!(scope, site.lhs)
            drop_reads!(scope, loop.iters)
        end
        return AddLogLikelihood(site.name, summary_expr(rhs, stats))
    end
    stmt isa Batch && stmt.force && return stmt
    parameter =
        D in (WD.Binomial, WD.BinomialLogit, WD.NegativeBinomial) ? last(rhs.args) :
        rhs.args[2]
    # Look past intervening statements only for a proven safe, single-use
    # expression. Gathers can throw and must stay next to their consumer.
    producer = get(definitions, indexed(parameter, idx), i)
    producer < i && (previous = producer)
    # Inline a predictor only when this observation is its sole consumer.
    # Keep a tracked predictor available on request.
    assigned = nothing
    prior = previous === nothing ? nothing : output[previous]
    replacement = OtherStatement(nothing)
    if prior isa TrackedQuantity
        name = prior.name
        if scope.writes[name] == 1 &&
           get(scope.uses, name, 0) == 1 &&
           indexed(parameter, idx) === name &&
           known_gathers(scope, prior.expr)
            assigned = prior.expr
            replacement =
                TrackedQuantity(name, assigned, false, prior.tqs_triggering_evaluation)
        end
    elseif isexpr(prior, :(=), 2)
        name, expr = prior.args
        if scope.writes[name] == 1 && scope.uses[name] == 2
            if indexed(parameter, idx) === name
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
    term = y isa Vector ? fixed_rows(scope, D, rhs, idx, y, assigned) : nothing
    if term === nothing && D in (WD.Normal, WD.LogNormal)
        term = regression(scope, D, assigned, rhs, idx, y)
        if term === nothing && producer < i && assigned !== nothing
            used = Int[]
            expanded = expand_inputs(assigned, definitions, output, used, producer)
            if !isempty(used)
                plan = regression(scope, D, expanded, rhs, idx, y)
                if plan !== nothing && plan.guard === true
                    term = plan
                    for j in used
                        output[j] = OtherStatement(nothing)
                    end
                end
            end
        end
    end
    predictor = assigned
    if term === nothing &&
       predictor === nothing &&
       isexpr(parameter, :call, 3) &&
       D in (WD.Normal, WD.BernoulliLogit, WD.BinomialLogit, WD.PoissonLog)
        predictor = row_predictor(scope, parameter, idx, length(y))
    end
    if term === nothing && predictor !== nothing
        term = paired_rows(scope, D, predictor, rhs, idx, y)
    end
    if term !== nothing
        # The assignment and its only consumer must take the same path.
        if assigned !== nothing
            output[previous] = Rewrite(prior, replacement, scope, term.guard)
        end
        return Rewrite(stmt, AddLogLikelihood(site.name, term.value), scope, term.guard)
    end
    if predictor !== nothing && (D !== WD.Normal || assigned !== nothing)
        value = predictor_score(scope, D, predictor, rhs, idx, y)
        if value !== nothing
            assigned === nothing || (output[previous] = replacement)
            return AddLogLikelihood(site.name, value)
        end
    end
    # Cache individual row terms only if the predictor could not be reduced.
    if stmt isa Batch
        value = indexed_score(scope, D, rhs, idx, y)
        value === nothing || return AddLogLikelihood(site.name, value)
    end
    value = group_observations(scope, D, idx, rhs, y, assigned)
    if value !== nothing
        assigned === nothing || (output[previous] = replacement)
        return AddLogLikelihood(site.name, value)
    end
    return batch_rows(scope, stmt, loop, D, rhs)
end

# Hoist shared arguments once per evaluation. Broadcast the scalar density
# on array backends so promotion and support still follow the original loop.
function batch_rows(scope, stmt, loop, D, rhs)
    (; site, idx, y) = loop
    stmt isa Batch && return stmt
    parentmodule(D) === WD || return stmt
    site isa Observe && y isa AbstractVector || return stmt
    args = Any[]
    for arg in rhs.args[2:end]
        if WrenCore.occurs_in_expr(arg, idx)
            x = indexed(arg, idx)
            x isa Symbol && parameter_shape(scope, x) == size(y) || return stmt
            push!(args, x)
        else
            push!(args, :($(Ref)($arg)))
        end
    end
    data = first(site.lhs.args)
    return AddLogLikelihood(site.name, :($row_score($D, $data, $(args...))))
end

@inline function row_density(::Type{D}, y, i, args) where {D}
    params = map(x -> x isa Ref ? x[] : x[i], args)
    return logdensityof(D(params...), y[i])
end

function row_score(::Type{D}, y, args::Vararg{Any,N}) where {D,N}
    if WD.within_compile()
        term(x, params...) = logdensityof(D(params...), x)
        return sum(term.(y, args...))
    end
    total = row_density(D, y, 1, args)
    for i in 2:length(y)
        total += row_density(D, y, i, args)
    end
    return total
end

# A fixed selector such as μ[group[i]] partitions the rows into independent
# likelihoods. Use one gather of the distinct labels on array backends.
function group_observations(scope, D, idx, rhs, y, assigned)
    D in (WD.Binomial, WD.BinomialLogit) && return nothing
    D === WD.NegativeBinomial && assigned !== nothing && return nothing
    parameter = assigned === nothing ? rhs.args[2] : assigned
    isexpr(parameter, :ref, 2) || return nothing
    source, key = parameter.args
    source isa Symbol && source !== idx || return nothing
    assigned !== nothing && parameter_shape(scope, source) == () && return nothing
    assigned === nothing && (key = indexed(key, idx))
    shared = rhs.args[3:end]
    any(arg -> WrenCore.occurs_in_expr(arg, idx), shared) && return nothing
    selector = fixed(scope, key)
    selector isa Array{<:Base.BitInteger} && length(selector) == length(y) || return nothing
    groups = group_statistics(D, y, selector)
    groups === nothing && return nothing
    return :($group_score($D, $source, $(QuoteNode(groups)), $(shared...)))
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

function group_statistics(
    ::Type{D},
    y,
    selector,
    trials=nothing,
    reversed=nothing,
) where {D}
    # Continuous predictors rarely repeat. Avoid building a table of
    # singleton groups when the first rows already look distinct.
    if !(selector isa Array) &&
       D in (WD.BernoulliLogit, WD.PoissonLog, WD.BinomialLogit) &&
       length(y) > 128 &&
       allunique(Iterators.take(selector, 128))
        return nothing
    end
    return group_statistics(selector) do indices
        data = view(y, indices)
        if trials isa Vector || reversed !== nothing
            counts = trials isa Vector ? view(trials, indices) : trials
            flip = reversed === nothing ? nothing : view(reversed, indices)
            return varying_trials(data, counts, flip)
        end
        return summarize(D, data, trials)
    end
end

function group_statistics(summary, selector)
    groups = partition_rows(selector)
    groups === nothing && return nothing
    # Store dense groups in parameter order. This removes a gather and its
    # reverse-mode scatter when every parameter has observations.
    dense = Base.OneTo(length(groups))
    labels =
        eltype(selector) <: Integer && all(i -> haskey(groups, i), dense) ? dense :
        collect(keys(groups))
    stats = map(label -> summary(groups[label]), labels)
    all(s -> s isa NamedTuple, stats) || return nothing
    return (; labels, stats)
end

# Keep small group summaries together for native gradients. Store full-length
# row terms as numeric columns so Wren can serialize them in bulk.
stat_row(rows, i) = rows[i]
stat_row(cols::NamedTuple, i) = map(col -> group_value(col, i), cols)
columns(cols::NamedTuple) = cols
function columns(rows)
    names = keys(first(rows))
    return NamedTuple{names}(map(name -> getproperty.(rows, name), names))
end

function group_score(::Type{D}, params, groups, shared...) where {D}
    labels, stats = groups.labels, groups.stats
    if WD.within_compile()
        cols = columns(stats)
        selected =
            labels isa Base.OneTo && axes(params) == (labels,) ? params : params[labels]
        cells = broadcast(selected, values(cols)...) do x, fields...
            score(D(x, shared...), NamedTuple{keys(cols)}(fields))
        end
        return sum(cells)
    end
    result = score(D(params[first(labels)], shared...), stat_row(stats, 1))
    for j in 2:length(labels)
        result += score(D(params[labels[j]], shared...), stat_row(stats, j))
    end
    return result
end
