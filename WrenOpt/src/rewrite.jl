lazy_track(x) = TrackedQuantity(x.name, x.expr, false, x.tqs_triggering_evaluation)

function rewrite(scope, stmts; threaded=true)
    output = copy(stmts)
    definitions = prune!(scope, output)
    merge_trials!(scope, output)
    final = findlast(is_statement, output)
    prepared = if threaded && Threads.nthreads() > 1
        prepare_sites!(scope, output, definitions, final)
    end
    previous = nothing
    for (i, stmt) in pairs(output)
        stmt isa LineNumberNode && continue
        if prepared !== nothing && i in prepared
            previous = i
            continue
        elseif stmt isa Union{IID,Observe,Sample}
            prior = previous === nothing ? nothing : output[previous]
            reduced = rewrite_iid(scope, stmt, i == final, prior)
            if reduced === stmt && previous !== nothing && isexpr(output[previous], :(=), 2)
                reduced = gram_likelihood(scope, stmt, output, previous)
            end
            output[i] = reduced
        elseif independent_batch(stmt) || independent_loop(scope, stmt)
            output[i] = rewrite_sites(scope, stmt, output, definitions, i)
        elseif stmt isa Batch || isexpr(stmt, :for, 2)
            output[i] = rewrite_loop(scope, stmt, output, previous, definitions, i)
        elseif stmt isa AddLogLikelihood
            fuse_penalty!(scope, output, definitions, stmt, i, previous)
        elseif isexpr(stmt, :if)
            output[i] = rewrite_branch(scope, stmt, i == final)
        end
        previous = i
    end
    if scope.aggressive
        for (i, stmt) in pairs(output)
            f=stmt isa AddLogLikelihood && isexpr(stmt.expr, :call) ?
              first(stmt.expr.args) : nothing
            if f===logistic_score
                logit_coordinates!(scope, output, i, stmt.expr)
            elseif f===mixed_evidence
                marginal_coordinates!(scope, output, i, stmt.expr)
            elseif stmts[i] isa Batch || isexpr(stmts[i], :for, 2)
                count_coordinates!(scope, stmts, output, i)
            end
        end
    end
    inputs = nothing
    for i in eachindex(output)
        output[i] === stmts[i] || continue
        # The likelihood summaries now tell us which groups to keep centered.
        if output[i] isa Union{IID,Sample}
            output[i] = latent_coordinates(scope, stmts, i)
            output[i] === stmts[i] || continue
        elseif output[i] isa TrackedQuantity
            inputs === nothing && (inputs = effect_inputs(output))
            output[i] = lazy_effect(scope, output[i], inputs)
            output[i] === stmts[i] || continue
        end
        if isexpr(output[i], :(=), 2)
            name = first(output[i].args)
            name isa Symbol || continue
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

# A fixed switch can guard a whole likelihood, for example when drawing
# from a prior. Keep its lexical scope and only rewrite the selected body.
function fixed_switch(scope, condition)
    negated = calls(scope, condition, !, 1)
    flag = fixed(scope, negated ? last(condition.args) : condition)
    return flag isa Bool ? flag != negated : nothing
end
# If the only difference is one fixed parameter, select it before scoring.
# This shares a summary and lets an array backend trace the comparison.
function select_parameter(scope, stmt)
    condition, left, right = stmt.args
    x = observation(scope, only_statement(left))
    y = observation(scope, only_statement(right))
    (x === nothing || y === nothing) && return nothing
    x.D === y.D &&
    x.D <: WD.UnivariateDist &&
    parentmodule(x.D) === WD &&
    x.y === y.y &&
    x.y isa Vector{Float64} &&
    length(x.y)>1 &&
    length(x.args)==length(y.args) || return nothing
    args = copy(x.args)
    changed = false
    for i in eachindex(args)
        t, f = args[i], y.args[i]
        t !== x.idx && f !== y.idx || return nothing
        if t === f
            (t isa Symbol || t isa DataNumber) && parameter_shape(scope, t)==() ||
                return nothing
        else
            changed && return nothing
            l, r = fixed(scope, t), fixed(scope, f)
            l isa Float64 && r isa Float64 || return nothing
            args[i] = :($ifelse($(syntax(condition)), $t, $f))
            changed = true
        end
    end
    changed || return nothing
    stats = summarize(x.D, x.y)
    stats === nothing && return nothing
    (; value, guard)=summary_plan(scope, x.D, Expr(:call, x.D, args...), stats)
    guard===true || return nothing
    return AddLogLikelihood(x.site.name, value)
end

function rewrite_branch(scope, stmt, final)
    flag = fixed_switch(scope, first(stmt.args))
    if !final && flag === nothing && length(stmt.args)==3
        selected = select_parameter(scope, stmt)
        selected === nothing || return selected
    end
    args = Any[stmt.args...]
    changed = false
    for k in 2:length(args)
        flag isa Bool && k != (flag ? 2 : 3) && continue
        # The probability of taking a branch can depend on the proposal.
        # Even a data-only normalizer then changes the posterior. Isolate
        # read counts so a rewrite cannot prune work on another path.
        local_scope = Scope(
            scope.mod,
            scope.args,
            scope.conditioned,
            scope.writes,
            copy(scope.uses),
            scope.samples,
            scope.calls,
            scope.buffers,
            scope.observed,
            flag isa Bool && scope.aggressive,
            flag isa Bool && scope.drop_constants,
            flag isa Bool ? scope.groups : nothing,
        )
        body = args[k].args
        # A generated block can have a narrow element type, such as IID.
        output = rewrite(local_scope, Any[body...]; threaded=false)
        all(i -> output[i] === body[i], eachindex(body)) && continue
        args[k] = WrenExpr(:block, output)
        changed = true
    end
    return changed ? WrenExpr(:if, args) : stmt
end

# Independent reductions read fixed data and write one output slot each.
# Keep transformations that edit use counts or consume producers serial.
function prepare_sites!(scope, output, definitions, final)
    large(x) = x isa DataArray && length(x) >= 16_384
    any(large, values(scope.args)) || any(large, values(scope.conditioned)) || return
    sites = BitSet()
    for (i, stmt) in pairs(output)
        obs = observation(scope, stmt)
        obs === nothing && continue
        large(obs.y) && parentmodule(obs.D) === WD || continue
        name = obs.idx === nothing ? obs.site.lhs : first(obs.site.lhs.args)
        get(scope.observed, name, nothing) === nothing || continue
        if obs.idx !== nothing && WrenCore.occurs_in_expr(syntax(obs.site.rhs), obs.idx)
            continue
        end
        push!(sites, i)
    end
    length(sites) > 1 || return
    @sync for i in sites
        Threads.@spawn begin
            stmt = output[i]
            # The index check above restricts loops to the shared likelihood path.
            output[i] =
                stmt isa Union{IID,Observe,Sample} ? rewrite_iid(scope, stmt, i == final) :
                rewrite_loop(scope, stmt, output, nothing, definitions, i)
        end
    end
    return sites
end

# These reductions can dominate a grouped likelihood even after its rows are
# compressed. A precomputed dimension also stays static under Reactant tracing.
fold_data(scope, x) = x
function fold_data(scope, x::AddLogLikelihood)
    expr = fold_data(scope, simplify_penalty(scope, x.expr))
    if scope.drop_constants
        value = fixed(scope, expr)
        if value isa Union{Float32,Float64} && isfinite(value) && !iszero(value)
            return AddLogLikelihood(x.name, zero(value))
        end
    end
    return expr === x.expr ? x : AddLogLikelihood(x.name, expr)
end
function fold_data(scope, x::ReturnStatement)
    expr = fold_data(scope, x.expr)
    return expr === x.expr ? x : ReturnStatement(expr)
end
function fold_data(scope, x::TrackedQuantity)
    expr = fold_data(scope, x.expr)
    return expr === x.expr ? x :
           TrackedQuantity(x.name, expr, x.always_evaluated, x.tqs_triggering_evaluation)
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
function fold_data(scope, x::Union{Expr,WrenExpr}, nested=false)
    if unary_broadcast(x)
        reduced = hoist_broadcast(scope, x)
        return reduced === x ? repeated_map(scope, x; nested) : reduced
    elseif isexpr(x, :call)
        reduced = hoist_broadcast(scope, x)
        reduced === x || return reduced
        f = binding(scope, first(x.args))
        if (f === (*) || f === cumsum) && length(x.args) == 3
            product = fixed_selection(scope, x, f === cumsum)
            product === nothing || return product
        end
        if f === cumsum && length(x.args) == 2 && isexpr(x.args[2], :call, 3)
            op, a, b = x.args[2].args
            if op in (:.+, :.-, :.*, :./) &&
               a isa Union{Number,Symbol} &&
               b isa Union{Number,Symbol}
                g = binding(scope, Symbol(chop(String(op); head=1, tail=0)))
                if g === (+) || g === (-) || g === (*) || g === (/)
                    return :($prefix_broadcast($g, $a, $b))
                end
            end
        end
        if length(x.args) == 2 && f in (sum, mean, prod, minimum, maximum)
            input = last(x.args)
            data = if unary_broadcast(input)
                op = binding(scope, first(input.args))
                fixed_transform(op, fixed(scope, only(input.args[2].args)), true)
            else
                fixed(scope, input)
            end
            data isa DataArray && !isempty(data) && return QuoteNode(f(data))
        elseif f === sum && length(x.args) == 3 && binding(scope, x.args[2]) in (abs, abs2)
            data = fixed(scope, last(x.args))
            data isa DataArray &&
                !isempty(data) &&
                return QuoteNode(sum(binding(scope, x.args[2]), data))
        end
    end
    x.head in (:call, :(=), :tuple) || return x
    broadcast = x.head === :call && first(x.args) in (:.+, :.-, :.*, :./)
    args = map(x.args) do a
        broadcast && unary_broadcast(a) ? fold_data(scope, a, true) : fold_data(scope, a)
    end
    if x.head === :call && length(args) == 2 && f in ROW_MAPS
        value = fixed(scope, last(args))
        if value isa Union{Float32,Float64} && valid_input(f, value)
            # Keep source literals static. A fold over model inputs must
            # supply fresh data to the same evaluator on the next fit.
            return last(args) isa Number ? f(value) : QuoteNode(f(value))
        end
    end
    all(i -> args[i] === x.args[i], eachindex(args)) && return x
    return x isa Expr ? Expr(x.head, args...) : WrenExpr(x.head, args)
end

function distribution(scope, rhs, family=WD.UnivariateDist)
    isexpr(rhs, :call) || return nothing
    D = binding(scope, first(rhs.args))
    D isa Type || return nothing
    literal_distribution(scope, D, rhs) && return D
    return simple_argument(rhs) && (D <: family || has_summary(D)) ? D : nothing
end

# Read the constructor in `d = Normal(μ, σ)` immediately before a site.
# Use the existing d for scoring so the constructor still runs exactly once.
function constructor_call(scope, rhs, prior)
    rhs isa Symbol && isexpr(prior, :(=), 2) && first(prior.args) === rhs || return rhs
    candidate = last(prior.args)
    D = distribution(scope, candidate)
    return D !== nothing && parentmodule(D) === WD ? candidate : rhs
end

function fixed_parameter(scope, D, rhs)
    D = native_family(D)
    if D in (WD.Normal, WD.LogNormal)
        return length(rhs.args) <= 2 ? 1 : fixed(scope, rhs.args[3])
    elseif D === WD.TDist && length(rhs.args) >= 2
        return length(rhs.args) == 2 ? 0.0 : fixed(scope, rhs.args[3])
    elseif D in (WD.Cauchy, WD.Logistic, WD.Laplace) && length(rhs.args) == 1
        return 0.0
    end
    return length(rhs.args) == 1 ? 1 : fixed(scope, rhs.args[2])
end

# A copied model shares summaries but must bind and return its own observation.
struct BindObservation <: AbstractWrenExpr
    name::Symbol
end
function WrenCore.emit_model_expr(b::BindObservation, accs, conditioned, source, space, ctx)
    return :($(b.name) = $(getproperty)($conditioned, $(QuoteNode(b.name))))
end

observed_value(site::Sample) = BindObservation(site.lhs)
observed_value(site::Observe) = site.lhs

function rewrite_iid(scope, stmt, final, prior=nothing)
    site = stmt isa IID ? stmt.tilde : stmt
    name = site.lhs
    name isa Symbol || return stmt
    y = observations(scope, site, name)
    if stmt isa Sample && y === nothing && !haskey(scope.conditioned, name)
        ext = Base.get_extension(@__MODULE__, :WrenOptDistributionsExt)
        ext === nothing || return ext.convert_prior(scope, site)
    end
    y isa DataNumber || (y isa DataArray && length(y) > 1) || return stmt
    if stmt === site && y isa DataArray
        plan = independent_counts(scope, site, y)
        if plan !== nothing
            term = AddLogLikelihood(site.name, plan.value)
            block = WrenExpr(:block, Any[term, observed_value(site)])
            return Rewrite(stmt, block, scope, plan.guard)
        end
    end
    info = site_call(scope, stmt, prior)
    info === nothing && return stmt
    (; D, rhs, shape, dims) = info
    if y isa DataNumber
        # A single binomial site still has a fixed log binomial coefficient.
        isempty(shape) || return stmt
        if D in (WD.Binomial, WD.BinomialLogit)
            data = (y,)
        elseif native_family(D) !== D && y isa Float64 && isfinite(y)
            data = [y]
        else
            return stmt
        end
    elseif D <: WD.MultivariateDist
        y isa Array && ndims(y) >= 2 && size(y, 1) > 0 || return stmt
        shape == Base.tail(size(y)) || return stmt
        data = reshape(y, size(y, 1), :)
        size(data, 2) > 1 || return stmt
    else
        shape == size(y) || return stmt
        data = y
    end
    stats =
        summarize(D, data, fixed_parameter(scope, D, rhs); aggressive=scope.drop_constants)
    stats === nothing && return stmt
    (; value, guard) = summary_plan(scope, D, info.law, stats)
    term = AddLogLikelihood(site.name, value)
    # A final observation returns the array. Earlier observations only need
    # the summary, so the conversion can disappear if nothing else reads it.
    if guard === true &&
       !final &&
       D !== WD.Multinomial &&
       get(scope.observed, name, nothing) !== nothing
        drop_reads!(scope, name)
        drop_reads!(scope, dims)
        return term
    end
    block = WrenExpr(:block, Any[term, observed_value(site)])
    if D === WD.Multinomial && !scope.drop_constants
        # Rounding per-column factorials in Float32 can change the mass substantially.
        p = last(rhs.args)
        p isa Symbol || return stmt
        return Rewrite(stmt, block, scope, :($wide_slope($p)))
    end
    return guard === true ? block : Rewrite(stmt, block, scope, guard)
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
    site = only_statement(body)
    site isa Union{Observe,Sample} || return nothing
    name = indexed(site.lhs, idx)
    y = observations(scope, site, name)
    y isa DataArray && full_range(scope, iters, y) || return nothing
    return (; site, idx, iters, y)
end

# Wren evaluates a batch one site at a time. Observations bind no names,
# so each can use a different reduction. Keep samples and forced batches intact.
function independent_batch(stmt)
    return stmt isa Batch && !stmt.force && independent_sites(stmt.body, stmt.loop_idx)
end

function independent_sites(body, idx)
    n = 0
    for site in body.args
        site isa LineNumberNode && continue
        site isa Observe &&
        indexed(site.lhs, idx) isa Symbol &&
        simple_argument(site.rhs) || return false
        n += 1
    end
    return n > 1
end

# An ordinary loop interleaves its observations. Separate only native
# likelihoods on the same fixed range. Custom accumulators keep the loop.
function independent_loop(scope, stmt)
    isexpr(stmt, :for, 2) || return false
    header, body = stmt.args
    isexpr(header, :(=), 2) && isexpr(body, :block) || return false
    idx, iters = header.args
    independent_sites(body, idx) || return false
    for site in body.args
        site isa LineNumberNode && continue
        D = distribution(scope, site.rhs)
        D !== nothing && parentmodule(D) === WD || return false
        y = observations(scope, site, indexed(site.lhs, idx))
        y isa DataArray && full_range(scope, iters, y) || return false
    end
    return true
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

function batch_parts(stmt::WrenExpr)
    header, body = stmt.args
    return (
        WrenExpr(:for, Any[header, WrenExpr(:block, Any[site])]) for
        site in body.args if site isa Observe
    )
end

function rewrite_sites(scope, stmt, output, definitions, i)
    parts = Any[]
    changed = false
    for part in batch_parts(stmt)
        reduced = rewrite_loop(scope, part, output, nothing, definitions, i; split=true)
        changed |= reduced !== part
        push!(parts, reduced)
    end
    return changed ? WrenExpr(:block, parts) : stmt
end

function shared_loop(scope, stmt, loop, D, rhs, split)
    (; site, y) = loop
    # Wren's batched Normal subtracts before promotion by the scale.
    # An integer difference can change if the summary promotes it first.
    stmt isa Batch && D === WD.Normal && eltype(y) <: Integer && return stmt
    stats = summarize(D, y, fixed_parameter(scope, D, rhs); aggressive=scope.drop_constants)
    stats === nothing && return stmt
    law = site.rhs isa Symbol ? site.rhs : rhs
    (; value, guard) = summary_plan(scope, D, law, stats)
    term = AddLogLikelihood(site.name, value)
    guard === true || return Rewrite(stmt, term, scope, guard)
    if !split && get(scope.observed, first(site.lhs.args), nothing) !== nothing
        drop_reads!(scope, site.lhs)
        drop_reads!(scope, loop.iters)
    end
    return term
end

function rewrite_loop(scope, stmt, output, previous, definitions, i; split=false)
    loop = observation_loop(scope, stmt)
    if loop === nothing
        if isexpr(stmt, :for, 2)
            result = lagged_score(scope, stmt)
            result === nothing || return result
            result = lazy_categories(scope, stmt)
            result === nothing || return result
        end
        if !(stmt isa Batch) && !isempty(scope.buffers)
            plan = normal_loop(scope, stmt, output, previous)
            plan === nothing || return plan
        end
        return penalty_loop(scope, stmt)
    end
    (; site, idx, y) = loop
    length(y) > 1 || return stmt
    site.rhs === idx && return stmt
    prior = previous === nothing ? nothing : output[previous]
    call = constructor_call(scope, site.rhs, prior)
    D = distribution(scope, call)
    D === nothing && return stmt
    if !split && !isempty(scope.buffers) && previous !== nothing
        result = stream_observations(scope, stmt, loop, output, previous)
        result === nothing || return result
    end
    rhs = syntax(fold_data(scope, call))
    if !WrenCore.occurs_in_expr(rhs, idx)
        return shared_loop(scope, stmt, loop, D, rhs, split)
    end
    site.rhs isa Symbol && return stmt
    # A product of external distributions can use a separate vector density.
    stmt isa Batch && (stmt.force || native_family(D) !== D) && return stmt
    if D in LOG_SCALE_LAWS
        prior = previous === nothing ? nothing : output[previous]
        plan = log_scale_plan(scope, D, prior, rhs, idx, y, stmt isa Batch)
        if plan !== nothing
            if plan.consumes_scale
                output[previous] =
                    Rewrite(prior, OtherStatement(nothing), scope, plan.guard)
            end
            return Rewrite(stmt, AddLogLikelihood(site.name, plan.value), scope, plan.guard)
        end
    end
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
            replacement = lazy_track(prior)
        end
    elseif isexpr(prior, :(=), 2)
        name, expr = prior.args
        if name isa Symbol && scope.writes[name] == 1 && scope.uses[name] == 2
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
    term = if D === WD.Categorical && length(rhs.args) == 2 && assigned === nothing
        categorical_table(scope, parameter, idx, y)
    elseif D === WD.Normal && y isa Matrix{Float64} && assigned !== nothing
        factor_rows(scope, assigned, rhs, first(site.lhs.args), y)
    elseif D === WD.NegativeBinomial &&
           length(rhs.args) == 3 &&
           fixed(scope, rhs.args[2]) === nothing &&
           parameter_shape(scope, rhs.args[2]) == ()
        shared_shape(scope, rhs.args, idx, y, assigned)
    elseif y isa Vector
        fixed_rows(scope, D, rhs, idx, y, assigned)
    end
    if term === nothing && native_family(D) in (WD.Normal, WD.LogNormal)
        term = regression(scope, D, assigned, rhs, idx, y)
        if term === nothing && producer < i && assigned !== nothing
            used = Int[]
            expanded = expand_inputs(assigned, definitions, output, used, producer)
            if !isempty(used)
                plan = regression(scope, D, expanded, rhs, idx, y)
                plan !== nothing && plan.guard === true && (term = plan)
            end
            if term === nothing && D === WD.Normal && length(rhs.args) in (2, 3)
                σ = length(rhs.args) == 2 ? 1.0 : last(rhs.args)
                if σ !== idx && parameter_shape(scope, σ) == ()
                    first_use = minimum(used; init=producer)
                    term = block_regression(scope, expanded, y, σ, output, first_use)
                end
            end
            if term !== nothing
                for j in used
                    output[j] =
                        Rewrite(output[j], OtherStatement(nothing), scope, term.guard)
                end
            end
        end
    end
    predictor = assigned
    if term === nothing &&
       predictor === nothing &&
       isexpr(parameter, :call) &&
       D in PREDICTOR_LAWS
        predictor = row_predictor(scope, parameter, idx, length(y))
    end
    if term === nothing &&
       D === WD.PoissonLog &&
       length(rhs.args) == 2 &&
       predictor !== nothing
        term = crossed_poisson(scope, predictor, y)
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
    if predictor !== nothing &&
       (D !== WD.Normal || assigned !== nothing || unary_broadcast(predictor))
        indexed_batch = stmt isa Batch && assigned !== nothing
        value = predictor_score(scope, D, predictor, rhs, idx, y, indexed_batch)
        if value !== nothing
            assigned === nothing || (output[previous] = replacement)
            return AddLogLikelihood(site.name, value)
        end
    end
    if D === WD.BernoulliLogit && length(rhs.args) == 2 && y isa Union{Vector,BitVector}
        expr, row = assigned === nothing ? (parameter, idx) : (assigned, nothing)
        design = formula_design(scope, expr, row, length(y))
        if design !== nothing
            value = signed_logits(design..., y)
            if value !== nothing
                assigned === nothing || (output[previous] = replacement)
                return AddLogLikelihood(site.name, value)
            end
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
    # A non-linear predictor can still share logarithms across binary responses.
    if D===WD.BernoulliLogit &&
       length(rhs.args)==2 &&
       y isa Union{Vector{Int},Vector{Bool},Vector{Float64},BitVector} &&
       length(y)>=32
        x=indexed(parameter, idx)
        if x isa Symbol && x!==idx && all(v->iszero(v)||isone(v), y)
            term=AddLogLikelihood(site.name, :($bernoulli_rows($x, $(QuoteNode(copy(y))))))
            return Rewrite(stmt, term, scope, :($native_logits($x)))
        end
    end
    return batch_rows(scope, stmt, loop, D, rhs)
end

# Move scalar subtrees outside the broadcast. For example, exp(t) * log(x[i])
# needs one exp per proposal and one table of logs for the whole data set.
# A lazy broadcast lets the native loop read one entry without allocating
# a predictor vector or its tangent.
function row_argument(scope, expr, idx, n)
    if !WrenCore.occurs_in_expr(expr, idx)
        return scalar_input(scope, expr) ? expr : nothing
    elseif isexpr(expr, :ref, 2)
        x = indexed(expr, idx)
        return x isa Symbol && parameter_shape(scope, x) == (n,) ? x : nothing
    end
    isexpr(expr, :call) || return nothing
    f = binding(scope, first(expr.args))
    if length(expr.args) == 2 && f in ROW_MAPS
        arg = row_argument(scope, last(expr.args), idx, n)
        arg === nothing && return nothing
        values = fixed_transform(f, fixed(scope, arg), false)
        return values === nothing ? :($(Base.broadcasted)($f, $arg)) : QuoteNode(values)
    elseif length(expr.args) == 3 && f in (+, -, *, /) && first(expr.args) === nameof(f)
        a = row_argument(scope, expr.args[2], idx, n)
        b = row_argument(scope, expr.args[3], idx, n)
        (a === nothing || b === nothing) && return nothing
        return :($(Base.broadcasted)($f, $a, $b))
    end
    return nothing
end

# Replacing ordinary row arithmetic with a broadcast alone saves no work.
# Look for a shared calculation or a transform of a fixed column.
function hoistable(scope, expr, idx)
    isexpr(expr, :call) || return false
    WrenCore.occurs_in_expr(expr, idx) || return scalar_input(scope, expr)
    if length(expr.args) == 2 && fixed(scope, indexed(expr.args[2], idx)) isa DataArray
        return true
    end
    return any(x -> hoistable(scope, x, idx), Iterators.drop(expr.args, 1))
end

# Hoist shared arguments once per evaluation. Broadcast the scalar density
# on array backends so promotion and support still follow the original loop.
function batch_rows(scope, stmt, loop, D, rhs)
    (; site, idx, y) = loop
    parentmodule(D) === WD || return stmt
    site isa Observe && y isa AbstractVector || return stmt
    # Keep Wren's batched distribution when it can already vectorize every
    # argument. A nested use of i otherwise builds a distribution per row.
    direct(arg) = !WrenCore.occurs_in_expr(arg, idx) || indexed(arg, idx) isa Symbol
    inputs = Iterators.drop(rhs.args, 1)
    if all(direct, inputs)
        stmt isa Batch && return stmt
    elseif !any(arg -> hoistable(scope, arg, idx), inputs)
        return stmt
    end
    args = Any[]
    for arg in rhs.args[2:end]
        if WrenCore.occurs_in_expr(arg, idx)
            x = row_argument(scope, arg, idx, length(y))
            x === nothing && return stmt
            push!(args, x)
        else
            push!(args, :($(Ref)($arg)))
        end
    end
    data = first(site.lhs.args)
    return AddLogLikelihood(site.name, :($row_score($D, $data, $(args...))))
end

function penalty_loop(scope, stmt)
    isexpr(stmt, :for, 2) || return stmt
    header, body = stmt.args
    isexpr(header, :(=), 2) && isexpr(body, :block) || return stmt
    idx, iters = header.args
    calls(scope, iters, eachindex, 1) || return stmt
    name = last(iters.args)
    data = fixed(scope, name)
    # A preceding likelihood may already have promoted the accumulator.
    # Summing a Float32 block separately would then lose precision.
    data isa Vector{Float64} && length(data) > 1 || return stmt
    term = only_statement(body)
    term isa AddLogLikelihood || return stmt
    expr = syntax(fold_data(scope, term.expr))
    WrenCore.occurs_in_expr(expr, idx) && WrenCore.occurs_in_expr(expr, name) || return stmt
    rows = row_argument(scope, expr, idx, length(data))
    rows === nothing && return stmt
    return AddLogLikelihood(term.name, :($row_sum($rows, $(QuoteNode(length(data))))))
end

function row_sum(rows, n)
    WD.within_compile() && return sum(Base.materialize(rows))
    result = rows[1]
    for i in 2:n
        result += rows[i]
    end
    return result
end

@inline function row_density(::Type{D}, y, i, args) where {D}
    params = map(x -> x isa Ref ? x[] : x[i], args)
    return logdensityof(D(params...), y[i])
end

function row_score(::Type{D}, y, args::Vararg{Any,N}) where {D,N}
    if WD.within_compile()
        term(x, params...) = logdensityof(D(params...), x)
        arrays = map(Base.materialize, args)
        return sum(term.(y, arrays...))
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
    shared = rhs.args[3:end]
    if any(arg -> WrenCore.occurs_in_expr(arg, idx), shared)
        length(shared) == 1 || return nothing
        return varying_groups(scope, D, idx, rhs, y, assigned)
    end
    isexpr(parameter, :ref, 2) || return nothing
    source, key = parameter.args
    source isa Symbol && source !== idx || return nothing
    assigned !== nothing && parameter_shape(scope, source) == () && return nothing
    assigned === nothing && (key = indexed(key, idx))
    selector = fixed(scope, key)
    selector isa Array{<:Base.BitInteger} && length(selector) == length(y) || return nothing
    groups = group_statistics(scope, D, rhs, y, selector)
    groups === nothing && return nothing
    if scope.aggressive && D === WD.Normal && groups.labels isa Base.OneTo
        rows = groups.stats
        σ = fixed_parameter(scope, D, rhs)
        noise = if positive_scale(σ)
            abs2(float(σ))
        elseif hasproperty(first(rows), :residual) && length(y) > length(rows)
            sum(s -> abs2(s.residual), rows) / (length(y) - length(rows))
        end
        base = first(rows).origin
        plan_group!(
            scope,
            source,
            rows,
            isempty(shared) ? 1 : only(shared),
            noise,
            base,
            s -> (s.origin - base) + s.offset,
            s -> inv(s.n),
            means=true,
        )
    end
    if D === WD.Normal &&
       y isa Vector{Float64} &&
       length(shared) == 1 &&
       hasproperty(first(groups.stats), :residual)
        summary = pooled_means(groups, scope.aggressive)
        summary === nothing ||
            return :($group_normal_score($source, $(QuoteNode(summary)), $(only(shared))))
    end
    return :($group_score($D, $source, $(QuoteNode(groups)), $(shared...)))
end

# If the scale varies too, pooling residuals across scales would change
# the likelihood. Keep a summary for each occupied pair of labels.
function varying_groups(scope, D, idx, rhs, y, assigned)
    D in (
        WD.Normal,
        WD.LogNormal,
        WD.HalfNormal,
        WD.Gamma,
        WD.InverseGamma,
        WD.Beta,
        WD.Weibull,
        WD.Laplace,
        WD.Uniform,
        WD.TruncatedFlat,
    ) || return nothing
    y isa Vector{Float64} || return nothing
    _, a, b = rhs.args
    link, b=D in ERROR_LAWS ? error_link(scope, b; preserve_division=true) : (identity, b)
    second = grouped_parameter(scope, b, idx, length(y))
    second === nothing && return nothing
    b, h = second
    # A known location can vary by row. Group its residuals by scale alone,
    # retaining the Jacobian when taking logs of a positive response.
    jac=nothing
    if assigned===nothing && D in ERROR_LAWS
        μ=indexed_vector(scope, a, idx, length(y))
        if μ isa Vector{Float64}
            if D===WD.LogNormal
                all(>(0), y) || return nothing
                y=log.(y)
                jac=sum(y)
                D=WD.Normal
            end
            y=y .- μ
            a=0.0
        end
    end
    if assigned === nothing && !WrenCore.occurs_in_expr(a, idx) && scalar_input(scope, a)
        g = nothing
    else
        first_arg =
            assigned === nothing ? grouped_parameter(scope, a, idx, length(y)) :
            grouped_parameter(scope, assigned, nothing, length(y))
        first_arg === nothing && return nothing
        a, g = first_arg
    end
    parameter = D===WD.Laplace ? fixed(scope, a) : fixed_parameter(scope, D, rhs)
    D in (WD.Weibull, WD.Laplace) && !(parameter isa Real) && return nothing
    paired = g !== nothing && g !== h
    groups = group_statistics(paired ? zip(g, h) : h) do rows
        summarize(D, view(y, rows), parameter; aggressive=scope.drop_constants)
    end
    groups === nothing && return nothing
    j = paired ? last.(groups.labels) : groups.labels
    i = paired ? first.(groups.labels) : g === nothing ? nothing : j
    cells = (; i, j, groups.stats)
    value=:($cell_likelihood($D, $a, $b, $(QuoteNode(cells)), $link))
    return jac===nothing ? value : :($(-)($value, $(QuoteNode(jac))))
end

select_groups(x, labels) =
    labels === nothing || (labels isa Base.OneTo && axes(x) == (labels,)) ? x : x[labels]

function cell_likelihood(::Type{D}, a, b, s, link=identity) where {D}
    if WD.within_compile()
        cols = columns(s.stats)
        cells = broadcast(
            select_groups(a, s.i),
            select_groups(b, s.j),
            values(cols)...,
        ) do x, y, fields...
            score(D(x, link(y)), NamedTuple{keys(cols)}(fields))
        end
        return sum(cells)
    end
    return sum(eachindex(s.stats)) do k
        x = s.i === nothing ? a : a[s.i[k]]
        score(D(x, link(b[s.j[k]])), s.stats[k])
    end
end

function partition_rows(selector, limit=length(selector)÷2)
    groups = Dict{eltype(selector),Vector{Int}}()
    for (i, label) in enumerate(selector)
        rows = get!(Vector{Int}, groups, label)
        push!(rows, i)
        length(groups)>limit && return nothing
    end
    isempty(groups) && return nothing
    return groups
end

function group_statistics(
    scope,
    ::Type{D},
    rhs,
    y,
    selector,
    trials=nothing,
    reversed=nothing,
) where {D}
    # Continuous predictors rarely repeat. Avoid building a table of
    # singleton groups when the first rows already look distinct.
    if !(selector isa Array) &&
       D in PREDICTOR_LAWS &&
       D !== WD.Normal &&
       length(y) > 128 &&
       allunique(Iterators.take(selector, 128))
        return nothing
    end
    parameter = D in (WD.Normal, WD.LogNormal) ? fixed_parameter(scope, D, rhs) : trials
    return group_statistics(selector) do indices
        data = view(y, indices)
        if trials isa Vector || reversed !== nothing
            counts = trials isa Vector ? view(trials, indices) : trials
            flip = reversed === nothing ? nothing : view(reversed, indices)
            return varying_trials(data, counts, flip; aggressive=scope.drop_constants)
        end
        return summarize(D, data, parameter; aggressive=scope.drop_constants)
    end
end

# Counting first avoids hashing each row and growing each list. Bound
# the table by the row count before allocating anything by label.
function indexed_rows(selector; dense=true)
    isempty(selector) && return nothing
    lo, hi = extrema(selector)
    lo >= 1 && hi <= length(selector) ÷ 2 || return nothing
    counts = zeros(Int, Int(hi))
    for label in selector
        counts[label] += 1
    end
    dense && any(iszero, counts) && return nothing
    # Missing labels can share one empty list. No row ever writes to it.
    unused = Int[]
    groups = [iszero(n) ? unused : sizehint!(Int[], n) for n in counts]
    for (i, label) in enumerate(selector)
        push!(groups[label], i)
    end
    return groups
end

function group_statistics(summary, selector)
    rows =
        selector isa Array{<:Base.BitInteger} ? indexed_rows(selector; dense=false) :
        nothing
    groups = rows === nothing ? partition_rows(selector) : rows
    groups === nothing && return nothing
    labels = if groups isa Vector
        any(isempty, groups) ? findall(!isempty, groups) : eachindex(groups)
    else
        collect(keys(groups))
    end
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
    hasproperty(groups, :blocks) &&
        native_logits(params) &&
        return shared_trials(params, groups)
    if WD.within_compile()
        cols = columns(stats)
        selected = select_groups(params, labels)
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
