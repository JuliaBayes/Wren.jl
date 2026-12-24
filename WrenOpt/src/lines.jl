# Orthogonal projection leaves two scalar observations in each group.
# The centered covariate measures the slope. The group mean measures a
# combination of the slope and intercept. Everything else is pure noise.
function line_logdensity(s, σ, a, b, am, ac, bm, bc)
    μa, τa =
        a isa Number ? (am * float(a) + ac, 0.0) : (am * float(a.μ) + ac, am * float(a.σ))
    μb, τb =
        b isa Number ? (bm * float(b) + bc, 0.0) : (bm * float(b.μ) + bc, bm * float(b.σ))
    x = s.x0 + s.mx
    # Condition the mean on the projection in units of observation noise.
    # A constant column has q=0 and needs no special derivative branch.
    q, t = τb * s.scale / σ, τb * x / σ
    v = 1 + abs2(q)
    w = s.n * (abs2(τa / σ) + abs2(t) / v)
    delta = s.projection - μb * s.scale
    divisor = ifelse(iszero(s.scale), one(s.scale), s.scale)
    slope = ifelse(
        abs(q) <= 1,
        μb + τb * (q / v) * (delta / σ),
        (s.projection - delta / v) / divisor,
    )
    z = ((s.y0 - μa) - slope * s.x0) + (s.my - slope * s.mx)
    ss = abs2(delta / σ) / v + s.n * abs2(z / σ) / (1 + w)
    norm = s.n * (log(σ) + WD.log2π / 2) + (log(v) + log1p(w)) / 2
    if hasproperty(s, :count)
        between =
            abs2(s.spread / σ) / v +
            s.n * (abs2((s.along - (q / v) * t * s.spread) / σ) + abs2(s.across / σ)) /
            (1+w)
        return -s.count * (norm + ss / 2) - (between + abs2(s.residual / σ)) / 2
    end
    return -norm - (ss + abs2(s.residual / σ)) / 2
end

# Equal designs have equal marginal covariance. Summarize the pairs of
# projections and means once, keeping the original rows for reconstruction.
function repeated_lines(rows)
    length(rows) > 1 || return rows
    keys = map(s -> (s.n, s.x0, s.mx, s.scale), rows)
    groups = partition_rows(keys)
    groups === nothing && return rows
    result = map(collect(values(groups))) do indices
        s = rows[first(indices)]
        p = [rows[i].projection for i in indices]
        y = [(rows[i].y0 - s.y0) + rows[i].my for i in indices]
        fit = centered_line(p, y)
        fit === nothing && return nothing
        residual = sqrt(sum(i -> abs2(rows[i].residual), indices))
        return (;
            s.n,
            s.x0,
            s.mx,
            s.scale,
            s.y0,
            my=fit.y0+fit.my,
            projection=fit.x0+fit.mx,
            count=fit.n,
            spread=fit.scale,
            along=fit.projection,
            across=fit.residual,
            residual,
        )
    end
    return any(isnothing, result) ? rows : result
end

function line_evidence(rows, σ, a, b, transforms...)
    if WD.within_compile()
        cols = columns(rows)
        left = a isa WD.Normal ? Ref(a) : a
        right = b isa WD.Normal ? Ref(b) : b
        return sum(
            broadcast(left, right, values(cols)...) do ai, bi, fields...
                line_logdensity(NamedTuple{keys(cols)}(fields), σ, ai, bi, transforms...)
            end,
        )
    end
    return sum(eachindex(rows)) do i
        line_logdensity(rows[i], σ, group_value(a, i), group_value(b, i), transforms...)
    end
end

group_value(d::WD.Normal, i) = d

function line_conditional(rows, σ, a, b, am, ac, bm, bc, draw_slope, scalar)
    laws = map(eachindex(rows)) do i
        s, ai, bi = rows[i], group_value(a, i), group_value(b, i)
        if draw_slope
            ai = ai isa Number ? WD.Normal(ai, 0.0) : ai
            x = s.x0 + s.mx
            d = normal_step(bi, s.projection, σ, bm * s.scale, bc * s.scale)
            width = hypot(σ / sqrt(s.n), am * float(ai.σ))
            center = am * float(ai.μ) + ac
            y = ((s.y0 - center) - bc * s.x0) + (s.my - bc * s.mx)
            normal_step(d, y, width, bm * x, 0.0)
        else
            slope = bm * float(bi) + bc
            y = (s.y0 - slope * s.x0) + (s.my - slope * s.mx)
            normal_step(ai, y, σ / sqrt(s.n), am, ac)
        end
    end
    return scalar ? only(laws) : WrenCore.independent(laws)
end

function line_effect(graph, name, predictor, groups, names)
    (; scope, priors, stmts) = graph
    name isa Symbol || return nothing
    index = predictor
    mult, shift = 1.0, 0.0
    if !haskey(priors, name)
        # Standardized effects may be exposed as a tracked affine transform.
        index = findfirst(s -> s isa TrackedQuantity && s.name === name, stmts)
        index !== nothing && index < predictor && !haskey(scope.args, name) ||
            return nothing
        scope.writes[name] == 1 && uses_of(graph, name, index) == [predictor] ||
            return nothing
        parts = affine_effect(scope, syntax(stmts[index].expr))
        parts === nothing && return nothing
        (; name, mult, shift) = parts
    end
    prior = get(priors, name, nothing)
    prior !== nothing &&
    prior.i < index &&
    prior.D === WD.Normal &&
    prior.shape == groups || return nothing
    uses_of(graph, name, prior.i) == [index] || return nothing
    d = prior_law(scope, prior)
    d === nothing && return nothing
    take = isempty(names) || name in names
    return (; name, prior, index, mult, shift, law=take ? prior.rhs : name, take)
end

function intercept_conditional(s, β, d, σ, mult, shift)
    δ = mean_errors(s, β, mult * d.μ + shift)
    centered = WD.Normal(0.0, d.σ)
    laws = map(δ, s.counts) do error, n
        step = normal_step(centered, -error, σ / sqrt(n), mult, 0.0)
        WD.Normal(d.μ + step.μ, step.σ)
    end
    return WrenCore.independent(laws)
end

# For balanced groups an orthogonal column gives one estimate per group.
# The shared population mean only changes the variance along their average.
function population_term(s, σ, prior, τ)
    q, n = s.q, s.count
    μ, width = prior isa WD.Normal ? (prior.μ, prior.σ) : (prior, 0.0)
    local_sd = hypot(σ, q * τ)
    mean_sd = hypot(local_sd, sqrt(n) * q * width)
    δ = s.offset + (s.origin - μ) * q
    return (n-1)*log(local_sd) +
           log(mean_sd) +
           (abs2(s.spread/local_sd) + n*abs2(δ/mean_sd))/2
end

function population_conditional(s, σ, prior, τ)
    error = hypot(σ, s.q * τ) / sqrt(s.count)
    δ = s.offset + (s.origin - prior.μ) * s.q
    step = normal_step(WD.Normal(0.0, prior.σ), δ, error, s.q, 0.0)
    return WD.Normal(prior.μ + step.μ, step.σ)
end

function population_score(s, σ, a, τa, b, τb)
    total = s.n * (WD.log2π/2) + s.df * log(σ) + abs2(s.residual/σ)/2
    total += population_term(s.a, σ, a, τa)
    s.b === nothing || (total += population_term(s.b, σ, b, τb))
    return -total
end

function population_prior(graph, effect, names)
    effect !== nothing && effect.take && effect.mult === 1.0 && effect.shift === 0.0 ||
        return nothing
    args = effect.prior.rhs.args
    1 <= length(args) <= 3 || return nothing
    μ, τ = get(args, 2, 0.0), get(args, 3, 1.0)
    parent = get(graph.priors, μ, nothing)
    if μ !== τ &&
       (isempty(names) || μ in names) &&
       parent !== nothing &&
       parent.D === WD.Normal &&
       parent.shape == () &&
       parent.i < effect.prior.i &&
       uses_of(graph, μ, parent.i) == [effect.prior.i]
        d = prior_law(graph.scope, parent)
        d isa WD.Normal && return (; law=QuoteNode(d), τ, parent)
    end
    return (; law=μ, τ, parent=nothing)
end

function population_block!(graph, names, s, α, β, σ, retained, draws, eliminated)
    iszero(s.x0 + s.mx) || return nothing
    a = population_prior(graph, α, names)
    a === nothing && return nothing
    b = population_prior(graph, β, names)
    β === nothing || (b !== nothing && s.scale > 0) || return nothing
    a.parent === nothing && (b === nothing || b.parent === nothing) && return nothing
    q = sqrt(s.n)
    intercept =
        (; s.count, q, origin=s.y0, offset=q*s.my, spread=q*hypot(s.along, s.across))
    slope =
        b === nothing ? nothing :
        (; s.count, q=s.scale, origin=0.0, offset=s.projection, spread=s.spread)
    n = s.n * s.count
    df = n - (b === nothing ? 1 : 2)*s.count
    summary = (; n, df, a=intercept, b=slope, s.residual)
    for (p, stats) in ((a, intercept), (b, slope))
        (p === nothing || p.parent === nothing) && continue
        parent = p.parent
        retained[parent.i] = OtherStatement(nothing)
        push!(eliminated, parent.site.lhs)
        law = :($population_conditional($(QuoteNode(stats)), $σ, $(p.law), $(p.τ)))
        push!(draws, WrenCore._with_rhs(parent.site, law))
    end
    db, τb = b === nothing ? (nothing, nothing) : (b.law, b.τ)
    return :($population_score($(QuoteNode(summary)), $σ, $(a.law), $(a.τ), $db, $τb))
end

function line_block!(graph, i, obs, names, retained, draws, eliminated)
    (; scope, stmts) = graph
    (; D, args, idx, y) = obs
    D === WD.Normal && idx !== nothing && length(args) == 2 || return false
    rhs, σ = args[1], args[2]
    σ !== idx && parameter_shape(scope, σ) == () || return false
    alias = indexed(rhs, idx)
    if alias isa Symbol
        get(scope.writes, alias, 0) == 1 && !haskey(scope.args, alias) || return false
        j = previous_statement(stmts, i)
        j === nothing && return false
        pred = stmts[j]
        isexpr(pred, :(=), 2) &&
        first(pred.args) === alias &&
        uses_of(graph, alias, j) == [i] || return false
        expr = syntax(last(pred.args))
    else
        # Inline and explicitly materialized predictors have the same design.
        j = i
        expr = row_predictor(scope, rhs, idx, length(y))
    end
    if isexpr(expr, :ref, 2)
        left = coefficient(scope, expr)
        left === nothing && return false
        a, ga = left
        b, gb, x = nothing, nothing, zeros(length(y))
    else
        design = line_design(scope, expr, length(y))
        if design === nothing
            plan = intercept_design(scope, expr, y)
            plan === nothing && return false
            # The joint score can guard the slope at runtime. Before removing
            # a site, check the precision of integer products from the model.
            if plan.integer_columns
                slopes = fixed(scope, plan.β)
                if slopes === nothing
                    prior = get(graph.priors, plan.β, nothing)
                    prior === nothing && return false
                    d = prior_law(scope, prior)
                    d isa WD.Normal && WD.masstype(d, 0) === Float64 || return false
                else
                    wide_slope(slopes) || return false
                end
            end
            α = line_effect(graph, plan.a, j, size(plan.stats.y), names)
            α !== nothing && α.take || return false
            terms = (plan.β, α.law, σ, α.mult, α.shift)
            summary = QuoteNode(marginal_means(plan.stats))
            retained[i] =
                AddLogLikelihood(obs.site.name, :($intercept_score($summary, $(terms...))))
            retained[α.prior.i] = OtherStatement(nothing)
            j == i || (retained[j] = OtherStatement(nothing))
            α.index == i || (retained[α.index] = OtherStatement(nothing))
            push!(eliminated, α.name)
            law = :($intercept_conditional($(QuoteNode(plan.stats)), $(terms...)))
            push!(draws, WrenCore._with_rhs(α.prior.site, law))
            return true
        end
        (; a, b, x, ga, gb) = design
    end
    # An inline predictor and its scale appear as one use in the graph.
    (a === b || a === σ || b === σ) && return false
    selector = ga === nothing ? gb : ga
    selector === nothing || length(selector) == length(y) || return false
    # A shared coefficient couples groups, so keep it in the outer model.
    groups = selector === nothing ? () : (maximum(selector),)
    α = ga === selector ? line_effect(graph, a, j, groups, names) : nothing
    β = b !== nothing && gb === selector ? line_effect(graph, b, j, groups, names) : nothing
    (α === nothing && ga === selector) && return false
    (β === nothing && b !== nothing && gb === selector) && return false
    any(e -> e !== nothing && e.take, (α, β)) || return false
    rows = centered_lines(x, y, selector)
    (rows === nothing || any(isnothing, rows)) && return false
    am, ac, da = α === nothing ? (1.0, 0.0, a) : (α.mult, α.shift, α.law)
    bm, bc, db = β === nothing ? (1.0, 0.0, something(b, 0.0)) : (β.mult, β.shift, β.law)
    stats = QuoteNode(rows)
    shared = all(e -> e === nothing || e.take, (α, β))
    data = shared ? QuoteNode(repeated_lines(rows)) : stats
    score =
        if shared &&
           length(data.value) == 1 &&
           hasproperty(only(data.value), :count) &&
           (b === nothing || β !== nothing)
            population_block!(
                graph,
                names,
                only(data.value),
                α,
                β,
                σ,
                retained,
                draws,
                eliminated,
            )
        end
    if score === nothing
        score = :($line_evidence($data, $σ, $da, $db, $am, $ac, $bm, $bc))
    end
    retained[i] = AddLogLikelihood(obs.site.name, score)
    j == i || (retained[j] = OtherStatement(nothing))
    for effect in (β, α)
        (effect === nothing || !effect.take) && continue
        push!(eliminated, effect.name)
        retained[effect.prior.i] = OtherStatement(nothing)
        effect.index == i || (retained[effect.index] = OtherStatement(nothing))
        law = :($line_conditional(
            $stats,
            $σ,
            $da,
            $db,
            $am,
            $ac,
            $bm,
            $bc,
            $(effect === β),
            $(isempty(groups)),
        ))
        push!(draws, WrenCore._with_rhs(effect.prior.site, law))
        db = effect.name
    end
    return true
end
