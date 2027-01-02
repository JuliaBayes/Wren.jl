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
    laws=map(eachindex(s.counts)) do i
        intercept_law(s, i, β, d, σ, mult, shift)
    end
    return WrenCore.independent(laws)
end

function intercept_prediction(s, i, β)
    a=b=0.0
    for j in eachindex(β)
        a+=s.X[i, j]*β[j]
        b+=s.dx[i, j]*β[j]
    end
    return a, b
end

function intercept_law(s, i, β, d, σ, mult, shift)
    n=s.counts[i]
    iszero(n) && return d
    a, b=intercept_prediction(s, i, β)
    # A correction to a distant prior mean can erase a precise reading.
    y=(s.y[i]-shift-a)+(s.dy[i]-b)
    return normal_step(d, y, σ/sqrt(n), mult, 0.0)
end

# In prior units the conditional precision is 1+n*(τ/σ)^2.
# Draw a vector of innovations and reuse it for the group effects.
# Near the limits of the scale ratio use the scalar update with hypot.
function draw_intercepts(rng, s, β, μ, σ, τ, raw)
    x=randn(rng, length(s.counts))
    t=τ/σ
    for i in eachindex(x)
        n=s.counts[i]
        p=n*t^2
        if !positive_scale(p)
            d, m, c=raw ? (WD.Normal(), τ, μ) : (WD.Normal(μ, τ), 1.0, 0.0)
            law=intercept_law(s, i, β, d, σ, m, c)
            x[i]=law.μ+law.σ*x[i]
            continue
        end
        a, b=intercept_prediction(s, i, β)
        δ=((s.y[i]-μ)-a)+(s.dy[i]-b)
        q=inv(1+p)
        z=sqrt(q)*x[i]
        if raw
            v=p<1 ? (n*q)*t*(δ/σ) : (p*q)*(δ/τ)
            x[i]=v+z
        else
            v=p<1 ? μ+p*q*δ : (s.y[i]-a)+(s.dy[i]-b)-q*δ
            x[i]=v+τ*z
        end
    end
    return x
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
    return normal_step(prior, s.offset, error, s.q, -s.origin*s.q)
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

# On a complete grid, row contrasts, column contrasts and the grand
# mean are orthogonal. Only the grand mean couples the two families.
function margin_mean(d, multiplier, τ, p)
    se = τ / sqrt(p)
    d isa Number && return WD.Normal(multiplier*d, se)
    return WD.Normal(multiplier*float(d.μ), hypot(multiplier*float(d.σ), se))
end

function crossed_evidence(s, σ, a, τa, b, τb)
    sa = hypot(σ, sqrt(s.n/s.p)*τa)
    sb = hypot(σ, sqrt(s.n/s.q)*τb)
    sd = hypot(σ, sqrt(s.n)*hypot(a.σ, b.σ))
    penalty = (s.p-1)*log(sa) + (s.q-1)*log(sb) + (s.n-s.p-s.q+1)*log(σ) + log(sd)
    ss =
        abs2(s.row/sa) +
        abs2(s.col/sb) +
        abs2(s.residual/σ) +
        s.n*abs2((((s.origin-a.μ)-b.μ)+s.offset)/sd)
    return -(s.n*WD.log2π + ss)/2 - penalty
end

struct MarginDraw{A,B,T,S,D}
    prior::A
    other::B
    τ::T
    σ::S
    stats::D
    contrasts::Vector{Float64}
end

function Base.rand(rng::WrenCore.AbstractRNG, d::MarginDraw)
    (; prior, other, τ, σ, stats, contrasts) = d
    (; n, origin, offset) = stats
    μ, sd = other isa WD.Normal ? (other.μ, other.σ) : (mean(other), 0.0)
    law = normal_step(prior, offset, hypot(σ/sqrt(n), sd), 1.0, μ-origin)
    grand = rand(rng, law)
    # Project independent noises onto the zero-sum subspace.
    error = σ * sqrt(length(contrasts)/n)
    h = hypot(τ, error)
    z = randn(rng, length(contrasts))
    return grand .+ abs2(τ/h) .* contrasts .+ (τ*(error/h)) .* (z .- mean(z))
end

function margin_plan(graph, name, size, j, names)
    (; scope, priors) = graph
    prior = get(priors, name, nothing)
    prior !== nothing &&
    prior.D === WD.Normal &&
    prior.shape == (size,) &&
    prior.i < j &&
    uses_of(graph, name, prior.i) == [j] &&
    (isempty(names) || name in names) || return nothing
    args = prior.rhs.args
    μ, τ = get(args, 2, 0.0), get(args, 3, 1.0)
    positive_scale(fixed(scope, τ)) || sampled_scale(scope, τ) || return nothing
    multiplier = 1.0
    if calls(scope, μ, *, 2)
        _, c, μ = μ.args
        multiplier = fixed(scope, c)
        multiplier isa Real && isfinite(multiplier) || return nothing
    end
    parameter_shape(scope, μ) == () || return nothing
    parent = get(priors, μ, nothing)
    take =
        μ !== τ &&
        (isempty(names) || μ in names) &&
        parent !== nothing &&
        parent.D === WD.Normal &&
        parent.i < prior.i &&
        uses_of(graph, μ, parent.i) == [prior.i]
    d = take ? prior_law(scope, parent) : nothing
    law = d isa WD.Normal ? QuoteNode(d) : μ
    grand = :($margin_mean($law, $(QuoteNode(multiplier)), $τ, $(QuoteNode(size))))
    return (;
        name,
        prior,
        τ,
        grand,
        multiplier,
        parent=d isa WD.Normal ? parent : nothing,
        law,
    )
end

function crossed_block!(graph, design, i, j, obs, names, retained, draws, eliminated)
    (; p, q) = design
    design.a === design.b && return false
    a = margin_plan(graph, design.a, p, j, names)
    b = margin_plan(graph, design.b, q, j, names)
    (a === nothing || b === nothing) && return false
    s = crossed_moments(design, obs.y)
    s === nothing && return false
    (; n, residual) = s
    center = mean(s.row)
    row, col = s.row .- center, s.col
    stats = (;
        n,
        p,
        q,
        residual,
        s.origin,
        offset=center,
        row=sqrt(n/p)*norm(row),
        col=sqrt(n/q)*norm(col),
    )
    σ = obs.args[2]
    term = :($crossed_evidence(
        $(QuoteNode(stats)),
        $σ,
        $(a.grand),
        $(a.τ),
        $(b.grand),
        $(b.τ),
    ))
    retained[i] = AddLogLikelihood(obs.site.name, term)
    i == j || (retained[j] = OtherStatement(nothing))
    for (m, other, contrasts) in ((a, b.grand, row), (b, a.name, col))
        retained[m.prior.i] = OtherStatement(nothing)
        push!(eliminated, m.name)
        law = :($MarginDraw(
            $(m.grand),
            $other,
            $(m.τ),
            $σ,
            $(QuoteNode(stats)),
            $(QuoteNode(contrasts)),
        ))
        push!(draws, WrenCore._with_rhs(m.prior.site, law))
        m.parent === nothing && continue
        retained[m.parent.i] = OtherStatement(nothing)
        push!(eliminated, m.parent.site.lhs)
        se = :($(/)($(m.τ), $(QuoteNode(sqrt(length(contrasts))))))
        posterior = :($normal_step(
            $(m.law),
            $mean($(m.name)),
            $se,
            $(QuoteNode(m.multiplier)),
            0.0,
        ))
        push!(draws, WrenCore._with_rhs(m.parent.site, posterior))
    end
    return true
end

# The group means are independent after integrating their intercepts.
# Stack them below the within-group QR, in units of their own noise.
function shared_design(s, population, slopes)
    p = size(s.X, 2)
    μ, τ = fill(Float64(slopes.μ), p), fill(Float64(slopes.σ), p)
    X = [s.R[:, 1:p]; s.X .+ s.dx]
    center = population isa WD.Normal ? population.μ : population
    y = [s.R[:, end]-s.R[:, 1:p]*μ; -mean_errors(s, μ, center)]
    n = [zeros(p+1); sqrt.(s.counts)]
    if population isa WD.Normal
        push!(μ, population.μ)
        push!(τ, population.σ)
        X = hcat(X, [zeros(p+1); ones(length(s.counts))])
    end
    weights = [ones(p+1); sqrt.(s.counts)]
    A = X .* transpose(τ) .* weights
    b = y .* weights
    all(isfinite, A) && all(isfinite, b) || return nothing
    classes = shared_classes(hcat(A, b), s.counts, Val(length(μ)+1))
    return (; A, b, n, df=s.n-length(n), μ, τ, classes, total=s.n)
end

# All groups with the same count have the same residual variance. Store
# the cross products with the response as the last column.
function shared_classes(B, counts, ::Val{K}) where {K}
    within = size(B, 1)-length(counts)
    groups = Dict(zero(eltype(counts)) => collect(1:within))
    for (j, n) in pairs(counts)
        push!(get!(Vector{Int}, groups, n), within+j)
    end
    return map(collect(groups)) do (n, rows)
        X = B[rows, :]
        (; n, count=length(rows), gram=SMatrix{K,K}(transpose(X)*X))
    end
end

# A varying slope gives one measurement per group along its covariate.
# Rotate the mean and centered projection into that direction. The
# orthogonal row measures only the shared intercept. After scaling, this
# is the same problem as a varying intercept with weight dot(x,x).
function slope_stats(rows)
    m = length(rows)
    counts, X, y = zeros(m), zeros(m, 1), zeros(m)
    within = zeros(m+1, 2)
    within[end, 2] = norm(s.residual for s in rows)
    for (i, s) in pairs(rows)
        n = sqrt(s.n)
        x = n*(s.x0+s.mx)
        v = n*(s.y0+s.my)
        r = hypot(x, s.scale)
        if iszero(r)
            # There is no information about this group's slope.
            within[i, 1], within[i, 2] = n, v
            continue
        end
        c, t = x/r, s.scale/r
        counts[i] = r^2
        iszero(counts[i]) && return nothing
        X[i] = n*c/r
        y[i] = (c*v+t*s.projection)/r
        within[i, 1], within[i, 2] = n*t, t*v-c*s.projection
    end
    all(small_design, (counts, X, y, within)) || return nothing
    R = qr!(within).R
    return (; n=sum(s->s.n, rows), R, counts, X, y, dx=zeros(m, 1), dy=zeros(m))
end

function shared_system(classes, σ, τ)
    G = zero(first(classes).gram) * one(σ+τ)
    value = zero(σ+τ)
    for c in classes
        v = abs2(σ) + c.n*abs2(τ)
        G += c.gram / v
        value += c.count*log(v)
    end
    return G, value
end

function shared_penalty(classes, σ, τ)
    G, value = shared_system(classes, σ, τ)
    # Eliminate a standard Normal coefficient at each pivot. For very
    # narrow errors or near cancellation use the augmented design instead.
    bound = sqrt(eps(Float64))*maximum(abs, G)
    bound < 1 || return nothing
    for j in 1:(size(G, 1)-1)
        d = 1+G[j, j]
        col = G[:, j]
        G -= (col * transpose(col))/d
        value += log(d)
    end
    return G[end, end] > bound ? value + G[end, end] : nothing
end

function shared_evidence(s, σ, τ)
    if !WD.within_compile() && σ isa Float64 && τ isa Float64
        penalty = shared_penalty(s.classes, σ, τ)
        penalty === nothing || return -(s.total*WD.log2π + penalty)/2 - s.df*log(σ)
    end
    sd = hypot.(σ, s.n .* τ)
    X = s.A ./ sd
    y = reshape(s.b ./ sd, :, 1)
    return projected_score(transpose(X), y, 1.0) - sum(log, sd) + s.df*group_normalizer(σ)
end

struct SharedRegression{sites,T}
    fit::T
end

# These sites are fixed when the block is formed. Keep their names
# available to inference when indexing and rebuilding every draw.
function SharedRegression(fit)
    name(x) = x isa Symbol ? x : nothing
    sites = (name(fit.σ), name(fit.τ), fit.α, fit.β, name(fit.m), fit.scalar)
    return SharedRegression{sites,typeof(fit)}(fit)
end

function shared_factor(s, σ, τ)
    # The score already groups equal observation counts. The same small
    # normal equations give the conditional mean and precision. A unit
    # ridge on the final response column never enters the coefficient solve.
    G, _=shared_system(s.classes, σ, τ)
    R=shared_root(G)
    R===nothing || return R
    sd = hypot.(σ, s.n .* τ)
    X = s.A ./ sd
    k = size(X, 2)
    return qr!([X s.b ./ sd; Matrix{Float64}(I, k, k) zeros(k)]).R
end

function shared_root(G)
    sqrt(eps())*maximum(abs, G)<1 || return nothing
    factor=cholesky(Symmetric(G+I); check=false)
    return issuccess(factor) ? factor.U : nothing
end

function restore_block(block::SharedRegression{sites}, rng, values) where {sites}
    s=block.fit.s
    noise, effect=sites
    σ = noise === nothing ? block.fit.σ : values[WrenCore.VarName{noise}()]
    τ = effect === nothing ? block.fit.τ : values[WrenCore.VarName{effect}()]
    return draw_shared(block, rng, values, σ, τ, shared_factor(s, σ, τ))
end

function draw_shared(block::SharedRegression{sites}, rng, values, σ, τ, R) where {sites}
    (; s, data, raw)=block.fit
    _, _, α, β, m, scalar=sites
    k = length(s.μ)
    # Solve the small triangular system in the draw buffer. The last
    # column of R is the transformed response.
    slopes=randn(rng, k)
    for j in k:-1:1
        z=R[j, end]+slopes[j]
        for i in (j+1):k
            z-=R[j, i]*slopes[i]
        end
        slopes[j]=z/R[j, j]
    end
    slopes .= s.μ .+ s.τ .* slopes
    μ = m === nothing ? block.fit.m : pop!(slopes)
    a=draw_intercepts(rng, data, slopes, μ, σ, τ, raw)
    values = merge(values, named_draw(Val((α,)), a))
    m === nothing || (values = merge(values, named_draw(Val((m,)), μ)))
    β === nothing && return values
    return merge(values, named_draw(Val((β,)), scalar ? only(slopes) : slopes))
end

function shared_block!(graph, α, β, data, σ, i, j, names, retained, blocks, eliminated)
    (; scope, priors) = graph
    args = α.prior.rhs.args
    raw = α.index != j
    if raw
        d = prior_law(scope, α.prior)
        d isa WD.Normal && d.μ == 0 && d.σ == 1 || return false
        m, τ = α.shift, α.mult
    else
        m, τ = get(args, 2, 0.0), get(args, 3, 1.0)
    end
    scale(x) = sampled_scale(scope, x) ? x : fixed(scope, x)
    σ, τ = scale(σ), scale(τ)
    all(x -> x isa Symbol || positive_scale(x), (σ, τ)) || return false
    function eligible(x, reader)
        prior = get(priors, x, nothing)
        prior !== nothing &&
        prior.D === WD.Normal &&
        prior.i < reader &&
        (isempty(names) || x in names) &&
        uses_of(graph, x, prior.i) == [reader] || return nothing
        return prior_law(scope, prior)
    end
    m = something(fixed(scope, m), m)
    population = m
    if m isa Symbol
        m !== τ && m !== σ && m !== β || return false
        population = eligible(m, raw ? α.index : α.prior.i)
        population isa WD.Normal && priors[m].shape == () || return false
    elseif !(m isa Real && β !== nothing)
        return false
    end
    p = size(data.X, 2)
    slopes = β === nothing ? WD.Normal() : eligible(β, j)
    slopes isa WD.Normal && p <= 7 && !(β in (σ, τ)) || return false
    scalar = β !== nothing && priors[β].shape == ()
    s = shared_design(data, population, slopes)
    s === nothing && return false
    for x in (α.name, m, β)
        x isa Symbol || continue
        push!(eliminated, x)
        retained[priors[x].i] = OtherStatement(nothing)
    end
    retained[α.index] = OtherStatement(nothing)
    j == i || (retained[j] = OtherStatement(nothing))
    term = :($shared_evidence($(QuoteNode(s)), $σ, $τ))
    retained[i] = AddLogLikelihood(graph.data[i].site.name, term)
    push!(blocks, SharedRegression((; s, data, α=α.name, β, m, σ, τ, scalar, raw)))
    return true
end

function line_block!(graph, i, obs, names, retained, draws, blocks, eliminated; pool=true)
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
        uses_of(graph, alias, j) == [i] || return false
        if pred isa TrackedQuantity && pred.name === alias
            expr = syntax(pred.expr)
        elseif isexpr(pred, :(=), 2) && first(pred.args) === alias
            expr = syntax(last(pred.args))
        else
            return false
        end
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
            crossed = crossed_design(scope, expr, y)
            crossed === nothing || return crossed_block!(
                graph,
                crossed,
                i,
                j,
                obs,
                names,
                retained,
                draws,
                eliminated,
            )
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
            shared_block!(
                graph,
                α,
                plan.β,
                plan.stats,
                σ,
                i,
                j,
                names,
                retained,
                blocks,
                eliminated,
            ) && return true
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
    if ga isa Vector{Int} &&
       gb === nothing &&
       α !== nothing &&
       α.take &&
       y isa Vector{Float64} &&
       (b === nothing || (b isa Symbol && shared_column(graph, b, x)))
        data = intercept_stats(ga, b === nothing ? () : (x,), y)
        if data !== nothing && (b !== nothing || !allequal(data.counts))
            shared_block!(
                graph,
                α,
                b,
                data,
                σ,
                i,
                j,
                names,
                retained,
                blocks,
                eliminated,
            ) && return true
        end
    end
    rows = centered_lines(x, y, selector)
    (rows === nothing || any(isnothing, rows)) && return false
    if ga===nothing &&
       gb!==nothing &&
       β!==nothing &&
       β.take &&
       y isa Vector{Float64} &&
       a isa Symbol &&
       shared_column(graph, a, x)
        data=slope_stats(rows)
        if data!==nothing
            shared_block!(
                graph,
                β,
                a,
                data,
                σ,
                i,
                j,
                names,
                retained,
                blocks,
                eliminated,
            ) && return true
        end
    end
    am, ac, da = α === nothing ? (1.0, 0.0, a) : (α.mult, α.shift, α.law)
    bm, bc, db = β === nothing ? (1.0, 0.0, something(b, 0.0)) : (β.mult, β.shift, β.law)
    stats = QuoteNode(rows)
    shared = all(e -> e === nothing || e.take, (α, β))
    data = shared && pool ? QuoteNode(repeated_lines(rows)) : stats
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
    together=false
    if score === nothing
        if β !== nothing &&
           β.take &&
           (α === nothing || α.take) &&
           (x isa Vector{Float64} || (x isa Vector{Int} && all(v->Float64(v)==v, x)))
            score, together = joint_population!(
                graph,
                names,
                rows,
                α,
                β,
                a,
                σ,
                j,
                retained,
                draws,
                blocks,
                eliminated,
            )
        end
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
        together && continue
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

# intercept_stats widens the design to Float64. Only do this when the
# original product would also have used double precision.
function shared_column(graph, b, x)
    x isa Vector{Float64} && return true
    x isa Vector{Int} && all(v -> Float64(v) == v, x) || return false
    prior = get(graph.priors, b, nothing)
    prior === nothing && return false
    d = prior_law(graph.scope, prior)
    return d isa WD.Normal && WD.masstype(d, 0) === Float64
end

function group_parent(graph, effect, shared, reader, names)
    if effect === nothing
        name, width = shared, 0.0
    elseif effect.index == reader
        args = effect.prior.rhs.args
        name, width = get(args, 2, 0.0), get(args, 3, 1.0)
        reader = effect.prior.i
    else
        d = prior_law(graph.scope, effect.prior)
        d isa WD.Normal && d.μ == 0 && d.σ == 1 || return nothing
        name, width = effect.shift, effect.mult
        reader = effect.index
    end
    p = get(graph.priors, name, nothing)
    p !== nothing &&
    p.D === WD.Normal &&
    p.shape == () &&
    p.i < reader &&
    name !== width &&
    (isempty(names) || name in names) &&
    uses_of(graph, name, p.i) == [reader] || return nothing
    law = prior_law(graph.scope, p)
    law isa WD.Normal && WD.masstype(law, 0)===Float64 || return nothing
    return (; p, name, width, law)
end

# A sampled or fixed scale can be read directly during reconstruction.
# More general scale expressions still use the conditional model.
struct GroupedLines{N,F}
    sites::N
    fit::F
end

function joint_population!(
    graph,
    names,
    rows,
    α,
    β,
    a,
    σ,
    j,
    retained,
    draws,
    blocks,
    eliminated,
)
    β.prior.shape == () && return nothing, false
    left = group_parent(graph, α, a, j, names)
    right = group_parent(graph, β, nothing, j, names)
    (left === nothing || right === nothing) && return nothing, false
    left.name !== right.name && !(σ in (left.name, right.name)) || return nothing, false
    data=parent_classes(rows, left.law, right.law)
    args = (
        QuoteNode(data),
        QuoteNode(rows),
        σ,
        QuoteNode(left.law),
        left.width,
        QuoteNode(right.law),
        right.width,
    )
    scales=map((σ, left.width, right.width)) do x
        sampled_scale(graph.scope, x) ? WrenCore.VarName{x}() : fixed(graph.scope, x)
    end
    together=α!==nothing && all(x->x isa WrenCore.VarName || positive_scale(x), scales)
    if together
        sites=Val((left.name, right.name, α.name, β.name))
        raw=(α.index!=j, β.index!=j)
        fit=(; data, rows, da=left.law, db=right.law, raw, scales)
        push!(blocks, GroupedLines(sites, fit))
    end
    # Back substitution needs the slope before the intercept.
    for parent in (right, left)
        retained[parent.p.i] = OtherStatement(nothing)
        push!(eliminated, parent.name)
        together && continue
        slope = parent === right ? nothing : right.name
        law = :($parent_conditional($slope, $(args...)))
        push!(draws, WrenCore._with_rhs(parent.p.site, law))
    end
    return :($parent_fit($(args...)).score), together
end

# Eliminate each group's slope projection, then condition its mean on that
# projection. The resulting two rows measure the population coefficients.
# Rotate them into the two prior rows, retaining the square root of the
# precision. A group with a constant covariate adds a zero projection.
function parent_factor(rows, σ, a, τa, b, τb)
    z = zero(σ + τa + τb)
    u, v, w, h, k, total = one(z), z, one(z), z, z, z
    for s in rows
        x, t = s.x0 + s.mx, s.scale
        d = hypot(σ, τb*t)
        g = σ/d
        λ = (τb*t/d)*τb/d
        e = hypot(hypot(σ/sqrt(s.n), τa), τb*g*x)
        δ = s.projection - t*b.μ
        scale = ifelse(iszero(t), one(t), t)
        slope = ifelse(abs(τb*t)>σ, (s.projection-δ*g^2)/scale, b.μ+λ*δ)
        r = (s.y0 - a.μ - s.x0*slope) + (s.my - s.mx*slope)
        total +=
            s.n*WD.log2π + 2(s.n-2)*log(σ) + 2log(d) + 2log(e) + log(s.n) + (s.residual/σ)^2
        l, m, y = a.σ/e, x*g^2*b.σ/e, r/e
        norm = hypot(u, l)
        c, f = u/norm, l/norm
        u = norm
        v, m = c*v+f*m, c*m-f*v
        h, y = c*h+f*y, c*y-f*h
        for (q, p) in ((m, y), (t*b.σ/d, δ/d))
            norm = hypot(w, q)
            c, f = w/norm, q/norm
            w = norm
            k, p = c*k+f*p, c*p-f*k
            total += p^2
        end
    end
    return (; u, v, w, h, k, score=-total/2-log(u)-log(w))
end

# The adjugate of each two-row covariance is linear in the three
# variances. Cache its contribution to the augmented Gram matrix.
cross_products(a, b, c) = SVector(a*a, a*b, b*b, a*c, b*c, c*c)
function parent_classes(rows, a, b)
    total = sum(s->s.n, rows)
    residual = sum(s->s.residual^2, rows)
    groups = Dict{NTuple{3,Float64},Tuple{Int,NTuple{3,SVector{6,Float64}}}}()
    for s in rows
        x, t, n = s.x0+s.mx, s.scale, Float64(s.n)
        p = s.projection-t*b.μ
        y = (s.y0-a.μ-s.x0*b.μ)+(s.my-s.mx*b.μ)
        key = (n, t^2+n*x^2, n*t^2)
        along = cross_products(0.0, t*b.σ, p)
        mean = cross_products(a.σ, x*b.σ, y)
        contrast = cross_products(-t*a.σ, 0.0, x*s.projection-t*((s.y0-a.μ)+s.my))
        terms = (along+n*mean, n*along, n*contrast)
        count, acc = get(groups, key, (0, map(zero, terms)))
        groups[key] = (count+1, acc .+ terms)
    end
    return (; total, residual, groups=collect(groups))
end

function parent_gram(groups, v, r, s, cost)
    gram = zero(SVector{6,Float64})
    product=1.0
    for ((n, x, t), (count, (G, H, J))) in groups
        det = v*(v+n*r+x*s) + t*r*s
        gram += (v*G+r*H+s*J)/det
        # Combine singleton determinants, keeping the product and
        # its reciprocal well inside the normal range.
        if count==1 && 1e-75 <= det <= 1e75
            product*=det
            if product<1e-75 || product>1e75
                cost+=log(product)
                product=1.0
            end
        else
            cost+=count*log(det)
        end
    end
    return gram, cost+log(product)
end

function parent_fit(classes, rows, σ, a, τa, b, τb)
    if σ isa Float64 && τa isa Float64 && τb isa Float64 && !WD.within_compile()
        (; total, residual, groups) = classes
        v, r, s = σ^2, τa^2, τb^2
        cost = total*WD.log2π + (total-2length(rows))*log(v) + residual/v
        gram, cost=parent_gram(groups, v, r, s, cost)
        aa, ab, bb, ay, by, yy = gram
        u = 1+aa
        w = 1+bb-ab^2/u
        shift = by-ab*ay/u
        penalty = yy-ay^2/u-shift^2/w
        bound = sqrt(eps())*maximum(abs, gram)
        if bound < 1 && penalty>bound && w>0 && isfinite(cost)
            score = -(cost+log(u)+log(w)+penalty)/2
            return (;
                u=sqrt(u),
                v=ab/sqrt(u),
                w=sqrt(w),
                h=ay/sqrt(u),
                k=shift/sqrt(w),
                score,
            )
        end
    end
    return parent_factor(rows, σ, a, τa, b, τb)
end
function parent_conditional(slope, classes, rows, σ, a, τa, b, τb)
    (; u, v, w, h, k) = parent_fit(classes, rows, σ, a, τa, b, τb)
    slope === nothing && return WD.Normal(b.μ+b.σ*k/w, b.σ/w)
    return WD.Normal(a.μ+a.σ*(h-v*((slope-b.μ)/b.σ))/u, a.σ/u)
end

function parent_pair(rng, fit)
    zb=(fit.k+randn(rng))/fit.w
    za=(fit.h-fit.v*zb+randn(rng))/fit.u
    return za, zb
end

function restore_block(block::GroupedLines, rng, values)
    (; data, rows, da, db, scales)=block.fit
    σ, τa, τb=map(x->x isa WrenCore.VarName ? values[x] : x, scales)
    fit=parent_fit(data, rows, σ, da, τa, db, τb)
    z=parent_pair(rng, fit)
    return merge(values, parent_effects(rng, block, σ, τa, τb, z...))
end

# For grouped lines the centered projection first updates the slope.
# The group mean then updates both coefficients. Draw standardized effects
# directly, even for small group scales that round away in the sum.
function parent_effects(rng, block, σ, τa, τb, za, zb)
    (; rows, da, db, raw)=block.fit
    a=da.μ+da.σ*za
    b=db.μ+db.σ*zb
    β=randn(rng, length(rows))
    α=randn(rng, length(rows))
    t, w=τa/σ, τb/σ
    weight=inv(σ)
    for (i, s) in pairs(rows)
        x=s.x0+s.mx
        y=(s.y0-a-b*s.x0)+(s.my-b*s.mx)
        # Complete the square in the intercept. The mean adds precision
        # c to the slope fit after accounting for the unknown intercept.
        Q=w*s.scale
        X=w*x
        A=1+s.n*t^2
        ia=inv(A)
        c=s.n*ia
        B=1+Q^2+c*X^2
        if A+B<inv(sqrt(eps())) && isfinite(weight)
            ib=inv(B)
            z=(s.projection-b*s.scale)*weight
            r=y*weight
            v=(Q*z+c*X*r)*ib+β[i]*sqrt(ib)
            u=c*t*(r-X*v)+α[i]*sqrt(ia)
            α[i]=raw[1] ? u : a+τa*u
            β[i]=raw[2] ? v : b+τb*v
        else
            # A precise reading can cancel the prior mean. Update in
            # the original units instead of adding a large deviation.
            ai, am, ac=raw[1] ? (WD.Normal(), τa, a) : (WD.Normal(a, τa), 1.0, 0.0)
            bi, bm, bc=raw[2] ? (WD.Normal(), τb, b) : (WD.Normal(b, τb), 1.0, 0.0)
            d=line_conditional((s,), σ, ai, bi, am, ac, bm, bc, true, true)
            β[i]=d.μ+d.σ*β[i]
            e=line_conditional((s,), σ, ai, β[i], am, ac, bm, bc, false, true)
            α[i]=e.μ+e.σ*α[i]
        end
    end
    return named_draw(block.sites, a, b, α, β)
end
