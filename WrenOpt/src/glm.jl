# Change the units of the unconstrained coordinate. The prior owns the
# support transform, including its Jacobian, and all model-space operations.
struct Coefficient{D,T} <: WD.UnivariateDist
    prior::D
    width::Float64
    shift::T
end
Base.rand(rng::WrenCore.AbstractRNG, d::Coefficient) = rand(rng, d.prior)
WrenCore.logdensityof(d::Coefficient, x::Number) = logdensityof(d.prior, x)
Plaice.from_unconstrained_vec(d::Coefficient) = Restore(d)
Plaice.to_unconstrained_vec(d::Coefficient) = Standardize(d)
function Plaice.with_logabsdet_jacobian(t::Standardize{<:Coefficient}, x::Number)
    (; prior, width, shift) = t.dist
    v, j = Plaice.with_logabsdet_jacobian(Plaice.scalar_to_scalar_bijector(prior), x)
    return [(v - shift) / width], j - log(abs(width))
end
function Plaice.with_logabsdet_jacobian(t::Restore{<:Coefficient}, z::AbstractVector)
    (; prior, width, shift) = t.dist
    u = sum(z)
    v = restore_precision(u, width * u + shift)
    inverse = Plaice.inverse(Plaice.scalar_to_scalar_bijector(prior))
    x, j = Plaice.with_logabsdet_jacobian(inverse, v)
    return x, j + log(abs(width))
end

function Plaice.with_logabsdet_jacobian(t::Standardize{<:WhitenedSlopes}, x::AbstractVector)
    (; map, intercept) = t.dist
    centered=intercept===nothing ? x : x .+ map.h .* intercept
    return map.R * centered, -map.jac
end
function Plaice.with_logabsdet_jacobian(t::Restore{<:WhitenedSlopes}, z::AbstractVector)
    (; map, intercept) = t.dist
    b = map.B * z
    intercept===nothing || (b = b .- map.h .* intercept)
    return restored_vector(z, b), map.jac
end

# Only replace a whole site that still has its original prior in this block.
function free_site(scope, output, name, before, laws, shape)
    name isa Symbol &&
    !haskey(scope.conditioned, name) &&
    parameter_shape(scope, name) == shape || return nothing
    stmt = get(scope.samples, name, nothing)
    stmt === nothing && return nothing
    i = findfirst(x -> x === stmt, output)
    i !== nothing && i < before || return nothing
    info = site_call(scope, stmt)
    info !== nothing && info.D in laws && info.site.lhs === name || return nothing
    return (; i, info.D, info.site, info.rhs)
end

function resolved_qr!(X)
    all(isfinite, X) || return nothing
    R = qr!(X).R
    all(isfinite, R) || return nothing
    s = svdvals(R)
    last(s) > sqrt(eps(Float32)) * first(s) || return nothing
    return R
end

correlated_columns(R) =
    any(j -> abs(R[j, j]) < sqrt(0.75)*norm(view(R, :, j)), 2:size(R, 2))

# At zero log odds the information is X'X/4. The row signs cancel.
# Put the intercept last in QR so it can be drawn first in the model.
function logit_coordinates!(scope, output, i, expr)
    _, design, β, α, _ = expr.args
    X = design.value
    X isa Matrix{Float64} || return
    n, k = size(X)
    k > 1 && n > 2k || return
    p = k - (α !== nothing)
    slopes = free_site(scope, output, β, i, (WD.Flat,), (p,))
    slopes === nothing && return
    if α !== nothing
        intercept = free_site(scope, output, α, slopes.i, (WD.Flat,), ())
        intercept === nothing && return
    end
    R = resolved_qr!(copy(X))
    R === nothing && return
    # Small correlations do not justify another matrix product per proposal.
    correlated_columns(R) || return
    A = UpperTriangular(R[1:p, 1:p])
    h = α === nothing ? zeros(p) : A \ R[1:p, end]
    B = Matrix(inv(A)) .* 2
    map = (; R=Matrix(A) ./ 2, B, h, jac=-sum(log ∘ abs, diag(A) ./ 2))
    all(isfinite, B) && all(isfinite, h) && isfinite(map.jac) || return
    if α !== nothing
        scale = 2/abs(R[end, end])
        positive_scale(scale) || return
        law = :($Coefficient($(intercept.rhs), $(QuoteNode(scale)), 0.0))
        output[intercept.i] = WrenCore._with_rhs(intercept.site, law)
    end
    law = :($WhitenedSlopes($(slopes.rhs), $p, $(QuoteNode(map)), $α))
    output[slopes.i] = WrenCore._with_rhs(slopes.site, law)
end

# The counts set the location and scale of each proposal coordinate.
# Keep the original count score and Normal prior at the restored effects.
@inline function count_norm(σ, noise)
    # Use the simple norm in the normal range. Keep hypot for tails where
    # either square can overflow or their sum can underflow.
    q = abs2(σ) + abs2(noise)
    return floatmin(Float64) <= q < Inf ? sqrt(q) : hypot(σ, noise)
end

@inline function count_width(σ, noise)
    h = count_norm(σ, noise)
    r = σ / h
    return r, ifelse(σ <= noise, σ * (noise / h), noise * r)
end

function count_location(d)
    (; σ, mean, data) = d
    h = hypot.(σ, data.noise)
    r = σ ./ h
    width = ifelse.(σ .<= data.noise, σ .* (data.noise ./ h), r .* data.noise)
    return abs2.(r) .* (data.anchor .- mean), width
end
function Plaice.with_logabsdet_jacobian(t::Standardize{<:CountEffects}, x::AbstractVector)
    center, width = count_location(t.dist)
    return (x .- center) ./ width, -sum(log, width)
end
function Plaice.with_logabsdet_jacobian(t::Restore{<:CountEffects}, z::AbstractVector)
    (; σ, mean, data) = t.dist
    if !WD.within_compile() &&
       σ isa Float64 &&
       mean isa Vector{Float64} &&
       eltype(data.noise) === Float64 &&
       eltype(z) === Float64
        # The sampler needs the effects and the log determinant in one pass.
        e = similar(mean)
        jac = 0.0
        for i in eachindex(e, z, data.noise, data.anchor)
            r, width = count_width(σ, data.noise[i])
            e[i] = abs2(r) * (data.anchor[i] - mean[i]) + width * z[i]
            jac += log(width)
        end
        return restored_vector(z, e), jac
    end
    center, width = count_location(t.dist)
    return restored_vector(z, center .+ width .* z), sum(log, width)
end

# Some models draw flat effects just before the scale and score their
# Normal prior later. Read both sites in source order. Decode the scale
# first, then accumulate both sites in the original order.
struct DeferredEffects <: AbstractWrenExpr end
struct JointEffects <: AbstractWrenExpr
    effects::Sample
    scale::Sample
end
WrenCore.emit_model_expr(::DeferredEffects, accs, conditioned, source, space, ctx) = nothing
function WrenCore.emit_model_expr(pair::JointEffects, accs, conditioned, source, space, ctx)
    (; effects, scale) = pair
    e, σ = effects.lhs, scale.lhs
    ev, sv = WrenCore.VarName{e}(), WrenCore.VarName{σ}()
    en, sn = Val(effects.name), Val(scale.name)
    _, prior, n = effects.rhs.args[1:3]
    @gensym ed sd raw_e raw_s tv_e tv_s jac_e jac_s
    return quote
        $ed = $(WrenCore.iid)($prior, $n)
        $raw_e = $(WrenCore.get_latent)($source, $ev, $ed, $en)
        $sd = $(syntax(scale.rhs))
        $raw_s = $(WrenCore.get_latent)($source, $sv, $sd, $sn)
        $σ, $tv_s, $jac_s = $(WrenCore.apply_parameter_space)($space, $raw_s, $sv, $sd)
        $ed = $(effects.rhs)
        $e, $tv_e, $jac_e = $(WrenCore.apply_parameter_space)($space, $raw_e, $ev, $ed)
        $accs = $(WrenCore.accumulate_assume!!)($accs, $e, $tv_e, $ev, $ed, $jac_e, $e, $en)
        $accs = $(WrenCore.accumulate_assume!!)($accs, $σ, $tv_s, $sv, $sd, $jac_s, $σ, $sn)
        $σ
    end
end

function effect_scale(scope, stmts, effects, i, n)
    rhs = effects.rhs
    if effects.D === WD.Flat
        j = findnext(is_statement, stmts, i+1)
        j === nothing && return nothing
        stmt = stmts[j]
        stmt isa IID && stmt.tilde isa Observe && stmt.tilde.lhs === effects.site.lhs ||
            return nothing
        obs = site_call(scope, stmt)
        obs !== nothing && obs.D === WD.Normal && obs.shape == (n,) || return nothing
        rhs = obs.rhs
    end
    length(rhs.args) == 3 && fixed(scope, rhs.args[2]) in (0, 0.0) || return nothing
    return last(rhs.args)
end

function count_link(scope, loop)
    (; site, idx, y) = loop
    y isa Vector && !isempty(y) || return nothing
    D = distribution(scope, site.rhs)
    D in (WD.PoissonLog, WD.BinomialLogit, WD.NegativeBinomial) || return nothing
    args = site.rhs.args
    length(args) == (D === WD.PoissonLog ? 2 : 3) || return nothing
    η = last(args)
    r, logit = nothing, false
    if D === WD.NegativeBinomial
        r = fixed(scope, args[2])
        if r === nothing && args[2] !== idx && sampled_scale(scope, args[2])
            r = args[2]
        else
            positive_scale(r) || return nothing
        end
        logit = calls(scope, η, WD.logistic, 1)
        if logit
            η = last(η.args)
        else
            # Mean parameterization p = r / (r + exp(η)).
            calls(scope, η, /, 2) && η.args[2] == args[2] || return nothing
            denom = last(η.args)
            calls(scope, denom, +, 2) && denom.args[2] == args[2] || return nothing
            calls(scope, last(denom.args), exp, 1) || return nothing
            η = last(last(denom.args).args)
        end
    end
    name = indexed(η, idx)
    name isa Symbol && name !== idx && get(scope.writes, name, 0) == 1 || return nothing
    return (; name, D, r, logit, y)
end

# Curvature at a smoothed count sets the sampler units. These approximations
# never replace a distribution or its support in the log density.
function count_metric(scope, loop, link)
    (; D, r, logit) = link
    (; site, idx, y) = loop
    all(c -> isfinite(c) && c >= 0 && isinteger(c), y) || return nothing
    a = Float64.(y) .+ 0.5
    k, anchor = if D === WD.BinomialLogit
        trials = trial_counts(scope, site.rhs.args[2], idx, length(y))
        trials === nothing && return nothing
        all(i -> y[i] <= group_value(trials, i), eachindex(y)) || return nothing
        b = Float64.(trials) .- Float64.(y) .+ 0.5
        a .* (b ./ (a .+ b)), log.(a ./ b)
    elseif D === WD.NegativeBinomial
        if r isa Symbol
            # A unit shape only sets the fixed coefficient QR. The effect
            # precision at each proposal is 1 / (1/a + 1/r).
            k = a ./ (a .+ 1)
            data = (; noise=inv.(sqrt.(a)), anchor=log.(a))
            return (; k, data)
        end
        t = Float64(r)
        a .* (t ./ (a .+ t)), logit ? log.(t ./ a) : log.(a)
    else
        a, log.(a)
    end
    all(positive_scale, k) && all(isfinite, anchor) || return nothing
    return (; k, data=(; noise=inv.(sqrt.(k)), anchor))
end

function count_data(data, r, logit)
    noise = hypot.(data.noise, inv(sqrt(r)))
    anchor = logit ? log(r) .- data.anchor : data.anchor
    return (; noise, anchor)
end

# On a complete grid the total rate factors into the two sums of
# exponentials. The linear part needs only the observed margins.
function crossed_poisson(scope, expr, y)
    design = crossed_design(scope, expr, y)
    design === nothing && return nothing
    (; a, b, p, q) = design
    length(y) > p + q && all(valid_count, y) || return nothing
    # As in indexed_score, leave large near-mode cancellations to PoissonLog.
    hi = Float64(maximum(y))
    hi * log1p(hi) <= inv(sqrt(eps(Float64))) || return nothing
    margins = crossed_margins(design, y, 0.0)
    margins === nothing && return nothing
    # A proposal can switch to the original score, so keep every factorial
    # even in aggressive mode.
    constant = sum(k -> WD.loggamma(Float64(k) + 1), y)
    stats = (; margins..., total=sum(margins.row), constant)
    value = :($crossed_poisson_score($a, $b, $(QuoteNode(stats))))
    guard = :(
        $(!)($(WD.within_compile)()) &&
        $safe_coefficient($a, $(QuoteNode((p,))), 1) &&
        $safe_coefficient($b, $(QuoteNode((q,))), 1)
    )
    return (; value, guard)
end

function poisson_margin(x, counts)
    peak = maximum(x)
    linear = mass = zero(peak)
    for i in eachindex(x, counts)
        δ = x[i] - peak
        linear += counts[i] * δ
        mass += exp(δ)
    end
    return peak, linear, mass
end

function crossed_poisson_score(a, b, s)
    x, u, r = poisson_margin(a, s.row)
    y, v, t = poisson_margin(b, s.col)
    # Combine the shifts before exponentiating. They can have opposite
    # signs even when every individual rate is close to one.
    peak = x + y
    return u + v + s.total * peak - s.constant - exp(peak) * (s.replicas * r * t)
end

# Follow the predictor from right to left so the score can add columns
# in source order. Products of indicator columns are interaction terms.
function count_design(scope, μ, n)
    binding(scope, :+) === (+) && binding(scope, :*) === (*) || return nothing
    names = Symbol[]
    columns = Vector{Float64}[]
    while true
        plus = isexpr(μ, :call, 3) && first(μ.args) === :.+
        term = plus ? last(μ.args) : μ
        col = nothing
        while isexpr(term, :call, 3) && first(term.args) === :.*
            _, a, b = term.args
            x = design_column(scope, b, nothing)
            if x === nothing
                a, b = b, a
                x = design_column(scope, b, nothing)
            end
            x isa Vector && length(x) == n || return nothing
            if x isa Vector{Float64} && col === nothing
                col = x
            elseif x isa Vector{Int} && all(v -> v == 0 || v == 1, x)
                col = col === nothing ? Float64.(x) : col .* x
            else
                return nothing
            end
            term = a
        end
        term isa Symbol && parameter_shape(scope, term) == () || return nothing
        push!(names, term)
        push!(columns, col === nothing ? ones(n) : col)
        plus || break
        μ = μ.args[2]
    end
    allunique(names) && n > 2 * length(names) && all(c -> all(isfinite, c), columns) ||
        return nothing
    return (; X=stack(reverse!(columns)), names=reverse!(names))
end

function assigned_expression(stmt, name)
    stmt isa TrackedQuantity && stmt.name === name && return stmt.expr
    isexpr(stmt, :(=), 2) && first(stmt.args) === name && return last(stmt.args)
    return nothing
end

function centered_input(scope, x)
    isexpr(x, :call, 3) &&
    first(x.args) === :.- &&
    calls_on(scope, last(x.args), mean, x.args[2]) || return nothing
    return x.args[2]
end

function precision_input(scope, x)
    calls(scope, x, /, 2) && fixed(scope, x.args[2]) == 1 || return nothing
    root = last(x.args)
    calls(scope, root, sqrt, 1) || return nothing
    return last(root.args)
end

function count_coordinates!(scope, stmts, output, i)
    loop = observation_loop(scope, stmts[i])
    loop === nothing && return
    link = count_link(scope, loop)
    link === nothing && return
    name = link.name
    j = previous_statement(stmts, i)
    j === nothing && return
    expr = assigned_expression(stmts[j], name)
    isexpr(expr, :call, 3) && first(expr.args) === :.+ || return
    n = length(loop.y)
    laws = (WD.Uniform, WD.Normal, WD.Flat)
    fixed_design = count_design(scope, expr, n)
    if fixed_design !== nothing
        (; X, names) = fixed_design
        columns = map(a -> free_site(scope, output, a, j, laws, ()), names)
        any(isnothing, columns) && return
        metric = count_metric(scope, loop, link)
        metric === nothing ||
            count_coefficients!(scope, output, X, metric.k, columns; correlated=true)
        return
    end
    _, μ, e = expr.args
    e isa Symbol || ((μ, e) = (e, μ))
    preceding = previous_statement(stmts, j)
    preceding === nothing && return
    alias = stmts[preceding]
    centered = alias isa TrackedQuantity && alias.name === e
    if centered
        e = centered_input(scope, alias.expr)
        e === nothing && return
    end
    effects = free_site(scope, output, e, j, (WD.Normal, WD.Flat), (n,))
    effects === nothing && return
    σ = effect_scale(scope, stmts, effects, i, n)
    σ isa Symbol || return
    if sampled_scale(scope, σ)
        scale = findfirst(x -> x === scope.samples[σ], output)
        scale === nothing && return
        output[scale] isa Sample && output[scale].lhs === σ || return
        if scale > effects.i
            effects.D === WD.Flat && previous_statement(stmts, scale) == effects.i || return
            isexpr(scope.samples[σ].rhs, :call) || return
            all(a -> fixed(scope, a) isa Real, scope.samples[σ].rhs.args[2:end]) || return
        end
    else
        # The scale may be a tracked transform of a sampled precision.
        scale = previous_statement(stmts, effects.i)
        scale === nothing && return
        s = stmts[scale]
        s isa TrackedQuantity &&
        s.name === σ &&
        s.always_evaluated &&
        get(scope.writes, σ, 0) == 1 || return
        sampled_scale(scope, precision_input(scope, s.expr)) || return
    end
    design = count_design(scope, μ, n)
    design === nothing && return
    (; X, names) = design
    columns = map(a -> free_site(scope, output, a, effects.i, laws, ()), names)
    any(isnothing, columns) && return
    metric = count_metric(scope, loop, link)
    metric === nothing && return
    (; k, data) = metric
    inputs = QuoteNode(data)
    if link.r isa Symbol
        shape = findfirst(s -> s === scope.samples[link.r], output)
        shape !== nothing && shape < effects.i || return
        inputs = :($count_data($inputs, $(link.r), $(link.logit)))
    end
    law = :($CountEffects($(effects.rhs), $n, $σ, $(syntax(μ)), $inputs))
    mapped = WrenCore._with_rhs(effects.site, law)
    if scale < effects.i
        output[effects.i] = mapped
    else
        output[effects.i] = DeferredEffects()
        output[scale] = JointEffects(mapped, output[scale])
    end
    count_coefficients!(scope, output, X, k, columns)
    first_use = centered ? preceding : j
    previous_statement(stmts, first_use) == max(effects.i, scale) || return
    plan = (; effects, scale, σ, design, data, link, centered, alias)
    fuse_counts!(scope, stmts, output, i, plan)
end

# Reverse the design for QR. The triangular solve for each coefficient
# then needs only earlier sites. Linearize the bounded support transform
# at its midpoint for the metric, never for the actual parameter value.
function count_coefficients!(scope, output, X, k, columns; correlated=false)
    order = sortperm(columns; by=c->c.i)
    sites = columns[order]
    widths, centers = Float64[], Float64[]
    penalties = zeros(length(sites))
    for (i, c) in pairs(sites)
        if c.D !== WD.Uniform
            if c.D === WD.Normal
                d = prior_law(scope, c)
                d isa WD.Normal || return
                penalties[i] = inv(d.σ)
            end
            push!(widths, 1.0)
            push!(centers, 0.0)
            continue
        end
        args = c.rhs.args[2:end]
        length(args) == 2 || return
        a, b = map(v -> fixed(scope, v), args)
        a isa Real && b isa Real && b > a || return
        push!(widths, (Float64(b)-Float64(a))/4)
        push!(centers, (Float64(b)+Float64(a))/2)
    end
    A = sqrt.(k) .* X[:, reverse(order)] .* reverse(widths)'
    any(!iszero, penalties) && (A = [A; Diagonal(reverse(penalties))])
    R = resolved_qr!(A)
    R === nothing && return
    correlated && !correlated_columns(R) && return
    L = reverse(R; dims=(1, 2))
    scale = inv.(diag(L))
    weights = (L .* scale) ./ widths'
    all(isfinite, scale) && all(isfinite, weights) && all(isfinite, centers) || return
    for (i, c) in pairs(sites)
        earlier = 1:(i-1)
        fit = (;
            scale=scale[i],
            weights=Tuple(weights[i, earlier]),
            centers=Tuple(centers[earlier]),
        )
        values = map(j -> sites[j].site.lhs, earlier)
        law = :($Coefficient($(c.rhs), $(QuoteNode(fit)), $(values...)))
        output[c.i] = WrenCore._with_rhs(c.site, law)
    end
end


function Coefficient(prior, fit::NamedTuple, earlier...)
    shift = 0.0
    for j in eachindex(earlier)
        shift -= fit.weights[j] * (earlier[j] - fit.centers[j])
    end
    return Coefficient(prior, fit.scale, shift)
end

# A score-only call needs neither the restored vector nor the predictor.
# Keep the ordinary block for draws, tracked values and array backends.
struct CountBlock <: AbstractWrenExpr
    ordinary::WrenExpr
    effects::Sample
    scale::Union{Nothing,Sample}
    kernel::Expr
end

function WrenCore.emit_model_expr(p::CountBlock, accs, conditioned, source, space, ctx)
    args = (accs, conditioned, source, space, ctx)
    ordinary = WrenCore.emit_statements(p.ordinary.args, args...)
    scale = p.scale === nothing ? nothing : WrenCore.emit_model_expr(p.scale, args...)
    vn = WrenCore.VarName{p.effects.lhs}()
    name = Val(p.effects.name)
    @gensym raw
    kernel = Expr(:call, count_score, accs, :($raw.value), p.kernel.args...)
    return quote
        if $score_only($accs) &&
           $source isa $(WrenCore.FromVector{Vector{Float64}}) &&
           $space isa $(WrenCore.UnconstrainedSpace) &&
           (
               $raw=$(WrenCore.get_latent)($source, $vn, nothing, $name);
               $raw.transform isa $(WrenCore.AsUnconstrainedVec)
           )
            $scale
            $accs = $kernel
        else
            $ordinary
        end
    end
end

@inline count_term(D, η, stats, shape) = score(D(η), stats)
@inline function count_term(::Type{WD.NegativeBinomial}, η, stats, shape)
    r = shape === nothing ? stats.r : shape.r
    p = stats.logit ? WD.logistic(η) : r / (r + exp(η))
    if shape !== nothing && shape.weights === nothing
        return logdensityof(WD.NegativeBinomial(r, p), stats.total)
    end
    return score(WD.NegativeBinomial(r, p), stats)
end

count_shape(r, weights) = (; r, weights, noise=inv(sqrt(r)), shift=log(r))

function count_array(r, η, logit, y)
    p = logit ? WD.logistic.(η) : r ./ (r .+ exp.(η))
    return inline_count_fallback(r, p, y)
end

@inline function effect_width(σ, noise, shape)
    adjusted = shape === nothing ? noise : count_norm(noise, shape.noise)
    r, width = count_width(σ, adjusted)
    return r, width, log(width)
end

function count_score(
    accs,
    z,
    ::Type{D},
    σ,
    summary,
    shape,
    ::Val{flat},
    ::Val{centered},
    β::Vararg{Any,N},
) where {D,flat,centered,N}
    ll = prior = jac = 0.0
    effects = centered ? similar(z) : nothing
    (; rows, noise) = summary
    # Equal fixed errors still share a width when dispersion changes.
    # Read each effect and add its log Jacobian in the original order.
    widths = noise === nothing ? nothing : map(x -> effect_width(σ, x, shape), noise)
    for i in eachindex(z, rows)
        row = rows[i]
        μ = foldl(+, map(*, row.x, β))
        anchor =
            shape !== nothing && row.stats.logit ? shape.shift - row.anchor : row.anchor
        r, width, logwidth =
            widths === nothing ? effect_width(σ, row.noise, shape) : widths[row.index]
        e = abs2(r) * (anchor - μ) + width * z[i]
        if centered
            effects[i] = e
        else
            ll += count_term(D, μ + e, row.stats, shape)
        end
        prior -= abs2(e / σ) / 2
        jac -= logwidth
    end
    if centered
        # Centering introduces one dependency across rows. Subtract the
        # mean before adding the predictor, just as in the original model.
        offset = mean(effects)
        for i in eachindex(rows, effects)
            μ = foldl(+, map(*, rows[i].x, β))
            ll += count_term(D, μ + (effects[i] - offset), rows[i].stats, shape)
        end
    end
    if shape !== nothing && shape.weights !== nothing
        ll += tail_coefficient(shape.r, shape.weights)
    end
    prior -= length(z) * (log(σ) + WD.log2π / 2)
    # A Flat site has a separate Normal observation in the likelihood.
    lp = WrenCore.getacc(accs, Val(:LogPrior))
    lk = WrenCore.getacc(accs, Val(:LogLikelihood))
    lj = WrenCore.getacc(accs, Val(:LogJacobian))
    accs = WrenCore.setacc!!(accs, WrenCore.acclogp(lp, flat ? 0.0 : prior))
    accs = WrenCore.setacc!!(accs, WrenCore.acclogp(lk, flat ? ll + prior : ll))
    return WrenCore.setacc!!(accs, WrenCore.acclogp(lj, jac))
end

function fuse_counts!(scope, stmts, output, i, plan)
    scope.drop_constants || return
    (; effects, scale, σ, design, data, link, centered, alias) = plan
    (; X, names) = design
    hidden =
        centered ? (effects.site.lhs, alias.name, link.name) : (effects.site.lhs, link.name)
    obs = output[i]
    shape = nothing
    if link.D === WD.NegativeBinomial
        # These links occur inside the probability argument. Keep the same
        # normalization as the original row density, including at zero.
        link.y isa Vector{Int} || return
        stmts[i] isa Batch && stmts[i].force && return
        obs === stmts[i] ||
            (
                obs isa AddLogLikelihood &&
                isexpr(obs.expr, :call) &&
                first(obs.expr.args) === row_score
            ) ||
            return
        D = link.D
        if link.r isa Symbol
            weights = failure_weights(link.y)
            shape = :($count_shape($(link.r), $(QuoteNode(weights))))
            stats = (; z=0, n=1, total=link.y, correction=0.0, link.logit)
        else
            r = Float64(link.r)
            correction = .-failure_coefficient.(Float64.(link.y), r)
            all(isfinite, correction) || return
            stats = (; z=0, n=1, total=link.y, correction, r, link.logit)
        end
    else
        obs isa AddLogLikelihood && isexpr(obs.expr, :call, 4) || return
        f, D, predictor, groups = obs.expr.args
        f === group_score && predictor === link.name && groups isa QuoteNode || return
        (; labels, stats) = groups.value
        labels isa Base.OneTo && length(labels) == size(X, 1) && stats isa NamedTuple ||
            return
    end
    flat = effects.D === WD.Flat
    stop = flat ? findnext(is_statement, stmts, i + 1) : i
    # A final Normal observation implicitly returns the effect vector.
    flat && stop == findlast(is_statement, stmts) && return
    for k in (stop+1):length(stmts)
        stmt = stmts[k]
        stmt isa LineNumberNode && continue
        stmt isa TrackedQuantity && !stmt.always_evaluated && continue
        ex = syntax(stmt)
        any(x -> WrenCore.occurs_in_expr(ex, x), hidden) && return
    end
    later = scale > effects.i ? stmts[scale] : nothing
    body = map(effects.i:stop) do k
        stmt = output[k]
        if k == i && D === WD.NegativeBinomial
            # A scalar probability expression can force a comprehension on
            # the device. Broadcast the same link over the restored vector.
            site = observation_loop(scope, stmts[i]).site
            term = :($count_array(
                $(link.r),
                $(link.name),
                $(link.logit),
                $(QuoteNode(link.y)),
            ))
            stmt = AddLogLikelihood(site.name, term)
        end
        stmt === stmts[k] || stmt isa Rewrite ? stmt : Rewrite(stmts[k], stmt, scope)
    end
    summary = pack_count_rows(X, stats, data, Val(length(names)))
    kernel =
        Expr(:tuple, D, σ, QuoteNode(summary), shape, Val(flat), Val(centered), names...)
    output[effects.i] = CountBlock(WrenExpr(:block, body), effects.site, later, kernel)
    for k in (effects.i+1):stop
        is_statement(stmts[k]) && (output[k] = DeferredEffects())
    end
end

function pack_count_rows(X, stats, data, ::Val{N}) where {N}
    table = distinct_values(data.noise)
    rows = map(eachindex(data.anchor)) do i
        x = ntuple(j -> X[i, j], Val(N))
        row = (; x, anchor=data.anchor[i], stats=stat_row(stats, i))
        table === nothing ? (; row..., noise=data.noise[i]) :
        (; row..., index=last(table)[i])
    end
    return (; rows, noise=table === nothing ? nothing : first(table))
end
