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

function Plaice.with_logabsdet_jacobian(t::Standardize{<:LogitSlopes}, x::AbstractVector)
    (; map, intercept) = t.dist
    return map.R * (x .+ map.h .* intercept), -map.jac
end
function Plaice.with_logabsdet_jacobian(t::Restore{<:LogitSlopes}, z::AbstractVector)
    (; map, intercept) = t.dist
    b = map.B * z .- map.h .* intercept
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
    any(j -> abs(R[j, j]) < sqrt(0.75) * norm(view(R, :, j)), 2:k) || return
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
    law = :($LogitSlopes($(slopes.rhs), $p, $(QuoteNode(map)), $(something(α, 0.0))))
    output[slopes.i] = WrenCore._with_rhs(slopes.site, law)
end

# The counts set the location and scale of each proposal coordinate.
# Keep the original Poisson score and Normal prior at the restored effects.
function count_location(d)
    (; σ, mean, data) = d
    r = σ ./ hypot.(σ, data.noise)
    width = r .* data.noise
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
       eltype(z) === Float64
        # The sampler needs the effects and the log determinant in one pass.
        e = similar(mean)
        jac = 0.0
        for i in eachindex(e, z, data.noise, data.anchor)
            r = σ / hypot(σ, data.noise[i])
            width = r * data.noise[i]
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
    σ = last(rhs.args)
    return sampled_scale(scope, σ) ? σ : nothing
end

function count_coordinates!(scope, stmts, output, i)
    loop = observation_loop(scope, stmts[i])
    loop === nothing && return
    (; site, idx, y) = loop
    distribution(scope, site.rhs) === WD.PoissonLog && length(site.rhs.args) == 2 || return
    name = indexed(last(site.rhs.args), idx)
    name isa Symbol && get(scope.writes, name, 0) == 1 || return
    j = previous_statement(stmts, i)
    j === nothing && return
    pred = stmts[j]
    expr = if pred isa TrackedQuantity && pred.name === name
        pred.expr
    elseif isexpr(pred, :(=), 2) && first(pred.args) === name
        last(pred.args)
    else
        return
    end
    isexpr(expr, :call, 3) && first(expr.args) === :.+ || return
    _, μ, e = expr.args
    haskey(scope.samples, e) || ((μ, e) = (e, μ))
    n = length(y)
    effects = free_site(scope, output, e, j, (WD.Normal, WD.Flat), (n,))
    effects === nothing && return
    σ = effect_scale(scope, stmts, effects, i, n)
    σ === nothing && return
    scale = findfirst(x -> x === scope.samples[σ], output)
    scale === nothing && return
    output[scale] isa Sample && output[scale].lhs === σ || return
    if scale > effects.i
        effects.D === WD.Flat && previous_statement(stmts, scale) == effects.i || return
        isexpr(scope.samples[σ].rhs, :call) || return
        all(a -> fixed(scope, a) isa Real, scope.samples[σ].rhs.args[2:end]) || return
    end
    design = formula_design(scope, μ, nothing, n)
    design === nothing && return
    X, slopes, intercept = design
    names = slopes.args[2:end]
    if intercept !== nothing
        pushfirst!(names, intercept)
        X = hcat(ones(n), X)
    end
    allunique(names) && all(isfinite, X) || return
    columns = map(a -> free_site(scope, output, a, effects.i, (WD.Uniform,), ()), names)
    any(isnothing, columns) && return
    y isa Vector && all(c -> isfinite(c) && c >= 0 && isinteger(c), y) || return
    k = Float64.(y) .+ 0.5
    data = (; noise=inv.(sqrt.(k)), anchor=log.(k))
    law = :($CountEffects($(effects.rhs), $n, $σ, $(syntax(μ)), $(QuoteNode(data))))
    mapped = WrenCore._with_rhs(effects.site, law)
    if scale < effects.i
        output[effects.i] = mapped
    else
        output[effects.i] = DeferredEffects()
        output[scale] = JointEffects(mapped, output[scale])
    end
    count_coefficients!(scope, output, X, k, columns)
end

# Reverse the design for QR. The triangular solve for each coefficient
# then needs only earlier sites. Linearize the bounded support transform
# at its midpoint for the metric, never for the actual parameter value.
function count_coefficients!(scope, output, X, k, columns)
    order = sortperm(columns; by=c->c.i)
    sites = columns[order]
    widths, centers = Float64[], Float64[]
    for c in sites
        args = c.rhs.args[2:end]
        length(args) == 2 || return
        a, b = map(v -> fixed(scope, v), args)
        a isa Real && b isa Real && b > a || return
        push!(widths, (Float64(b)-Float64(a))/4)
        push!(centers, (Float64(b)+Float64(a))/2)
    end
    R = resolved_qr!(sqrt.(k) .* X[:, reverse(order)] .* reverse(widths)')
    R === nothing && return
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
