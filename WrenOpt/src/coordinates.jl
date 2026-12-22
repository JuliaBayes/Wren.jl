# The original Normal still owns sampling and scoring in model space.
# Only its map to the sampler's vector changes. A shared scale contributes
# one log determinant per effect, even when the scale itself was sampled.
struct GroupNormal{D<:WD.Normal} <: WD.MultivariateDist
    prior::D
    n::Int
    lazy::Bool
end

# An indexed Normal uses the same change of variables, one scalar at a time.
# Its location may depend on the states restored at earlier sites.
struct Innovation{D<:WD.Normal} <: WD.UnivariateDist
    prior::D
end
Base.rand(rng::WrenCore.AbstractRNG, d::Innovation) = rand(rng, d.prior)
WrenCore.logdensityof(d::Innovation, x::Number) = logdensityof(d.prior, x)

original_law(d::GroupNormal) = WrenCore.iid(d.prior, d.n)
Base.size(d::GroupNormal) = (d.n,)
Base.rand(rng::WrenCore.AbstractRNG, d::GroupNormal) = rand(rng, original_law(d))
WrenCore.logdensityof(d::GroupNormal, x::AbstractVector) = logdensityof(original_law(d), x)
Plaice.vec_length(d::GroupNormal) = d.n
Plaice.unconstrained_vec_length(d::GroupNormal) = d.n
Plaice.optic_vec(d::GroupNormal) = Plaice.optic_vec(original_law(d))
Plaice.unconstrained_optic_vec(d::GroupNormal) = Plaice.optic_vec(d)

# A score only needs one effect at a time. Avoid allocating the restored
# vector and its adjoint. A caller collecting values gets the ordinary array.
@inline function score_only(accs)
    return !WD.within_compile() &&
           values(accs.nt) isa Tuple{Vararg{WrenCore.LogProbAccumulator,3}} &&
           use_reduction(accs)
end
struct Effects{T,D,Z} <: AbstractVector{T}
    prior::D
    z::Z
end
function Effects(d, z)
    T = promote_type(typeof(d.μ), typeof(d.σ), eltype(z))
    return Effects{T,typeof(d),typeof(z)}(d, z)
end
Base.size(x::Effects) = size(x.z)
Base.IndexStyle(::Type{<:Effects}) = IndexLinear()
@inline Base.getindex(x::Effects, i::Int) = x.prior.μ + x.prior.σ * x.z[i]

function affine_effect(scope, expr)
    isexpr(expr, :call, 3) && first(expr.args) === :.+ || return nothing
    _, shift, product = expr.args
    if parameter_shape(scope, shift) != ()
        shift, product = product, shift
    end
    isexpr(product, :call, 3) && first(product.args) === :.* || return nothing
    _, mult, name = product.args
    if parameter_shape(scope, mult) != ()
        mult, name = name, mult
    end
    parameter_shape(scope, shift) == () && parameter_shape(scope, mult) == () ||
        return nothing
    return (; name, mult, shift)
end

# After a grouped score replaces a gather, the only reader of a tracked
# vector can be the score itself. It now needs one element per group.
function effect_inputs(output)
    names = Set{Symbol}()
    for s in output
        term = s isa Rewrite ? s.reduced : s
        term isa AddLogLikelihood && isexpr(term.expr, :call) || continue
        args = term.expr.args
        first(args) in
        (group_normal_score, grouped_line_score, intercept_score, scaled_score) || continue
        for arg in args
            arg isa Symbol && push!(names, arg)
        end
    end
    return names
end

function lazy_effect(scope, stmt, inputs)
    a = stmt.name
    a in inputs &&
    stmt.always_evaluated &&
    scope.writes[a] == 1 &&
    get(scope.uses, a, 0) == 1 &&
    !haskey(scope.args, a) || return stmt
    parts = affine_effect(scope, stmt.expr)
    parts === nothing && return stmt
    (; name, mult, shift) = parts
    parameter_shape(scope, name) isa Tuple{Int} || return stmt
    rhs = :($Effects($(WD.Normal)($shift, $mult), $name))
    return WrenExpr(:(=), Any[a, rhs])
end

struct Standardize{D} <: Plaice.AbstractBijector
    dist::D
end
struct Restore{D} <: Plaice.AbstractBijector
    dist::D
end
Plaice.from_unconstrained_vec(d::GroupNormal) = Restore(d)
Plaice.to_unconstrained_vec(d::GroupNormal) = Standardize(d)
Plaice.from_unconstrained_vec(d::Innovation) = Restore(d)
Plaice.to_unconstrained_vec(d::Innovation) = Standardize(d)
Plaice.inverse(t::Standardize) = Restore(t.dist)
Plaice.inverse(t::Restore) = Standardize(t.dist)
function Plaice.with_logabsdet_jacobian(t::Standardize{<:Innovation}, x::Number)
    (; μ, σ) = t.dist.prior
    return [(x - μ) / σ], -log(σ)
end
function Plaice.with_logabsdet_jacobian(t::Restore{<:Innovation}, z::AbstractVector)
    (; μ, σ) = t.dist.prior
    return μ + σ * sum(z), log(σ)
end
function Plaice.with_logabsdet_jacobian(t::Standardize, x::AbstractVector)
    (; μ, σ) = t.dist.prior
    return (x .- μ) ./ σ, -length(x) * log(σ)
end
function Plaice.with_logabsdet_jacobian(t::Restore, z::AbstractVector)
    (; μ, σ) = t.dist.prior
    jac = length(z) * log(σ)
    t.dist.lazy && return Effects(t.dist.prior, z), jac
    x = μ .+ σ .* z
    # Wren passes a view of the vector to the model body.
    return z isa SubArray ? view(x, 1:length(x)) : x, jac
end

# Wren already has z and the forward log Jacobian -n*log(σ). Reusing them
# avoids subtracting μ from μ + σ*z and dividing by σ a second time.
# The prior accumulator contains the density in the original coordinates.
@inline function WrenCore.accumulate_assume!!(
    acc::WrenCore.LogPriorAccumulator,
    value,
    tval::WrenCore.TransformedValue{<:AbstractVector,WrenCore.AsUnconstrainedVec},
    vn,
    d::Union{GroupNormal,Innovation},
    logjac,
    template,
    name::Val,
)
    z = WrenCore.get_internal_value(tval)
    if d isa Innovation
        # Sum the length-one slice without device indexing. The restored
        # value can have a wider type than the input vector.
        unit = WD.Normal(zero(value), one(value))
        return WrenCore.acclogp(acc, logjac + logdensityof(unit, sum(z)))
    end
    ss = eltype(z) <: Integer ? sum(x -> abs2(float(x)), z) : sum(abs2, z)
    return WrenCore.acclogp(acc, logjac - (ss + d.n * oftype(ss, WD.log2π)) / 2)
end

# The variance of the group estimates includes their sampling noise.
# Prefer centered effects when the estimated between-group variance
# (observed variance minus mean noise) exceeds that same noise.
function prefer_centered!(scope, name, rows, noise, estimate, weight)
    positive_scale(noise) && length(rows) > 1 || return
    name isa Symbol && get(scope.uses, name, 0) == 2 || return
    parameter_shape(scope, name) == (length(rows),) || return
    center = mean(estimate, rows)
    spread = sum(s -> abs2(estimate(s) - center), rows) / (length(rows) - 1)
    if isfinite(spread) && spread > 2 * noise * mean(weight, rows)
        push!(scope.centered, name)
    end
end

# Select a vector of effects with a common, sampled positive scale. A vector
# of standard Normal innovations already has the desired coordinates.
function noncenter(scope, stmt)
    site = stmt isa IID ? stmt.tilde : stmt
    site isa Sample || return stmt
    site.lhs isa Symbol && !haskey(scope.conditioned, site.lhs) || return stmt
    site.lhs in scope.centered && return stmt
    haskey(scope.args, site.lhs) && return stmt
    get(scope.writes, site.lhs, 0) == 1 || return stmt
    info = site_call(scope, stmt)
    info === nothing && return stmt
    (; D, rhs, shape) = info
    D === WD.Normal && shape isa Tuple{Int} && only(shape) > 0 && length(rhs.args) == 3 ||
        return stmt
    σ = last(rhs.args)
    sampled_scale(scope, σ) || return stmt
    return WrenCore._with_rhs(site, :($GroupNormal($rhs, $(only(shape)))))
end

function sampled_scale(scope, σ)
    σ isa Symbol && haskey(scope.samples, σ) && !haskey(scope.conditioned, σ) ||
        return false
    parameter_shape(scope, σ) == () || return false
    scale = site_call(scope, scope.samples[σ])
    scale === nothing && return false
    if scale.D === WD.Uniform
        args = scale.rhs.args
        if length(args) > 1
            lower = fixed(scope, args[2])
            lower isa Real && lower >= 0 || return false
        end
    elseif !(scale.D <: WD.PositiveUnivariateDist)
        return false
    end
    return true
end
