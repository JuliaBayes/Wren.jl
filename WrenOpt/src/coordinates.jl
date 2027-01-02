# The original Normal still owns sampling and scoring in model space.
# Only its map to the sampler's vector changes. A shared scale contributes
# one log determinant per effect, even when the scale itself was sampled.
struct GroupNormal{D<:WD.Normal,C} <: WD.MultivariateDist
    prior::D
    n::Int
    lazy::Bool
    conditional::C
end
GroupNormal(d, n, lazy) = GroupNormal(d, n, lazy, nothing)

# Combine the shared error with the group prior once per proposal.
# For a balanced design this gives the exact conditional coordinates.
function GroupNormal(d, n, σ, fit, lazy)
    s = σ * fit.scale
    r = hypot(d.σ, s)
    u, v = d.σ / r, s / r
    width = ifelse(d.σ <= s, d.σ * v, s * u)
    return GroupNormal(d, n, lazy, (; r, u, v, width, fit.y))
end

# An indexed Normal uses the same change of variables, one scalar at a time.
# Its location may depend on the states restored at earlier sites.
struct Innovation{D<:WD.Normal} <: WD.UnivariateDist
    prior::D
end
Base.rand(rng::WrenCore.AbstractRNG, d::Innovation) = rand(rng, d.prior)
WrenCore.logdensityof(d::Innovation, x::Number) = logdensityof(d.prior, x)

# The orthogonal basis is fixed. Conditional widths can depend on the noise.
struct RotatedNormal{D,M} <: WD.MultivariateDist
    prior::D
    n::Int
    map::M
end
struct WhitenedSlopes{D,M,A} <: WD.MultivariateDist
    prior::D
    n::Int
    map::M
    intercept::A
end

struct CountEffects{D,T,M,A} <: WD.MultivariateDist
    prior::D
    n::Int
    σ::T
    mean::M
    data::A
end

const VectorBlock = Union{GroupNormal,RotatedNormal,WhitenedSlopes,CountEffects}

original_law(d::VectorBlock) = WrenCore.iid(d.prior, d.n)
Base.size(d::VectorBlock) = (d.n,)
Base.rand(rng::WrenCore.AbstractRNG, d::VectorBlock) = rand(rng, original_law(d))
WrenCore.logdensityof(d::VectorBlock, x::AbstractVector) = logdensityof(original_law(d), x)
Plaice.vec_length(d::VectorBlock) = d.n
Plaice.unconstrained_vec_length(d::VectorBlock) = d.n
Plaice.optic_vec(d::VectorBlock) = Plaice.optic_vec(original_law(d))
Plaice.unconstrained_optic_vec(d::GroupNormal) = Plaice.optic_vec(d)
Plaice.unconstrained_optic_vec(d::Union{RotatedNormal,WhitenedSlopes,CountEffects}) =
    fill(nothing, d.n)

# A score only needs one effect at a time. Avoid allocating the restored
# vector and its adjoint. A caller collecting values gets the ordinary array.
@inline function score_only(accs)
    return !WD.within_compile() &&
           values(accs.nt) isa Tuple{Vararg{WrenCore.LogProbAccumulator,3}} &&
           use_reduction(accs)
end
struct Effects{T,B} <: AbstractVector{T}
    values::B
end
function Effects(expr::Base.Broadcast.Broadcasted)
    values = Base.Broadcast.instantiate(expr)
    T = Base.promote_op(getindex, typeof(values), Int)
    # Materialization can narrow an abstract element type from the actual draws.
    isconcretetype(T) || return Base.materialize(values)
    return Effects{T,typeof(values)}(values)
end
# Apply the affine map per element. Broadcasting * and + separately on a
# range can round the endpoints before interpolation.
Effects(d, z) = Effects(Base.broadcasted(x -> d.μ + d.σ * x, z))
Base.size(x::Effects) = size(x.values)
Base.IndexStyle(::Type{<:Effects}) = IndexLinear()
@inline Base.getindex(x::Effects, i::Int) = x.values[i]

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

# Only the native sampler score substitutes this law. Simulation,
# callbacks and device traces see Wren's original iid distribution.
struct ScoredIID{D,S}
    prior::D
    dims::S
end
original_law(d::ScoredIID) = WrenCore.iid(d.prior, d.dims)
Plaice.from_unconstrained_vec(d::ScoredIID) = Plaice.from_unconstrained_vec(original_law(d))
Plaice.from_vec(d::ScoredIID) = Plaice.from_vec(original_law(d))
function WrenCore.logdensityof(d::ScoredIID, x)
    if x isa StridedArray{Float64} &&
       !Base.has_offset_axes(x) &&
       size(x)==size(original_law(d)) &&
       length(x)>=32
        if d.prior isa WD.Normal
            # Only a fixed standard Normal reaches this branch. A sampled
            # mean of zero or scale of one still has a nonzero derivative.
            return length(x)*logdensityof(d.prior, 0.0) - dot(x, x)/2
        end
        student_range(d.prior, extrema(x)) && return student_score(d.prior, x)
    end
    return logdensityof(original_law(d), x)
end

# Restore the simplexes in one matrix. The general product transform
# builds a separate vector for each simplex and then stacks the results.
struct SimplexColumns{D,S,C}
    prior::D
    dims::S
    constant::C
end
original_law(d::SimplexColumns) = WrenCore.iid(d.prior, d.dims)
function WrenCore.logdensityof(d::SimplexColumns, x)
    d.constant === nothing && return logdensityof(original_law(d), x)
    draws = reshape(x, size(x, 1), :)
    all(col -> WD.insupport(d.prior, col), eachcol(draws)) || return -Inf
    return d.constant
end
Plaice.from_vec(d::SimplexColumns) = Plaice.from_vec(original_law(d))
Plaice.from_unconstrained_vec(d::SimplexColumns) = Restore(d)
Plaice.inverse(t::Restore{<:SimplexColumns}) =
    Plaice.to_unconstrained_vec(original_law(t.dist))
# Plaice's stick-breaking Jacobian clips each factor at machine
# epsilon. Four sticks contribute at most twelve such factors, so the
# product stays above 2^-624 even if the remaining mass rounds to zero.
@inline function stick_factor(s, x)
    e=eps(Float64)
    remaining=max(1.0-s, e)
    u=x/remaining
    return s+x, (max(u, e)*max(1.0-u, e))*remaining
end
function simplex_logjac(X)
    n=size(X, 1)-1
    stop=n-mod(n, 4)
    jac=0.0
    @inbounds for j in axes(X, 2)
        s=0.0
        value=0.0
        for i in 1:4:stop
            s, a=stick_factor(s, X[i, j])
            s, b=stick_factor(s, X[i+1, j])
            s, c=stick_factor(s, X[i+2, j])
            s, d=stick_factor(s, X[i+3, j])
            value+=log((a*b)*(c*d))
        end
        for i in (stop+1):n
            s, a=stick_factor(s, X[i, j])
            value+=log(a)
        end
        jac+=value
    end
    return jac
end

# At a stick with r entries left after it, let p=logistic(z-log(r)).
# Its contribution is log(p)+r*log(1-p). Form both fractions from
# exp(-abs(t)) so a tiny remaining mass survives even when p rounds to 1.
function simplex_columns(Z)
    k=size(Z, 1)+1
    X=similar(Z, k, size(Z, 2))
    centers=log.(Float64.((k-1):-1:1))
    jac=0.0
    @inbounds for j in axes(Z, 2)
        rest=1.0
        for i in axes(Z, 1)
            t=Z[i, j]-centers[i]
            e=exp(ifelse(t>=0, -t, t))
            a=inv(1+e)
            b=a*e
            X[i, j]=rest*ifelse(t>=0, a, b)
            rest*=ifelse(t>=0, b, a)
            r=k-i
            jac+=ifelse(t>=0, -r*t, t)-(r+1)*log1p(e)
        end
        X[k, j]=rest
    end
    return X, jac
end

function Plaice.with_logabsdet_jacobian(t::Restore{<:SimplexColumns}, z::AbstractVector)
    d = t.dist
    law=original_law(d)
    shape = size(law)
    f = Plaice.from_unconstrained_vec(d.prior)
    if eltype(z)!==Float64 ||
       WD.within_compile() ||
       first(shape)<2 ||
       f!==Plaice.inverse(Plaice.SimplexBijector())
        return Plaice.with_logabsdet_jacobian(Plaice.from_unconstrained_vec(law), z)
    end
    Z=reshape(z, first(shape)-1, prod(Base.tail(shape)))
    # Plaice 0.1.8 switched from clipped to centered logit Jacobians.
    # From 0.1.9 the single-simplex transform accepts only vectors.
    @static if pkgversion(Plaice)>=v"0.1.8"
        x, jac=simplex_columns(Z)
    else
        x=f(Z)
        # Near a depleted stick, reverse derivatives cancel at the
        # scale of the reciprocal remainder. Preserve Plaice's order.
        if all(r->r>=sqrt(eps(Float64)), view(x, lastindex(x, 1), :))
            return reshape(x, shape), simplex_logjac(x)
        end
        x, jac=Plaice.with_logabsdet_jacobian(f, Z)
    end
    return reshape(x, shape), jac
end

Plaice.from_unconstrained_vec(d::VectorBlock) = Restore(d)
Plaice.to_unconstrained_vec(d::VectorBlock) = Standardize(d)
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
function conditional_rotation(prior, s, σ, intercept)
    terms = !WD.within_compile() && s.width !== nothing ? small_rotation(s, s.width) : s
    scaled = prior.σ .* terms.d
    sd = hypot.(scaled, σ)
    width = prior.σ .* (σ ./ sd)
    center = @. prior.σ * (scaled / sd) * ((terms.loc - terms.offset*intercept) / sd)
    return (; terms.V, center, width, jac=sum(log, width))
end
function small_rotation(s, ::Val{P}) where {P}
    return (;
        V=SMatrix{P,P}(s.V),
        d=SVector{P}(s.d),
        loc=SVector{P}(s.loc),
        offset=SVector{P}(s.offset),
    )
end
function Plaice.with_logabsdet_jacobian(t::Standardize{<:RotatedNormal}, x::AbstractVector)
    (; prior, map) = t.dist
    v = transpose(map.V) * (hasproperty(map, :center) ? x .- prior.μ : x)
    hasproperty(map, :center) && (v = v .- map.center)
    return v ./ map.width, -map.jac
end
function Plaice.with_logabsdet_jacobian(t::Restore{<:RotatedNormal}, z::AbstractVector)
    (; prior, map) = t.dist
    if map.width isa SVector
        x = map.V * (map.center .+ map.width .* SVector{length(map.width)}(z))
        return restored_vector(z, collect(x .+ prior.μ)), map.jac
    end
    u = hasproperty(map, :center) ? map.center .+ map.width .* z : map.width .* z
    b = map.V * u
    hasproperty(map, :center) && (b = b .+ prior.μ)
    return restored_vector(z, b), map.jac
end

function restored_vector(z, b)
    # Multiply in the design's precision before restoring the public type.
    eltype(z) === eltype(b) || (b = restore_precision.(z, b))
    return z isa SubArray ? view(b, 1:length(b)) : b
end

# Fuse the conditional centers into the forward or inverse broadcast.
function group_map(d::GroupNormal)
    (; μ, σ) = d.prior
    d.conditional === nothing && return μ, σ
    (; u, v, width, y) = d.conditional
    center(x) = ifelse(u <= v, μ + abs2(u) * (x - μ), x - abs2(v) * (x - μ))
    return Base.broadcasted(center, y), width
end
function Plaice.with_logabsdet_jacobian(t::Standardize, x::AbstractVector)
    μ, σ = group_map(t.dist)
    return (x .- μ) ./ σ, -length(x) * log(σ)
end
# The estimates use Float64, even for Float32 vectors. Preserve the draw
# type without stripping derivatives supplied by a different latent source.
restore_precision(z::AbstractFloat, x::AbstractFloat) = oftype(z, x)
restore_precision(z, x) = x
@inline function Plaice.with_logabsdet_jacobian(t::Restore, z::AbstractVector)
    μ, σ = group_map(t.dist)
    jac = length(z) * log(σ)
    if t.dist.conditional === nothing
        t.dist.lazy && return Effects(t.dist.prior, z), jac
        x = μ .+ σ .* z
    else
        values = Base.broadcasted(+, μ, Base.broadcasted(*, σ, z))
        expr = Base.broadcasted(restore_precision, z, values)
        t.dist.lazy && return Effects(expr), jac
        x = Base.materialize(expr)
    end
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
    elseif d.conditional !== nothing
        # Form (a - μ) / τ directly. Subtracting μ after rounding a
        # loses the prior penalty when τ is small compared with μ.
        (; μ, σ) = d.prior
        (; r, u, v, y) = d.conditional
        residual(x, t) = abs2(u * ((x - μ) / r) + v * t)
        ss = if WD.within_compile()
            sum(residual.(y, z))
        else
            sum(i -> residual(y[i], z[i]), eachindex(y, z))
        end
        return WrenCore.acclogp(acc, -d.n * log(σ) - (ss + d.n * oftype(ss, WD.log2π)) / 2)
    end
    ss = eltype(z) <: Integer ? sum(x -> abs2(float(x)), z) : sum(abs2, z)
    return WrenCore.acclogp(acc, logjac - (ss + d.n * oftype(ss, WD.log2π)) / 2)
end

# Prefer centered effects when the observed between-group variance
# exceeds twice the mean sampling variance. Use a shared scale
# when the groups have similar standard errors.
function plan_group!(scope, name, rows, σ, noise, base, estimate, weight; means=false)
    length(rows) > 1 && name isa Symbol && get(scope.uses, name, 0) == 2 || return
    parameter_shape(scope, name) == (length(rows),) || return
    positive_scale(noise) || return
    center = mean(estimate, rows)
    spread = sum(s -> abs2(estimate(s) - center), rows) / (length(rows) - 1)
    centered = isfinite(spread) && spread > 2 * noise * mean(weight, rows)
    fit = nothing
    lo, hi = extrema(weight, rows)
    # A centered mean already has a cheap score. Avoid restoring it
    # for every proposal when the data dominate its prior.
    if !(means && centered) && positive_scale(lo) && hi / lo <= 4
        y = [base + estimate(s) for s in rows]
        # The geometric midpoint keeps each conditional variance within a
        # factor of two. Only the coordinate map uses this common error.
        scale = lo == hi ? sqrt(lo) : sqrt(sqrt(lo) * sqrt(hi))
        # A draw must resolve changes on the smallest noise scale even
        # when the caller supplies a Float32 vector.
        se = sqrt(noise) * sqrt(lo)
        all(x -> eps(Float32(x)) < se, y) && (fit = (; y, scale))
    end
    scope.groups[name] = (; centered, σ, fit)
end

function available_noise(scope, scale, stmts, i)
    width = fixed(scope, scale)
    positive_scale(width) && return QuoteNode(width)
    sampled_scale(scope, scale) || return nothing
    earlier = any(s -> s === scope.samples[scale], view(stmts, 1:(i-1)))
    return earlier ? scale : nothing
end

function standard_normal(scope, rhs)
    length(rhs.args) <= 3 || return false
    for i in 2:length(rhs.args)
        x = fixed(scope, rhs.args[i])
        x isa DataNumber && x == i-2 || return false
    end
    return true
end

function latent_coordinates(scope, stmts, i)
    stmt = stmts[i]
    site = stmt isa IID ? stmt.tilde : stmt
    site isa Sample || return stmt
    scope.aggressive ||
        stmt isa IID ||
        calls(scope, site.rhs, WrenCore.iid, 2) ||
        return stmt
    site.lhs isa Symbol && !haskey(scope.conditioned, site.lhs) || return stmt
    haskey(scope.args, site.lhs) && return stmt
    get(scope.writes, site.lhs, 0) == 1 || return stmt
    info = site_call(scope, stmt)
    info === nothing && return stmt
    (; D, rhs, shape) = info
    if info.dims!==nothing && all(>(0), shape) && prod(shape)>=32
        unit =
            D === WD.Normal &&
            (scope.groups === nothing || !haskey(scope.groups, site.lhs)) &&
            standard_normal(scope, rhs)
        if unit || D <: StudentLaw
            law=:($ScoredIID($rhs, $(syntax(info.dims))))
            return WrenCore._with_rhs(site, law)
        end
    end
    if D === WD.Dirichlet
        length(rhs.args) == 2 &&
        info.dims !== nothing &&
        all(>(0), shape) &&
        prod(shape) > 1 || return stmt
        # A sampled concentration can equal one and still have a nonzero
        # derivative. Only a fixed uniform prior has a constant log density.
        α = last(rhs.args)
        constant = if calls(scope, α, ones, 1)
            k = dimensions(scope, last(α.args))
            k isa Int && k > 1 ? prod(shape) * WD.loggamma(Float64(k)) : nothing
        end
        law = :($SimplexColumns($rhs, $(syntax(info.dims)), $(QuoteNode(constant))))
        return WrenCore._with_rhs(site, law)
    end
    # Select a vector of effects with a common, sampled positive scale.
    scope.aggressive || return stmt
    D === WD.Normal && shape isa Tuple{Int} && only(shape) > 0 || return stmt
    plan = get(scope.groups, site.lhs, nothing)
    if plan !== nothing && hasproperty(plan, :rotation)
        map = regression_map(scope, plan, info, stmts, i)
        map === nothing && return stmt
        law = :($RotatedNormal($rhs, $(only(shape)), $map))
        return WrenCore._with_rhs(site, law)
    end
    length(rhs.args) == 3 || return stmt
    σ = last(rhs.args)
    sampled_scale(scope, σ) || return stmt
    if plan !== nothing
        μ = rhs.args[2]
        # A triangular map can only depend on earlier draws. Fixed means
        # have no coupling to a population mean to remove.
        if plan.fit !== nothing &&
           haskey(scope.samples, μ) &&
           !haskey(scope.conditioned, μ) &&
           parameter_shape(scope, μ) == ()
            noise = available_noise(scope, plan.σ, stmts, i)
            if noise !== nothing
                law = :($GroupNormal($rhs, $(only(shape)), $noise, $(QuoteNode(plan.fit))))
                return WrenCore._with_rhs(site, law)
            end
        end
        plan.centered && return stmt
    end
    return WrenCore._with_rhs(site, :($GroupNormal($rhs, $(only(shape)))))
end

function sampled_scale(scope, σ)
    σ isa Symbol && haskey(scope.samples, σ) && !haskey(scope.conditioned, σ) ||
        return false
    parameter_shape(scope, σ) == () || return false
    scale = site_call(scope, scope.samples[σ]; inference=true)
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
