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
