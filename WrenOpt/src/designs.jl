# Collect the columns of a linear predictor by coefficient site. Scaling
# rows and columns of the same matrix need not double its width. For
# example, t .* (A*d) - A*(c .* d) has design A .* (t .- c').
function diagonal_prior(scope, prior)
    prior.D === WD.MvNormalScale && prior.shape == () || return nothing
    args = prior.rhs.args
    length(args) == 3 && calls(scope, args[3], Diagonal, 1) || return nothing
    σ = fixed(scope, last(args[3].args))
    σ isa Vector{Float64} && all(positive_scale, σ) || return nothing
    μ = fixed(scope, args[2])
    if calls(scope, args[2], zeros, 1) && dimensions(scope, last(args[2].args)) == length(σ)
        μ = zeros(length(σ))
    end
    μ isa Vector{Float64} && length(μ) == length(σ) && all(isfinite, μ) || return nothing
    return (; μ, σ)
end

small_design(x, scale=1) = maximum(abs, x)*scale < inv(sqrt(eps(Float64)))

function design_weight(scope, x, n)
    neg = calls(scope, x, -, 1)
    w = fixed(scope, neg ? last(x.args) : x)
    if w isa Vector{Int} && all(v -> v == 0 || v == 1, w)
        w = Float64.(w)
    end
    w isa Vector{Float64} && length(w) == n || return nothing
    small_design(w) || return nothing
    return neg ? -w : w
end

function weighted_product(scope, x, n)
    calls(scope, x, *, 2) || return nothing
    X = fixed(scope, x.args[2])
    X isa Matrix{Float64} && size(X, 1) == n || return nothing
    p = size(X, 2)
    0 < 2p < n || return nothing
    b = last(x.args)
    w = 1.0
    if isexpr(b, :call, 3) && first(b.args) === :.*
        _, left, right = b.args
        w = design_weight(scope, right, p)
        b = left
        if w === nothing
            w = design_weight(scope, left, p)
            w === nothing && return nothing
            b = right
        end
    end
    b isa Symbol &&
    haskey(scope.samples, b) &&
    !haskey(scope.conditioned, b) &&
    parameter_shape(scope, b) == (p,) || return nothing
    # Check before summing columns. Opposite large products can cancel.
    bound = p*maximum(abs, X)*max(1.0, maximum(abs, w))
    bound < inv(sqrt(eps(Float64))) || return nothing
    return (; X, b, w, bound)
end

function design_terms!(blocks, bounds, scope, x, n, rows=1.0)
    if x isa Symbol
        haskey(scope.samples, x) &&
        !haskey(scope.conditioned, x) &&
        parameter_shape(scope, x) == () || return false
        bounds[x] = get(bounds, x, 0.0) + maximum(abs, rows)
        col = get!(() -> zeros(n, 1), blocks, x)
        col .+= rows
        return true
    end
    isexpr(x, :call, 3) || return false
    op, a, b = x.args
    if op in (:.+, :.-)
        # A sum of two scalars can overflow before promotion by the design.
        a isa Symbol && b isa Symbol && return false
        return design_terms!(blocks, bounds, scope, a, n, rows) &&
               design_terms!(blocks, bounds, scope, b, n, op === :.- ? -rows : rows)
    elseif op === :.*
        w = design_weight(scope, b, n)
        if w === nothing
            a, b = b, a
            w = design_weight(scope, b, n)
        end
        if w !== nothing
            scaled = rows .* w
            small_design(scaled) || return false
            return design_terms!(blocks, bounds, scope, a, n, scaled)
        end
        # A fixed mask can switch off a multiplicative term. Still account
        # for the coefficient in the guard, including zero times infinity.
        for (lhs, rhs) in ((a, b), (b, a))
            isexpr(rhs, :call, 3) &&
            first(rhs.args) === :.+ &&
            fixed(scope, rhs.args[2]) == 1 || continue
            product = weighted_product(scope, last(rhs.args), n)
            product === nothing && continue
            all(iszero, product.w) || return false
            get!(() -> zeros(size(product.X)), blocks, product.b)
            return design_terms!(blocks, bounds, scope, lhs, n, rows)
        end
        return false
    end
    product = weighted_product(scope, x, n)
    product === nothing && return false
    (; X, w) = product
    bounds[product.b] =
        get(bounds, product.b, 0.0) + product.bound * max(1.0, maximum(abs, rows))
    block = get!(() -> zeros(size(X)), blocks, product.b)
    block .+= rows .* X .* transpose(w)
    return true
end

function block_design(scope, expr, y)
    y isa Vector{Float64} && isexpr(expr, :call, 3) || return nothing
    binding(scope, :+) === (+) &&
    binding(scope, :-) === (-) &&
    binding(scope, :*) === (*) || return nothing
    n = length(y)
    n > 6 || return nothing
    blocks = Dict{Symbol,Matrix{Float64}}()
    bounds = Dict{Symbol,Float64}()
    design_terms!(blocks, bounds, scope, expr, n) && length(blocks) > 1 || return nothing
    names = collect(keys(blocks))
    any(b -> parameter_shape(scope, b) != (), names) || return nothing
    p = sum(b -> size(blocks[b], 2), names)
    n > 2*(p+1) || return nothing
    # Prefer the source arithmetic when large offsets can hide a residual.
    bound = maximum(values(bounds); init=1.0)
    small_design(y) && small_design(bound) || return nothing
    return (; blocks, names, bound)
end

function block_regression(scope, expr, y, σ, stmts, first_use)
    design = block_design(scope, expr, y)
    design === nothing && return nothing
    (; blocks, names) = design
    # Every producer must be able to check the same guard as the observation.
    all(b -> any(i -> stmts[i] === scope.samples[b], 1:(first_use-1)), names) ||
        return nothing
    R = qr!(hcat((blocks[b] for b in names)..., y)).R
    guards = [
        :($safe_coefficient($b, $(QuoteNode(parameter_shape(scope, b))), $(design.bound))) for b in names
    ]
    guard = reduce((a, b) -> :($a && $b), guards)
    value = :($block_score($(QuoteNode(R)), $(length(y)), $σ, $(names...)))
    return (; value, guard)
end

safe_coefficient(x, shape, bound) =
    size(x) == shape && (WD.within_compile() || (wide_slope(x) && small_design(x, bound)))

function augmented_slopes(xs...)
    if WD.within_compile()
        return vcat(map(x -> x isa Number ? fill(x, 1) : x, xs)..., [-1.0])
    end
    v = Vector{promote_type(Float64, map(eltype, xs)...)}(
        undef,
        1+sum(map(length, xs); init=0),
    )
    foldl(xs; init=1) do i, x
        if x isa Number
            v[i] = x
        else
            copyto!(v, i, x, 1, length(x))
        end
        i+length(x)
    end
    v[end] = -1
    return v
end

function block_score(R, n, σ, xs...)
    residual = R * augmented_slopes(xs...)
    return n*group_normalizer(σ) - sum(x -> abs2(x/σ), residual)/2
end
