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
    if x isa Symbol || isexpr(x, :ref, 2)
        name, j = x isa Symbol ? (x, 1) : x.args
        name isa Symbol &&
        j isa Int &&
        haskey(scope.samples, name) &&
        !haskey(scope.conditioned, name) || return false
        dims = parameter_shape(scope, name)
        if x isa Symbol
            dims == () || return false
            p = 1
        else
            dims isa Tuple{Int} && 1 <= j <= only(dims) < n || return false
            # One indexed read of a large latent vector must not allocate
            # a dense column for every element of that vector.
            p = only(dims)
            p <= get(scope.uses, name, 0) || return false
        end
        bounds[name] = get(bounds, name, 0.0) + maximum(abs, rows)
        X = get!(() -> zeros(n, p), blocks, name)
        X[:, j] .+= rows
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

function design_blocks(scope, expr, n)
    binding(scope, :+) === (+) &&
    binding(scope, :-) === (-) &&
    binding(scope, :*) === (*) || return nothing
    blocks = Dict{Symbol,Matrix{Float64}}()
    bounds = Dict{Symbol,Float64}()
    design_terms!(blocks, bounds, scope, expr, n) || return nothing
    bound = maximum(values(bounds); init=1.0)
    small_design(bound) || return nothing
    return (; blocks, bound)
end

function block_design(scope, expr, y)
    y isa Vector{Float64} && isexpr(expr, :call, 3) || return nothing
    n = length(y)
    n > 6 || return nothing
    design = design_blocks(scope, expr, n)
    design !== nothing && length(design.blocks) > 1 || return nothing
    (; blocks, bound) = design
    names = collect(keys(blocks))
    any(b -> parameter_shape(scope, b) != (), names) || return nothing
    p = sum(b -> size(blocks[b], 2), names)
    n > 2*(p+1) || return nothing
    # Prefer the source arithmetic when large offsets can hide a residual.
    small_design(y) || return nothing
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

# Write the coefficients to be integrated as μ + τ .* z. QR removes
# directions orthogonal to the joint design. The SVD of the first block
# then gives independent unit Normal coordinates, even at deficient rank.
function mixed_design(design, take, keep, μ, τ, y)
    small_design(μ, design.bound) && small_design(τ, design.bound) || return nothing
    G = hcat((design.blocks[b] for b in take)...)
    r = y - G*μ
    G .*= transpose(τ)
    small_design(r) && small_design(G) || return nothing
    R = qr!(hcat(G, (design.blocks[b] for b in keep)..., r)).R
    all(isfinite, R) || return nothing
    p = length(μ)
    U, d, V = svd(R[1:p, 1:p])
    B = transpose(U)*R[1:p, (p+1):end]
    tail = R[(p+1):end, (p+1):end]
    return (; score=(; d, B, tail, n=length(y)), V)
end

function mixed_evidence(s, σ, xs...)
    # With no live slopes the only column is the projected response.
    # Its sign drops out of both squared norms.
    z, residual = if isempty(xs)
        s.B, s.tail
    else
        v = augmented_slopes(xs...)
        s.B*v, s.tail*v
    end
    total = s.n*WD.log2π + 2*(s.n-length(s.d))*log(σ) + sum(x -> abs2(x/σ), residual)
    function term(x, d)
        sd = hypot(d, σ)
        return 2log(sd) + abs2(x/sd)
    end
    WD.within_compile() && return -(total+sum(term.(z, s.d)))/2
    for i in eachindex(z)
        total += term(z[i], s.d[i])
    end
    return -total/2
end

# The remaining slopes see the projected design in mixed_evidence.
# Estimate a fixed noise scale from its residual column. This sets the
# QR basis only. The likelihood still uses the sampled noise and the
# prior still scores the original coefficients.
function marginal_coordinates!(scope, output, i, expr)
    length(expr.args)==4 || return
    _, data, σ, β=expr.args
    (; d, B, tail, n)=data.value
    p=size(tail, 2)-1
    p>1 && n>length(d)+p+1 || return
    slopes=free_site(scope, output, β, i, (WD.Normal, WD.Laplace), (p,))
    slopes===nothing && return
    prior=prior_law(scope, slopes)
    prior isa Union{WD.Normal,WD.Laplace} || return
    # Away from zero a Laplace penalty has no curvature. Use a wider
    # reference (two prior SDs) to avoid shrinking informed directions.
    sd=prior isa WD.Normal ? prior.σ : 2sqrt(2.0)*prior.b
    positive_scale(sd) || return
    scale=if σ isa Symbol
        residual=abs(tail[end, end])
        residual>n*eps()*hypot(norm(view(B, :, p+1)), norm(view(tail, :, p+1))) || return
        residual/sqrt(n-length(d)-p-1)
    else
        σ
    end
    positive_scale(scale) || return
    X=vcat(
        B[:, 1:p] ./ hypot.(d, scale),
        tail[:, 1:p] ./ scale,
        Matrix{Float64}(I, p, p) ./ sd,
    )
    R=resolved_qr!(X)
    R===nothing && return
    correlated_columns(R) || return
    map=(; R, B=Matrix(inv(UpperTriangular(R))), jac=-sum(log∘abs, diag(R)))
    all(isfinite, map.B) && isfinite(map.jac) || return
    law=:($WhitenedSlopes($(slopes.rhs), $p, $(QuoteNode(map)), $(nothing)))
    output[slopes.i]=WrenCore._with_rhs(slopes.site, law)
end

struct RegressionConditional{M,B}
    model::M
    blocks::B
end

function restore(original, conditional::RegressionConditional, rng, values)
    return WrenCore.parameters(
        original,
        regression_draw(original, conditional, rng, values),
    )
end

function regression_draw(original, conditional, rng, values)
    if conditional.model !== nothing
        values = restore(original, conditional.model, rng, values)
    end
    for block in conditional.blocks
        values = restore_block(block, rng, values)
    end
    return values
end

retained_value(values, x) = x isa Symbol ? values[WrenCore.VarName{x}()] : x

function restore_block(block, rng, values)
    σ = retained_value(values, block.σ)
    xs = map(b -> retained_value(values, b), block.keep)
    # The last augmented coefficient is -1, so the data residual is -B*v.
    z = block.score.B*augmented_slopes(xs...)
    draws = NamedTuple{block.take}(conditional_coefficients(block, rng, σ, z))
    return merge(values, WrenCore.VarNamedTuple(; draws...))
end

function conditional_coefficients(block, rng, σ, z)
    (; score, V, μ, τ, indices) = block
    sd = hypot.(score.d, σ)
    draw = (σ ./ sd) .* randn(rng, length(z)) .- (score.d ./ sd) .* (z ./ sd)
    x = μ .+ τ .* (V*draw)
    return map(j -> x[j], indices)
end

function regression_block!(graph, i, obs, names, retained, blocks, eliminated)
    (; scope, stmts, priors) = graph
    (; D, args, idx, y) = obs
    D === WD.Normal && idx !== nothing && length(args) in (1, 2) || return false
    σ = length(args) == 1 ? 1.0 : args[2]
    σ === idx && return false
    if !sampled_scale(scope, σ)
        σ = fixed(scope, σ)
        positive_scale(σ) || return false
    end
    alias = indexed(first(args), idx)
    alias isa Symbol || return false
    haskey(graph.definitions, alias) || return false
    used = Int[]
    expr = expand_inputs(alias, graph.definitions, stmts, used, i)
    design = block_design(scope, expr, y)
    design === nothing && return false
    σ in design.names && return false
    # Retain every non-Gaussian coefficient, and any coefficient with
    # another consumer. The remaining columns form one joint conditional.
    take, keep = Symbol[], Symbol[]
    μ, τ = Float64[], Float64[]
    indices = Union{Int,UnitRange{Int}}[]
    all(b -> haskey(priors, b), design.names) || return false
    first_use = minimum(used)
    for b in sort!(design.names; by=b -> priors[b].i)
        prior = priors[b]
        prior.i < first_use && !(b in eliminated) || return false
        law =
            if (isempty(names) || b in names) && issubset(uses_of(graph, b, prior.i), used)
                prior.D === WD.Normal ? prior_law(scope, prior) :
                diagonal_prior(scope, prior)
            end
        if law isa WD.Normal || law isa NamedTuple
            start = length(μ)+1
            width = size(design.blocks[b], 2)
            if law isa WD.Normal
                append!(μ, fill(law.μ, width))
                append!(τ, fill(law.σ, width))
            else
                append!(μ, law.μ)
                append!(τ, law.σ)
            end
            push!(indices, parameter_shape(scope, b) == () ? start : (start:length(μ)))
            push!(take, b)
        else
            push!(keep, b)
        end
    end
    isempty(take) && return false
    fit = mixed_design(design, take, keep, μ, τ, y)
    fit === nothing && return false
    for b in take
        retained[priors[b].i] = OtherStatement(nothing)
        push!(eliminated, b)
    end
    for j in used
        retained[j] = OtherStatement(nothing)
    end
    evidence = :($mixed_evidence($(QuoteNode(fit.score)), $σ, $(keep...)))
    retained[i] = AddLogLikelihood(obs.site.name, evidence)
    push!(
        blocks,
        (;
            fit...,
            σ,
            μ,
            τ,
            bound=design.bound,
            take=Tuple(take),
            keep=Tuple(keep),
            indices=Tuple(indices),
        ),
    )
    return true
end
