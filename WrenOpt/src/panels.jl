# A thin QR factor preserves the sum of squares under any subsequent
# whitening of the rows. Center relative to a real column first.
function panel_contrasts(Y)
    origin=Y[:, 1]
    centered=Y .- origin
    offset=vec(mean(centered; dims=2))
    centered .-= offset
    return origin, offset, qr!(permutedims(centered)).R
end

# In a complete panel each unit has the same observation times. Rotate
# the units within each group into one normalized mean and n-1 contrasts.
# Only the mean sees the group effect and the common time effect.
function panel_data(y, time, unit, group, membership, t, k)
    n = length(membership)
    length(time) == length(unit) == length(group) == length(y) == n*t || return nothing
    all(isfinite, y) && all(g -> 1 <= g <= k, membership) || return nothing
    Y = fill(NaN, t, n)
    for i in eachindex(y)
        j, u = time[i], unit[i]
        1 <= j <= t && 1 <= u <= n && membership[u] == group[i] || return nothing
        isnan(Y[j, u]) || return nothing
        Y[j, u] = y[i]
    end
    k <= n || return nothing
    members = [Int[] for _ in 1:k]
    for (i, g) in pairs(membership)
        push!(members[g], i)
    end
    counts = length.(members)
    origins = zeros(t, k)
    offsets = zeros(t, k)
    # The triangular factor preserves the sum of squared, whitened contrasts.
    contrasts = zeros(t, t, k)
    for (g, cols) in pairs(members)
        isempty(cols) && return nothing
        origins[:, g], offsets[:, g], R = panel_contrasts(view(Y, :, cols))
        contrasts[:, axes(R, 1), g] = transpose(R)
    end
    all(isfinite, contrasts) && all(isfinite, offsets) || return nothing
    return (;
        Y,
        membership,
        members,
        counts,
        origins,
        offsets,
        contrasts,
        eye=Matrix{Float64}(I, t, t),
        rotation=panel_rotation(counts, origins, offsets, contrasts),
    )
end

function panel_covariances(s, σ, group, U, B)
    t = size(s.Y, 1)
    u, b = U[1:t, :], B[1:t, :]
    C = u * transpose(u) + abs2(σ) .* s.eye
    R = b * transpose(b) .+ abs2(group)
    return C, R
end

# Solve all right hand sides together. Traced Cholesky objects do not
# expose triangular factors, so eliminate each row with array operations.
function panel_whiten(A, Y)
    if !WD.within_compile()
        L = cholesky(Symmetric(A)).L
        return L \ Y, 2sum(log, diag(L))
    end
    Z = zero.(A[:, 1:1] .+ Y)
    det = zero(eltype(A))
    for j in axes(A, 1)
        v = sum(A[j:j, j:j])
        det += log(v)
        w = A[:, j:j] ./ sqrt(v)
        row = Y[j:j, :] ./ sqrt(v)
        Z[j:j, :] = row
        A = A .- w * transpose(w)
        Y = Y .- w * row
    end
    return Z, det
end

# Assemble the contrasts and the normalized group mean together. The
# final column holds the centered observations, the others load the
# shared time effect. Native loops avoid temporary broadcast arrays.
function panel_system(::Type{T}, C, R, s, g, μ, τ, variance) where {T}
    n = s.counts[g]
    scale = sqrt(n)
    if WD.within_compile()
        V = C .+ variance
        m = s.origins[:, g:g] .- μ .+ s.offsets[:, g:g]
        # Concatenation needs two traced arrays even if one term is fixed.
        z=zero.(m .+ τ)
        return V, V .+ n .* R, scale .* hcat(τ .* s.eye .+ z, m .+ z)
    end
    t = size(C, 1)
    V, F = similar(C, T), similar(C, T)
    for i in eachindex(C)
        V[i] = C[i]+variance
        F[i] = V[i]+n*R[i]
    end
    Y = zeros(T, t, t+1)
    for j in 1:t
        Y[j, j] = τ*scale
        Y[j, t+1] = ((s.origins[j, g]-μ)+s.offsets[j, g])*scale
    end
    return V, F, Y
end

# Rotate the constant time direction to the last coordinate. A random
# intercept now changes only the last Cholesky pivot. The contrasts share
# one factor, and the group means need one factor per distinct group size.
function panel_rotation(counts, origins, offsets, contrasts)
    t, k = size(origins)
    sizes = unique(counts)
    repeated = findall(>(1), counts)
    isempty(repeated) && return nothing
    length(sizes) < k || return nothing
    v = ones(t)
    v[end] += sqrt(t)
    Q = I - (2/dot(v, v)) .* (v*v')
    Q[end, :] .*= -1
    sets = [findall(==(n), counts) for n in sizes]
    cols = [1:min(t, counts[g]) for g in repeated]
    ids = reduce(vcat, [fill(g, length(j)) for (g, j) in zip(repeated, cols)])
    W = Q*hcat((contrasts[:, j, g] for (g, j) in zip(repeated, cols))...)
    origin = origins[1, :]
    M = Q*((origins .- transpose(origin)) .+ offsets)
    all(isfinite, M) && all(isfinite, W) || return nothing
    return (; Q, sets, ids, W, M, origin)
end

# A rotation can hide an independent, low-variance coordinate in roundoff.
# Even a successful Cholesky then needs the original coordinates.
function panel_factor(A)
    f = cholesky(Symmetric(A); check=false)
    issuccess(f) || return nothing
    lo, hi = extrema(diag(f.L))
    lo > sqrt(size(A, 1)*eps(Float64))*hi || return nothing
    return f.L
end

function rotated_panel(s, μ, σ, τ, unit, group, U, B)
    (; Q, sets, ids, W, M, origin) = s.rotation
    t, k = size(M)
    X, A = Q*U[1:t, :], Q*B[1:t, :]
    C = X*transpose(X) + σ^2*s.eye
    R = A*transpose(A)
    T = promote_type(
        eltype(C),
        eltype(R),
        eltype(unit),
        typeof(μ),
        typeof(τ),
        typeof(group),
    )
    R = convert(Matrix{T}, R)
    R[t, t] += t*group^2
    # Roundoff can make the base singular even when adding the unit
    # intercept gives a valid covariance. Retry with full matrices then.
    L = panel_factor(C)
    L === nothing && return nothing
    # Solve the last row without dividing by the unshifted pivot.
    pivot = L[t, t]
    L[t, t] = 1
    Y = L\W
    cost = zero(T)
    det = t*WD.log2π + 2sum(log, diag(L))
    for g in 1:k
        sd = hypot(pivot, sqrt(t)*unit[g])
        cost += (s.counts[g]-1)*(det + 2log(sd))
    end
    for j in axes(Y, 2)
        for i in 1:(t-1)
            cost += abs2(Y[i, j])
        end
        sd = hypot(pivot, sqrt(t)*unit[ids[j]])
        cost += abs2(Y[t, j]/sd)
    end
    Z = zeros(T, t*length(sets), t)
    residual = zeros(T, t*length(sets), 1)
    cost += (k-length(sets))*t*WD.log2π
    for (index, gs) in pairs(sets)
        n = s.counts[first(gs)]
        # Fill one system per size without temporary scaled matrices.
        system = similar(R)
        for i in eachindex(system)
            system[i] = C[i]+n*R[i]
        end
        F = panel_factor(system)
        F === nothing && return nothing
        pivot = F[t, t]
        F[t, t] = 1
        rhs = zeros(T, t, t+length(gs))
        for i in 1:t
            rhs[i, i] = τ*sqrt(n)
        end
        for (j, g) in pairs(gs), i in 1:t
            rhs[i, t+j] = sqrt(n)*(i == t ? M[i, g]+sqrt(t)*(origin[g]-μ) : M[i, g])
        end
        out = F\rhs
        cost += length(gs)*2sum(log, diag(F))
        # Within a size, every group has the same design. Keep the
        # standardized mean and charge each independent contrast once.
        # Only the last row has group-specific errors. Merge two estimates
        # at a time to avoid squaring a large inverse standard deviation.
        start = (index-1)*t
        scale = sqrt(length(gs))
        for i in 1:(t-1)
            center = out[i, t+1]
            offset = zero(T)
            for j in 2:length(gs)
                δ = (out[i, t+j]-center)-offset
                cost += (j-1)/j * abs2(δ)
                offset += δ/j
            end
            residual[start+i, 1] = (center+offset)*scale
        end
        center = out[t, t+1]
        offset = zero(T)
        se = hypot(pivot, sqrt(t)*unit[first(gs)])
        cost += 2log(se)
        for j in 2:length(gs)
            sd = hypot(pivot, sqrt(t)*unit[gs[j]])
            h = hypot(se, sd)
            δ = (out[t, t+j]-center)-offset
            cost += 2log(sd) + abs2(δ/h)
            offset += abs2(se/h)*δ
            se *= sd/h
        end
        residual[start+t, 1] = (center+offset)/se
        for c in 1:t, i in 1:t
            Z[start+i, c] = i == t ? out[i, c]/se : out[i, c]*scale
        end
    end
    return gram_score(residual, 0.0, transpose(Z), 1.0)-cost/2
end

function panel_score(s, μ, σ, τ, unit, group, U, B)
    if s.rotation !== nothing && !WD.within_compile()
        value = rotated_panel(s, μ, σ, τ, unit, group, U, B)
        value === nothing || return value
    end
    C, R = panel_covariances(s, σ, group, U, B)
    t, k = size(s.origins)
    T = promote_type(eltype(C), eltype(R), eltype(unit), typeof(μ), typeof(τ))
    Z = zeros(T, t*k, t+1)
    cost = zero(T)
    for g in 1:k
        n = s.counts[g]
        V, F, Y = panel_system(T, C, R, s, g, μ, τ, abs2(series_entry(unit, g)))
        if n>1
            contrasts, det = panel_whiten(V, s.contrasts[:, :, g])
            cost += (n-1)*(t*WD.log2π + det) + sum(abs2, contrasts)
        end
        solved, det = panel_whiten(F, Y)
        cost += det
        Z[((g-1)*t+1):(g*t), :] = solved
    end
    # The shared time effect is now a regression with a standard Normal prior.
    return gram_score(Z[:, (t+1):(t+1)], 0.0, transpose(Z[:, 1:t]), 1.0)-cost/2
end

struct PanelConditional{M,S}
    model::M
    data::S
    names::NTuple{5,Symbol}
    sizes::NTuple{2,Int}
end

# Condition a single draw from the joint prior predictive. For design A,
# z + A' * inv(cov(y)) * (y - y_sim) has the full conditional law of z.
# Solve against the same group means and contrasts as in panel_score.
function restore(original, c::PanelConditional, rng, values)
    μ, σ, τ, unit, group, U, B = WrenCore.return_value(c.model, values)
    s = c.data
    t, n = size(s.Y)
    k = length(s.counts)
    u = randn(rng, c.sizes[1], n)
    b = randn(rng, c.sizes[2], k)
    a, d, e = randn(rng, n), randn(rng, k), randn(rng, t)
    C, R = panel_covariances(s, σ, group, U, B)
    X, Z = U[1:t, :], B[1:t, :]
    D =
        s.Y .- μ .- X*u .- (Z*b)[:, s.membership] .-
        transpose(unit[s.membership] .* a .+ group .* d[s.membership]) .- τ .* e .-
        σ .* randn(rng, t, n)
    H, h = copy(s.eye), zeros(t)
    blocks = map(1:k) do g
        cols = s.members[g]
        m = vec(mean(D[:, cols]; dims=2))
        V = C .+ abs2(unit[g])
        F = cholesky(Symmetric(V + length(cols)*R))
        H .+= (length(cols)*τ^2) .* (F \ s.eye)
        h .+= (length(cols)*τ) .* (F \ m)
        (; cols, m, V, F)
    end
    shift = cholesky(Symmetric(H)) \ h
    for (g, block) in pairs(blocks)
        (; cols, m, V, F) = block
        w = F \ (m .- τ .* shift)
        correction = length(cols) == 1 ? w : cholesky(Symmetric(V)) \ (D[:, cols] .- m) .+ w
        u[:, cols] .+= transpose(X)*correction
        a[cols] .+= unit[g] .* vec(sum(correction; dims=1))
        b[:, g] .+= length(cols) .* (transpose(Z)*w)
        d[g] += length(cols)*group*sum(w)
    end
    draws = NamedTuple{c.names}((u, b, a, d, e .+ shift))
    return WrenCore.parameters(original, merge(values, WrenCore.VarNamedTuple(; draws...)))
end

# Traced Cholesky objects expose neither issuccess nor the stored triangle.
# Follow Symmetric's upper triangle. Mask a failed pivot so the rejected
# branch can return zero density under elementwise selection.
function path_factor(K)
    if !WD.within_compile()
        f=cholesky(Symmetric(K); check=false)
        return (; L=f.L, ok=issuccess(f))
    end
    A=float.(K)
    L=zero.(A)
    ok=true
    for j in axes(A, 1)
        v=sum(A[j:j, j:j])
        ok=ok & (v>0)
        tail=j:size(A, 1)
        row=A[j:j, tail] ./ sqrt(ifelse(v>0, v, one(v)))
        L[tail, j:j]=transpose(row)
        A[tail, tail]=A[tail, tail] .- transpose(row)*row
    end
    return (; L, ok)
end

# Only replace a factor read by this check and one loading.
function path_check!(replacements, scope, defs, test, loadings)
    if isexpr(test, :&&, 2)
        a, b=map(x->path_check!(replacements, scope, defs, x, loadings), test.args)
        (a===nothing || b===nothing) && return nothing
        return :($(&)($a, $b))
    end
    name=last(test.args)
    def=get(defs, name, nothing)
    def===nothing && return nothing
    !def.tracked && get(scope.uses, name, 0)==3 && any(x->x==:($name.L), loadings) ||
        return nothing
    f=def.expr
    calls(scope, f, cholesky, 2) &&
    syntax(f.args[2])==Expr(:parameters, Expr(:kw, :check, false)) &&
    calls(scope, last(f.args), Symmetric, 1) || return nothing
    arg=last(last(f.args).args)
    push!(replacements, def.i=>WrenExpr(:(=), Any[name, :($path_factor($arg))]))
    return :($name.ok)
end

# Keep the factorization check and the solves in one call. Inlining the
# branch into the full model can corrupt the reverse pass on Enzyme 0.13.220
# when another thread collects garbage.
Base.@noinline function guarded_panel(ok, s, args...)
    return WD.select(ok, ()->panel_score(s, args...), ()->-Inf)
end

function panel_likelihood(name, data, inputs, guard, scope, defs, stmts)
    # A Cholesky factor exposes its stored triangle even on failure. Never
    # move an arbitrary calculation out of the protected branch.
    if guard!==nothing && all(x->x isa Union{Symbol,Real}, inputs[1:5])
        replacements=Pair{Int,WrenExpr}[]
        check=path_check!(replacements, scope, defs, first(guard.args), inputs[6:7])
        if check!==nothing
            for (i, s) in replacements
                stmts[i]=s
            end
            return AddLogLikelihood(
                name,
                :($guarded_panel($check, $(QuoteNode(data)), $(inputs...))),
            )
        end
    end
    term=AddLogLikelihood(name, :($panel_score($(QuoteNode(data)), $(inputs...))))
    guard===nothing && return term
    return WrenExpr(
        :if,
        Any[first(guard.args), WrenExpr(:block, Any[term]), last(guard.args)],
    )
end

# Accept the optional covariance guard only when the rejected branch gives
# zero density. Keep both the guard and the original factorizations.
function panel_guard(scope, test)
    isexpr(test, :&&, 2) && return all(x -> panel_guard(scope, x), test.args)
    return calls(scope, test, issuccess, 1) &&
           last(test.args) isa Symbol &&
           scan!(scope, test)
end

function panel_effect(scope, defs, term)
    isexpr(term, :ref, 2) || return nothing
    name, key = term.args
    def = get(defs, name, nothing)
    def === nothing && return nothing
    expr = def.expr
    isexpr(expr, :call, 3) || return nothing
    op, scale, z = expr.args
    prior = get(scope.samples, z, nothing)
    prior isa IID && prior.tilde.lhs === z && scope.uses[z] == 2 || return nothing
    rhs = prior.tilde.rhs
    distribution(scope, rhs) === WD.Normal || return nothing
    length(rhs.args) <= 3 || return nothing
    length(rhs.args) >= 2 && fixed(scope, rhs.args[2]) != 0 && return nothing
    length(rhs.args) == 3 && fixed(scope, rhs.args[3]) != 1 && return nothing
    dim(x) = dimensions(scope, haskey(defs, x) ? defs[x].expr : x)
    if op === :.* && key isa Symbol
        dims = (dim(prior.size),)
        time = nothing
    elseif op === :* &&
           isexpr(key, :., 2) &&
           binding(scope, first(key.args)) === CartesianIndex &&
           isexpr(last(key.args), :tuple, 2) &&
           isexpr(prior.size, :tuple, 2)
        time, key = last(key.args).args
        time isa Symbol && key isa Symbol || return nothing
        dims = Tuple(dim.(prior.size.args))
    else
        return nothing
    end
    dims isa Dims && all(>(0), dims) || return nothing
    return (; name, key, time, scale, z, dims)
end

function panel_loading(scope, defs, x, t, width)
    A = fixed(scope, x)
    A isa Matrix{Float64} && return size(A, 1) >= t && size(A, 2) == width
    isexpr(x, :., 2) && last(x.args) == QuoteNode(:L) || return false
    factor = get(defs, first(x.args), nothing)
    return factor !== nothing &&
           isexpr(factor.expr, :call) &&
           binding(scope, first(factor.expr.args)) === cholesky
end

function panel_scale(scope, defs, x; noise=false)
    if parameter_shape(scope, x) == ()
        return !noise || positive_scale(fixed(scope, x)) || sampled_scale(scope, x)
    end
    # A scalar element of a vector of standard deviations.
    haskey(defs, x) || return false
    expr = defs[x].expr
    isexpr(expr, :ref, 2) && last(expr.args) isa Int || return false
    source = get(defs, first(expr.args), nothing)
    return source !== nothing &&
           unary_broadcast(source.expr) &&
           binding(scope, first(source.expr.args)) === sqrt
end

function panel_terms(scope, defs, expr)
    terms = Any[]
    while isexpr(expr, :call, 3) && first(expr.args) === :.+
        push!(terms, last(expr.args))
        expr = expr.args[2]
    end
    length(terms) == 5 && parameter_shape(scope, expr) == () || return nothing
    effects = map(x -> panel_effect(scope, defs, x), terms)
    any(isnothing, effects) && return nothing
    length(unique(e.z for e in effects)) == 5 || return nothing
    paths = filter(e -> e.time !== nothing, effects)
    length(paths) == 2 || return nothing
    unit, group = paths
    unit.time === group.time && allunique((unit.key, group.key, unit.time)) ||
        return nothing
    levels = Dict(e.key => e for e in effects if e.time === nothing)
    all(key -> haskey(levels, key), (unit.key, group.key, unit.time)) &&
    length(levels) == 3 || return nothing
    # The unit intercept selects its scale by group membership. The
    # number of paths alone cannot distinguish singleton groups.
    if !isexpr(levels[unit.key].scale, :ref, 2)
        unit, group = group, unit
    end
    a, d, e = levels[unit.key], levels[group.key], levels[unit.time]
    n, k, t = only(a.dims), only(d.dims), only(e.dims)
    last(unit.dims) == n &&
    last(group.dims) == k &&
    t <= min(first(unit.dims), first(group.dims)) || return nothing
    panel_loading(scope, defs, unit.scale, t, first(unit.dims)) &&
    panel_loading(scope, defs, group.scale, t, first(group.dims)) || return nothing
    panel_scale(scope, defs, e.scale) && panel_scale(scope, defs, d.scale) || return nothing
    isexpr(a.scale, :ref, 2) || return nothing
    σ, mapping = a.scale.args
    if parameter_shape(scope, σ) != (k,)
        haskey(defs, σ) || return nothing
        slice = defs[σ].expr
        isexpr(slice, :ref, 2) && calls(scope, last(slice.args), (:), 2) || return nothing
        _, lo, hi = last(slice.args).args
        lo isa Int && hi isa Int && length(lo:hi) == k || return nothing
    end
    indices = map(x -> fixed(scope, x), (unit.time, unit.key, group.key, mapping))
    all(x -> x isa Vector{Int}, indices) && length(last(indices)) == n || return nothing
    return (;
        effects=(unit, group, a, d, e),
        indices,
        t,
        k,
        μ=expr,
        args=(e.scale, σ, d.scale, unit.scale, group.scale),
    )
end

function covariance_statements(model, original)
    (; mod, args, conditioned) = model
    all(plain_data, values(conditioned)) && all(plain_argument, values(args)) ||
        return nothing
    scope = Scope(; mod, args, conditioned)
    stmts = Any[x for x in original if !(x isa LineNumberNode)]
    isempty(stmts) && return nothing
    if last(stmts) isa ReturnStatement
        simple_argument(pop!(stmts).expr) || return nothing
    end
    isempty(stmts) && return nothing
    guard = isexpr(last(stmts), :if, 3) ? pop!(stmts) : nothing
    prefix = length(stmts)
    if guard !== nothing
        test, body, reject = guard.args
        isexpr(body, :block) && isexpr(reject, :block) || return nothing
        failure = only_statement(reject)
        failure isa AddLogLikelihood && syntax(failure.expr) == :(-Inf) || return nothing
        append!(stmts, (x for x in body.args if !(x isa LineNumberNode)))
    end
    all(x -> scan_statement!(scope, x), stmts) || return nothing
    all(==(1), values(scope.writes)) && isdisjoint(keys(scope.writes), keys(args)) ||
        return nothing
    binding(scope, :+) === (+) && binding(scope, :*) === (*) || return nothing
    if guard !== nothing
        binding(scope, :Inf) === Inf &&
        binding(scope, :-) === (-) &&
        panel_guard(scope, first(guard.args)) || return nothing
    end
    for call in unique(scope.calls)
        known_call!(scope, call) && continue
        f = binding(scope, call)
        f === CartesianIndex && continue
        f isa Function && Base.issingletontype(typeof(f)) && kernel_helper(scope, f) ||
            return nothing
    end
    isempty(stmts) && return nothing
    return (; scope, stmts, guard, prefix)
end

function panel_marginal(model, names)
    original = original_statements(model)
    count(x -> x isa IID && isexpr(x.size, :tuple, 2), original) >= 2 || return nothing
    isempty(model.conditioned) || return nothing
    terms=covariance_statements(model, original)
    terms===nothing && return nothing
    (; scope, stmts, guard, prefix)=terms
    obs = observation(scope, last(stmts))
    obs !== nothing &&
    obs.site isa Observe &&
    obs.idx isa Symbol &&
    obs.D === WD.Normal &&
    length(obs.args) == 2 &&
    obs.y isa Vector{Float64} || return nothing
    predictor = indexed(first(obs.args), obs.idx)
    defs = Dict{Symbol,NamedTuple}()
    for (i, s) in pairs(stmts[1:(end-1)])
        if s isa TrackedQuantity
            simple_argument(s.expr) || return nothing
            defs[s.name] = (; i, expr=syntax(s.expr), tracked=true)
        elseif isexpr(s, :(=), 2) && first(s.args) isa Symbol
            defs[first(s.args)] = (; i, expr=syntax(last(s.args)), tracked=false)
        elseif !(s isa Union{Sample,IID})
            return nothing
        end
    end
    haskey(defs, predictor) && panel_scale(scope, defs, last(obs.args); noise=true) ||
        return nothing
    p = panel_terms(scope, defs, defs[predictor].expr)
    p === nothing && return nothing
    sites = map(e -> e.z, p.effects)
    isempty(names) || issetequal(names, sites) || return nothing
    omit = Set{Int}()
    for alias in (predictor, map(e->e.name, p.effects)...)
        def = defs[alias]
        get(scope.uses, alias, 0) == (def.tracked ? 1 : 2) || return nothing
        stmt = stmts[def.i]
        simple_argument(def.tracked ? stmt.expr : last(stmt.args)) || return nothing
        push!(omit, def.i)
    end
    for (i, s) in pairs(stmts)
        s isa IID && s.tilde isa Sample && s.tilde.lhs in sites && push!(omit, i)
    end
    length(omit) == 1 + 2length(sites) || return nothing
    all(i -> i in omit, (prefix+1):(length(stmts)-1)) || return nothing
    data = panel_data(obs.y, p.indices..., p.t, p.k)
    data === nothing && return nothing
    inputs = (p.μ, last(obs.args), p.args...)
    score=panel_likelihood(obs.site.name, data, inputs, guard, scope, defs, stmts)
    kept = AbstractWrenExpr[stmts[i] for i in 1:(length(stmts)-1) if !(i in omit)]
    reduced =
        inference_model(model, scope, [kept; score; ReturnStatement(nothing)], :marginal)
    hyper = inference_model(
        model,
        scope,
        [kept; ReturnStatement(Expr(:tuple, inputs...))],
        :conditional,
    )
    sizes = (p.effects[1].dims[1], p.effects[2].dims[1])
    conditional = PanelConditional(hyper, data, sites, sizes)
    return reconstruction(model, reduced, conditional)
end
