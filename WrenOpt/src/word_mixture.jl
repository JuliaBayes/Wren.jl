# Exchange the two axes of a Dirichlet mixture. Instead of one simplex
# over the vocabulary per topic, sample a small simplex per word.
struct WordConditional{S}
    data::S
end

function word_cells(counts, k, ::Type{T}=Int) where {T}
    m=size(counts, 2)
    rows, cols, weights = findnz(counts)
    # Group four cells with the same multiplicity under one logarithm.
    offsets=counts.colptr
    order, tail = Int[], Int[]
    cut = Vector{Int}(undef, m)
    for d in 1:m
        idx = collect(offsets[d]:(offsets[d+1]-1))
        sort!(idx; by=t -> weights[t])
        empty!(tail)
        t = 1
        while t <= length(idx)
            if t+3 <= length(idx) && weights[idx[t]] == weights[idx[t+3]]
                append!(order, view(idx, t:(t+3)))
                t += 4
            else
                push!(tail, idx[t])
                t += 1
            end
        end
        cut[d] = length(order)
        append!(order, tail)
    end
    return (;
        rows=rows[order],
        cols=cols[order],
        weights=T.(view(weights, order)),
        offsets,
        cut,
        width=Val(k),
    )
end

function word_marginal(model, graph, terms, lengths)
    (; θ, φ, α, docs, obs, k, v, m) = terms
    # The new dimension is (k-1)v + km. We save v-m-k coordinates.
    v >= 2(m+k) || return nothing
    β = mixture_concentration(graph, φ, v)
    β === nothing && return nothing
    B = sum(β)
    ρ = B .- m .* α
    all(positive_scale, ρ) || return nothing
    # A final, unobserved document supplies the rest of each topic's
    # concentration. Shift its reference logit to center the prior.
    reference = permutedims(log.(ρ) .- log.(α))
    prior = [repeat(permutedims(α), m); permutedims(ρ)]
    counts = sparse(obs.y, docs, 1, v, m)
    totals = k*β + vec(sum(counts; dims=2))
    # For every assignment of tokens, only the word and document
    # normalizers differ. Include the two new priors in this constant.
    lg = WD.loggamma
    c = k==2 ? 0.0 : inv(1+sqrt(k))
    constant =
        sum(lg, totals) - k*sum(lg, β) + m*lg(sum(α)) - sum(lg, lengths .+ sum(α)) +
        k*lg(B) - sum(lg, prior) + v*log1p((k-1)*c)
    isfinite(constant) || return nothing
    cells = (;
        word_cells(counts, k, Float64)...,
        totals,
        β=copy(β),
        prior,
        reference,
        constant,
        B,
        c,
    )
    flat(x) = WrenCore._with_rhs(graph.priors[x].site, QuoteNode(WD.Flat()))
    score = :($word_score($φ, $θ, $(QuoteNode(cells))))
    # Keep both sites as vectors. A reshaped view of one draw can
    # retain the entire chain when the parameters are copied.
    stmts = [
        IID(flat(φ), (k-1)*v),
        IID(flat(θ), k*m),
        AddLogLikelihood(obs.site.name, score),
        ReturnStatement(nothing),
    ]
    small = inference_model(model, graph.scope, stmts, :marginal)
    data = (; sites=Val((φ, θ)), order=source_order(graph.priors), totals, reference, c)
    return reconstruction(model, small, WordConditional(data))
end

function log_columns(A)
    shifted = A .- maximum(A; dims=1)
    return shifted .- log.(sum(exp.(shifted); dims=1))
end

# For more than two topics use orthogonal log ratios. The determinant
# of the map to reference logits is 1+(k-1)c per word.
function word_logits(z, c)
    # Match the accumulation precision in word_score before the last logit.
    T=promote_type(eltype(z), typeof(c))
    return vcat(z, -c .* sum(x->convert(T, x), z; dims=1))
end

@inline function word_mass(R, j, a::NTuple{K}) where {K}
    p = R[1, j]*a[1]
    for k in 2:K
        p += R[k, j]*a[k]
    end
    return p
end
function word_score(z, x, cells)
    k=size(cells.prior, 2)
    return word_score(reshape(z, k-1, :), reshape(x, :, k), cells, cells.width)
end

function word_score(Z, X, cells, ::Val{K}) where {K}
    (; totals, β, prior, reference, constant, rows, cols, weights, c) = cells
    if WD.within_compile()
        D = log_columns(vcat(X, reference))
        U = log_columns(word_logits(Z, c))
        p = D[cols, :] .+ permutedims(U[:, rows])
        top=maximum(p; dims=2)
        return constant +
               sum(prior .* D) +
               sum(β .* vec(sum(U; dims=1))) +
               sum(weights .* vec(top .+ log.(sum(exp.(p .- top); dims=2))))
    end
    # Keep the four-cell product in at least Float64 precision.
    T = promote_type(eltype(X), eltype(Z), Float64)
    A = similar(X, T)
    norm = similar(X, T, K)
    score = constant + zero(T)
    for k in 1:K
        top = reference[k]
        for i in axes(X, 1)
            top = max(top, X[i, k])
        end
        total = exp(reference[k]-top)
        score += prior[end, k]*(reference[k]-top)
        for i in axes(X, 1)
            v = X[i, k]-top
            score += prior[i, k]*v
            A[i, k] = exp(v)
            total += A[i, k]
        end
        logtotal = log(total)
        norm[k] = top+logtotal
        score -= cells.B*logtotal
        for i in axes(X, 1)
            A[i, k] /= total
        end
    end
    # A four-cell product stays above 2^-800. For smaller entries,
    # combine the components entirely in log space.
    tiny=minimum(A)<0x1p-200
    if K==2 && !tiny
        # The larger weight is one. Store only the odds of the other.
        r=similar(Z, T, length(β))
        for j in eachindex(totals)
            gap=T(ifelse(Z[j]<0, -Z[j], Z[j]))
            r[j]=exp(-gap)
            score -= β[j]*gap+totals[j]*log1p(r[j])
        end
        return score+grouped_logmass(A, (Z, r), cells, Val(K))
    end
    R=similar(Z, T, K, length(β))
    for j in eachindex(totals)
        s=T(Z[1, j])
        hi=s
        for k in 2:(K-1)
            s+=Z[k, j]
            hi=max(hi, Z[k, j])
        end
        last=-c*s
        hi=max(hi, last)
        mass=exp(last-hi)
        R[K, j]=tiny ? last-hi : mass
        for k in 1:(K-1)
            val=Z[k, j]-hi
            w=exp(val)
            R[k, j]=tiny ? val : w
            mass+=w
        end
        score += β[j]*(s+last-K*hi) - totals[j]*log(mass)
    end
    if tiny
        for t in eachindex(weights)
            i, j = cols[t], rows[t]
            p = X[i, 1]-norm[1]+R[1, j]
            for k in 2:K
                v=X[i, k]-norm[k]+R[k, j]
                p = v>p ? v+WD.log1pexp(p-v) : p+WD.log1pexp(v-p)
            end
            score += weights[t]*p
        end
        return score
    end
    return score+grouped_logmass(A, R, cells, Val(K))
end

@inline function word_mass(odds::Tuple, j, a::NTuple{2})
    z, r = odds
    flip = z[j] < 0
    return ifelse(flip, a[2], a[1]) + r[j]*ifelse(flip, a[1], a[2])
end

function grouped_logmass(A, R, cells, ::Val{K}) where {K}
    (; rows, weights, offsets, cut)=cells
    score=zero(eltype(A))
    for d in eachindex(cut)
        a = ntuple(k -> A[d, k], Val(K))
        for t in offsets[d]:4:cut[d]
            p=word_mass(R, rows[t], a)*word_mass(R, rows[t+1], a)
            q=word_mass(R, rows[t+2], a)*word_mass(R, rows[t+3], a)
            score += weights[t]*log(p*q)
        end
        for t in (cut[d]+1):(offsets[d+1]-1)
            score += weights[t]*log(word_mass(R, rows[t], a))
        end
    end
    return score
end

function restore(original, conditional::WordConditional, rng, values)
    (; sites, order, totals, reference, c) = conditional.data
    z, x = NamedTuple(ordered_draw(sites, values))
    k=length(reference)
    X = reshape(x, :, k)
    # Independent Gamma word masses restore the topic totals. Use
    # logarithms so even a topic with all odds below floatmin survives.
    h = map(totals) do a
        a < 1 ? log(proposal_gamma(rng, a+1)) + log1p(-rand(rng))/a :
        log(proposal_gamma(rng, a))
    end
    U = log_columns(word_logits(reshape(z, k-1, :), c))
    Y = h .+ transpose(U)
    top = maximum(Y; dims=1)
    A = exp.(Y .- top)
    s = sum(A; dims=1)
    A ./= s
    D = log_columns(vcat(X, reference))
    T = D[axes(X, 1), :] .+ top .+ log.(s)
    B = exp.(T .- maximum(T; dims=2))
    B ./= sum(B; dims=2)
    return ordered_draw(order, named_draw(sites, A, permutedims(B)))
end
