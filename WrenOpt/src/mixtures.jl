# Integrate the simplex of each short sequence independently. A state
# counts assignments to components, so all permutations share one state.
function count_levels(α, depth)
    k = length(α)
    previous = zeros(Int, k, 1)
    return map(1:depth) do t
        index = Dict{Vector{Int},Int}()
        for c in eachcol(previous), j in 1:k
            next = copy(c)
            next[j] += 1
            get!(index, next, length(index)+1)
        end
        counts = zeros(Int, k, length(index))
        for (c, i) in index
            counts[:, i] = c
        end
        source = ones(Int, size(counts))
        weight = zeros(size(counts))
        for (i, c) in enumerate(eachcol(previous)), j in 1:k
            next = copy(c)
            next[j] += 1
            col = index[next]
            source[j, col] = i
            weight[j, col] = (α[j]+c[j])/(sum(α)+(t-1))
        end
        previous = counts
        (; source, weight, counts)
    end
end

# Rows are independent sequences of the same length. Divide by the most
# likely component at each word to avoid multiplying tiny probabilities.
function mixture_weights(A, words, levels)
    n, k = size(words, 1), size(A, 2)
    p = ones(eltype(A), n, 1)
    score = zero(eltype(A))
    for t in axes(words, 2)
        (; source, weight) = levels[t]
        terms = A[words[:, t], :]
        scale = maximum(terms; dims=2)
        score += sum(log, scale)
        terms = terms ./ ifelse.(iszero.(scale), one(eltype(terms)), scale)
        if WD.within_compile()
            old = reshape(p[:, vec(source)], n, k, :)
            p = dropdims(
                sum(old .* reshape(terms, n, k, 1) .* reshape(weight, 1, k, :); dims=2);
                dims=2,
            )
        else
            dest = zeros(eltype(A), n, size(source, 2))
            for col in axes(source, 2), j in 1:k
                weight[j, col]==0 && continue
                for i in 1:n
                    dest[i, col] += terms[i, j]*p[i, source[j, col]]*weight[j, col]
                end
            end
            p = dest
        end
    end
    return p, score
end

function pair_evidence(A, words, α)
    score = zero(eltype(A))
    total = sum(α)
    for i in axes(words, 1)
        p = q = r = zero(score)
        for j in eachindex(α)
            x = A[words[i, 1], j]
            y = A[words[i, end], j]
            p += α[j]*x
            q += α[j]*y
            r += α[j]*x*y
        end
        probability = size(words, 2)==1 ? p/total : (p*q+r)/(total*(total+1))
        probability >= floatmin(Float64) || return nothing
        score += log(probability)
    end
    return score
end

function mixture_evidence(A, short, levels, α)
    score=zero(eltype(A))
    for batch in short
        if !WD.within_compile() && 1<=size(batch.words, 2)<=2
            pair = pair_evidence(A, batch.words, α)
            if pair!==nothing
                score += pair
                continue
            end
        end
        p, scale = mixture_weights(A, batch.words, levels)
        score += scale+sum(log, sum(p; dims=2))
    end
    return score
end

struct MixtureConditional{S}
    data::S
end
function restore(original, conditional::MixtureConditional, rng, values)
    (; θ, φ, α, levels, short, keep, m) = conditional.data
    A = retained_value(values, φ)
    B = Matrix{Float64}(undef, length(α), m)
    isempty(keep) || (B[:, keep] = retained_value(values, θ))
    for batch in short
        p, _ = mixture_weights(A, batch.words, levels)
        for (i, j) in pairs(batch.ids)
            t = size(batch.words, 2)
            if t==0
                law = WD.Dirichlet(α)
            else
                weights = p[i, :]
                col = Int(rand(rng, WD.Categorical(weights ./ sum(weights))))
                law = WD.Dirichlet(α+levels[t].counts[:, col])
            end
            B[:, j] = rand(rng, law)
        end
    end
    full = WrenCore.VarNamedTuple(; φ=>A, θ=>B)
    return WrenCore.parameters(original, full)
end

function mixture_concentration(graph, name, n)
    a = last(graph.priors[name].rhs.args)
    α = calls(graph.scope, a, ones, 1) ? ones(n) : fixed(graph.scope, a)
    α isa Vector{Float64} && length(α)==n && all(positive_scale, α) && isfinite(sum(α)) ||
        return nothing
    return α
end

function mixture_terms(graph, names)
    (; scope, stmts, priors, data) = graph
    length(priors)==2 && length(data)==1 && length(names)<=1 || return nothing
    i, obs=only(data)
    obs.idx!==nothing && obs.D===WD.Categorical && length(obs.args)==1 || return nothing
    x = only(obs.args)
    docs = category_columns(scope, x, obs.idx, obs.y)
    docs===nothing && return nothing
    j = previous_statement(stmts, i)
    alias=first(x.args)
    j!==nothing &&
    isexpr(stmts[j], :(=), 2) &&
    first(stmts[j].args)===alias &&
    scope.writes[alias]==1 &&
    !haskey(scope.args, alias) &&
    uses_of(graph, alias, j)==[i] || return nothing
    product = last(stmts[j].args)
    calls(scope, product, *, 2) || return nothing
    _, φ, θ = product.args
    θ!==φ && (isempty(names) || names===(θ,)) || return nothing
    for name in (φ, θ)
        p = get(priors, name, nothing)
        p!==nothing &&
        p.D===WD.Dirichlet &&
        stmts[p.i] isa IID &&
        p.i<j &&
        uses_of(graph, name, p.i)==[j] || return nothing
    end
    any(
        s->s isa AddLogLikelihood || (s isa TrackedQuantity && s.always_evaluated),
        stmts,
    ) && return nothing
    left, right=matrix_shape(scope, φ), matrix_shape(scope, θ)
    (left===nothing || right===nothing) && return nothing
    v, k=left
    m=right[2]
    2<=k==right[1]<=8 &&
    0<m<=length(docs) &&
    all(d->1<=d<=m, docs) &&
    all(w->1<=w<=v, obs.y) || return nothing
    α=mixture_concentration(graph, θ, k)
    α===nothing && return nothing
    return (; θ, φ, α, obs, docs, i, j, v, k, m)
end

function mixture_marginal(model, graph, names)
    terms=mixture_terms(graph, names)
    terms===nothing && return nothing
    (; θ, φ, α, obs, docs, i, j, v, k, m)=terms
    (; scope, stmts, priors)=graph
    # Limit the state space before enumerating counts. Keep longer
    # sequences in the original order in the smaller simplex matrix.
    groups = [Int[] for _ in 1:m]
    for (doc, word) in zip(docs, obs.y)
        push!(groups[doc], word)
    end
    lengths = length.(groups)
    limit = maximum(t for t in 1:5 if binomial(k+t-1, t)<=126)
    depth = maximum(lengths)<=limit ? limit : 2
    keep = findall(>(depth), lengths)
    isempty(names) && length(keep)==m && return word_marginal(model, graph, terms, lengths)
    (isempty(names) || isempty(keep)) || return nothing
    short = [
        (; ids, words=permutedims(reduce(hcat, groups[ids]))) for t in 0:depth for
        ids in (findall(==(t), lengths),) if !isempty(ids)
    ]
    levels = count_levels(α, maximum(b->size(b.words, 2), short))
    score =
        :($mixture_evidence($φ, $(QuoteNode(short)), $(QuoteNode(levels)), $(QuoteNode(α))))
    pos = priors[θ].i
    retained = copy(stmts)
    retained[j] = OtherStatement(nothing)
    if isempty(keep)
        retained[pos] = OtherStatement(nothing)
    else
        retained[pos] = IID(stmts[pos].tilde, length(keep))
        counts = sparse(obs.y, docs, 1, v, m)[:, keep]
        rows, cols, weights = findnz(counts)
        cells = (; rows, cols, weights, offsets=counts.colptr, width=Val(k))
        score = :($score + $selected_logmass($φ, $θ, $(QuoteNode(cells))))
    end
    retained[i] = AddLogLikelihood(obs.site.name, score)
    for p in (priors[φ], priors[θ])
        next = latent_coordinates(scope, retained, p.i)
        next === retained[p.i] || (retained[p.i] = Rewrite(retained[p.i], next, scope))
    end
    filter!(s->!(s isa Union{ReturnStatement,TrackedQuantity}), retained)
    small = inference_model(model, scope, [retained; ReturnStatement(nothing)], :marginal)
    return reconstruction(
        model,
        small,
        MixtureConditional((; θ, φ, α, levels, short, keep, m)),
    )
end
