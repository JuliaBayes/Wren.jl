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
    T=promote_type(eltype(A), Float64)
    p = ones(T, n, 1)
    score = zero(T)
    for t in axes(words, 2)
        (; source, weight) = levels[t]
        terms = A[words[:, t], :]
        if eltype(terms)!==T
            terms=T.(terms)
        end
        scale = maximum(terms; dims=2)
        # The reciprocal of a positive subnormal maximum can overflow
        # in a derivative even when the log likelihood has a finite slope.
        if WD.within_compile() || any(<(sqrt(floatmin(Float64))), scale)
            lift=ifelse.(scale .< sqrt(floatmin(Float64)), 0x1p600, 1.0)
            terms=terms .* lift
            # A forward tangent also has to fit before weighting by α.
            scale=max.(maximum(terms; dims=2), floatmin(Float64) .* lift)
            score-=sum(log, lift)
        end
        score += sum(log, scale)
        terms = terms ./ ifelse.(iszero.(scale), one(eltype(terms)), scale)
        if WD.within_compile()
            old = reshape(p[:, vec(source)], n, k, :)
            p = dropdims(
                sum(old .* reshape(terms, n, k, 1) .* reshape(weight, 1, k, :); dims=2);
                dims=2,
            )
        else
            dest = zeros(T, n, size(source, 2))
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

# The Dirichlet moment is a sum over partitions of the tokens.
# Tokens in a block use the same component. A block of j tokens
# contributes its weighted product times (j-1)!.
@inline function word_moment(A, words, i, α, ::Val{N}) where {N}
    a=b=c=d=ab=ac=ad=bc=bd=cd=abc=abd=acd=bcd=abcd=zero(eltype(A))
    for k in eachindex(α)
        x=A[words[i, 1], k]
        y=A[words[i, 2], k]
        h=α[k]*x
        l=α[k]*y
        a+=h
        b+=l
        ab+=h*y
        if N>=3
            z=A[words[i, 3], k]
            c+=α[k]*z
            ac+=h*z
            bc+=l*z
            abc+=h*y*z
            if N==4
                w=A[words[i, 4], k]
                d+=α[k]*w
                ad+=h*w
                bd+=l*w
                cd+=α[k]*z*w
                abd+=h*y*w
                acd+=h*z*w
                bcd+=l*z*w
                abcd+=h*y*z*w
            end
        end
    end
    pair=a*b+ab
    N==2 && return pair
    triple=pair*c+ac*b+bc*a+2abc
    N==3 && return triple
    return triple*d+ad*(b*c+bc)+bd*(a*c+ac)+cd*pair+2*(abd*c+acd*b+bcd*a)+6abcd
end

function short_evidence(A, words, α, degree::Val{N}) where {N}
    score=zero(eltype(A))
    total=sum(α)
    normalizer=prod(j -> total+j, 0:(N-1))
    isfinite(normalizer) || return nothing
    for i in axes(words, 1)
        value=N==1 ? sum(k->α[k]*A[words[i, 1], k], eachindex(α)) :
              word_moment(A, words, i, α, degree)
        # Leave room for the reciprocal in the reverse derivative.
        value>=sqrt(floatmin(Float64)) || return nothing
        probability=value/normalizer
        sqrt(floatmin(Float64))<=probability<Inf || return nothing
        score+=log(probability)
    end
    return score
end

function mixture_evidence(A, short, levels, α, ::Val{K}) where {K}
    concentration = ntuple(i->α[i], Val(K))
    score=zero(eltype(A))
    for batch in short
        n=size(batch.words, 2)
        if !WD.within_compile() && 1<=n<=4
            direct =
                n==1 ? short_evidence(A, batch.words, concentration, Val(1)) :
                n==2 ? short_evidence(A, batch.words, concentration, Val(2)) :
                n==3 ? short_evidence(A, batch.words, concentration, Val(3)) :
                short_evidence(A, batch.words, concentration, Val(4))
            if direct!==nothing
                score += direct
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
    # The simplex support tolerance depends on the precision of the draw.
    retained=isempty(keep) ? nothing : retained_value(values, θ)
    T=retained===nothing ? Float64 : float(eltype(retained))
    B = Matrix{T}(undef, length(α), m)
    isempty(keep) || (B[:, keep] = retained)
    for batch in short
        p, _ = mixture_weights(A, batch.words, levels)
        for (i, j) in pairs(batch.ids)
            t = size(batch.words, 2)
            if t==0
                B[:, j]=mixture_simplex!(rng, copy(α))
                continue
            end
            weights = p[i, :]
            col = Int(rand(rng, WD.Categorical(weights ./ sum(weights))))
            B[:, j] = rand(rng, WD.Dirichlet(α+levels[t].counts[:, col]))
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
    # After row scaling, taking the largest emission at every position
    # gives a lower bound on one path through the count table.
    limit=0
    mass=1.0
    for t in 1:5
        mass*=minimum(α)/(sum(α)+(t-1))
        mass>=floatmin(Float64) && binomial(k+t-1, t)<=126 || break
        limit=t
    end
    depth=limit
    if maximum(lengths)>limit
        if isempty(names) && minimum(lengths)>2
            words=word_marginal(model, graph, terms, lengths)
            words===nothing || return words
        end
        # Extra count updates during reconstruction outweigh the savings
        # from a few triples or quartets in a mostly long collection.
        depth=min(4, limit)
        count(>(depth), lengths)>m÷2 && (depth=min(depth, 2))
    end
    keep = findall(>(depth), lengths)
    length(keep)==m && return nothing
    (isempty(names) || isempty(keep)) || return nothing
    short = [
        (; ids, words=permutedims(reduce(hcat, groups[ids]))) for t in 0:depth for
        ids in (findall(==(t), lengths),) if !isempty(ids)
    ]
    levels = count_levels(α, maximum(b->size(b.words, 2), short))
    score = :($mixture_evidence(
        $φ,
        $(QuoteNode(short)),
        $(QuoteNode(levels)),
        $(QuoteNode(α)),
        $(QuoteNode(Val(k))),
    ))
    pos = priors[θ].i
    retained = copy(stmts)
    retained[j] = OtherStatement(nothing)
    if isempty(keep)
        retained[pos] = OtherStatement(nothing)
    else
        retained[pos] = IID(stmts[pos].tilde, length(keep))
        counts = sparse(obs.y, docs, 1, v, m)[:, keep]
        cells = word_cells(counts, k)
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
