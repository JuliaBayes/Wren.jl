# In a two-component mixture each occupied cell can be split in c+1
# ways. Given the allocations both simplex matrices are again Dirichlet.
struct MixtureDrawPlan{O,S,P} <: JointProposal
    order::O
    sites::S
    plan::P
end

# log Γ(a+j)Γ(b+n-j), relative to j=0. Negating the table for a=b=1
# gives the log binomial coefficient at each possible allocation.
function split_table(n, a, b)
    f=zeros(n+1)
    for j in 1:n
        f[j+1]=f[j]+log(a+(j-1))-log(b+(n-j))
    end
    return f
end

function mixture_draw_plan(graph)
    terms=mixture_terms(graph, ())
    terms===nothing && return nothing
    (; θ, φ, α, obs, docs, v, k, m)=terms
    n=length(docs)
    k==2 && max(n, v)<=4096 || return nothing
    β=mixture_concentration(graph, φ, v)
    β===nothing && return nothing
    rows, cols, c=findnz(sparse(obs.y, docs, 1, v, m))
    # Pick disjoint cells, starting with the largest counts. They share
    # neither a word nor a document. Enumerate the remaining splits.
    cols .+= v
    free, fixed=Int[], Int[]
    busy=falses(v+m)
    total=zeros(Int, v+m)
    boxes=1
    for i in sortperm(c; rev=true)
        a, b=rows[i], cols[i]
        total[a]+=c[i]
        total[b]+=c[i]
        if busy[a] || busy[b]
            push!(fixed, i)
            boxes*=c[i]+1
        else
            push!(free, i)
            busy[a]=busy[b]=true
            boxes*=2
        end
        # Bound both the number of cases and their combined table sizes.
        boxes<=2048 && boxes*n<=1048576 || return nothing
    end
    vertex=[
        j<=v ? split_table(total[j], β[j], β[j]) : split_table(total[j], α...) for
        j in eachindex(total)
    ]
    choose=[-split_table(q, 1.0, 1.0) for q in c]
    g=-split_table(n, sum(β), sum(β))
    cells=(; rows, cols, c, free, fixed, g)
    parts=[mixture_box(cells, vertex, choose, j) for j in 0:(boxes-1)]
    regions=proposal_regions(map(x->x.upper, parts), map(x->x.lower, parts))
    regions===nothing && return nothing
    plan=(; m, α, β, v, cells, parts, regions)
    return MixtureDrawPlan(source_order(graph.priors), Val((θ, φ)), plan)
end

# The only coupling left is g(S), the log normalizer for the total
# allocation S to component one. It is concave. An affine upper bound
# factors across cells. Split each free range in half to cover both modes.
function mixture_box(cells, vertex, choose, index)
    (; rows, cols, c, free, fixed, g)=cells
    n=length(g)-1
    start=zeros(Int, length(c))
    counts=zeros(Int, length(vertex))
    weight=0.0
    for i in fixed
        index, x=divrem(index, c[i]+1)
        start[i]=x
        counts[rows[i]]+=x
        counts[cols[i]]+=x
        weight+=choose[i][x+1]
    end
    weight+=sum(j->vertex[j][counts[j]+1], eachindex(counts))
    high(j) = isodd(index>>(j-1))
    corner=sum(start)+sum(j->high(j) ? c[free[j]] : 0, eachindex(free))
    # Take the slope near this corner, avoiding steep tangents at the
    # extremes. Maximize the intercept over every possible total.
    k=clamp(corner, n÷4, min(n-1, n-n÷4))
    tilt=g[k+2]-g[k+1]
    base=maximum(j->g[j+1]-tilt*j, 0:n)
    fixed_total=sum(start)
    tables=map(eachindex(free)) do j
        i=free[j]
        mid=c[i]÷2
        lo, hi=high(j) ? (mid+1, c[i]) : (0, mid)
        start[i]=lo
        shift(t, x) = vertex[t][counts[t]+1+x]-vertex[t][counts[t]+1]
        term(x) = choose[i][x+1]+shift(rows[i], x)+shift(cols[i], x)
        table=proposal_table!([term(x)+tilt*x for x in lo:hi])
        # Each corner gives a lower bound on the mass of its own box.
        (; table..., lower=term(high(j) ? hi : lo))
    end
    lower=weight+g[corner+1]+sum(t->t.lower, tables)
    upper=weight+base+tilt*fixed_total+sum(t->t.logmass, tables)
    return (; base, tilt, start, tables, upper, lower)
end

# If all shapes are small the Gamma draws can all round to zero. Boost
# each small shape by one and apply U^(1/a) on the log scale. A shared
# power of two keeps log(U)/a finite even for subnormal a.
function mixture_simplex!(rng, d)
    if minimum(d)<1
        s=sqrt(floatmin(Float64))
        for i in eachindex(d)
            a=d[i]
            d[i]=a<1 ? s*log(proposal_gamma(rng, a+1))+(s/a)*log1p(-rand(rng)) :
                 s*log(proposal_gamma(rng, a))
        end
        d .= exp.((d .- maximum(d)) ./ s)
    else
        d .= proposal_gamma.(Ref(rng), d)
    end
    d ./= sum(d)
    return d
end

function propose(rng, p::MixtureDrawPlan)
    (; m, α, β, v, cells, parts, regions)=p.plan
    (; rows, cols, c, g, free)=cells
    for _ in 1:10000
        i=choose_region(rng, regions.cdf)
        box=parts[i]
        x=copy(box.start)
        loss=regions.correction[i]
        for (j, a) in zip(free, box.tables)
            k=choose_region(rng, a.cdf)
            x[j]+=k-1
            loss+=a.correction[k]
        end
        s=sum(x)
        accept_ratio(rng, (g[s+1]-box.tilt*s)-box.base-loss) || continue
        φ=repeat(β, 1, 2)
        θ=repeat(α, 1, m)
        for i in eachindex(c)
            φ[rows[i], 1]+=x[i]
            φ[rows[i], 2]+=c[i]-x[i]
            θ[1, cols[i]-v]+=x[i]
            θ[2, cols[i]-v]+=c[i]-x[i]
        end
        for A in (φ, θ), d in eachcol(A)
            mixture_simplex!(rng, d)
        end
        return ordered_draw(p.order, named_draw(p.sites, θ, φ))
    end
    error("mixture proposal failed to accept a draw")
end
