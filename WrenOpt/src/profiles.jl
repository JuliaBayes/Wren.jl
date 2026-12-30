# A scalar response function can remain opaque. Its broadcast still
# computes the profile once per proposal. The rows below that call read
# a group amplitude, a fixed exposure and an entry of the profile.
function profile_binding(stmt)
    if stmt isa TrackedQuantity && stmt.always_evaluated
        return stmt.name, syntax(stmt.expr)
    elseif isexpr(stmt, :(=), 2) && first(stmt.args) isa Symbol
        return first(stmt.args), syntax(last(stmt.args))
    end
    return nothing, nothing
end

function profile_terms(model, stmts; aggressive=false)
    lastobs=findlast(s -> s isa Batch, stmts)
    lastobs===nothing && return nothing
    i=previous_statement(stmts, lastobs)
    i===nothing && return nothing
    width, scale=profile_binding(stmts[i])
    isexpr(scale, :call, 3) && first(scale.args)===:.* || return nothing
    j=previous_statement(stmts, i)
    j===nothing && return nothing
    pred, expr=profile_binding(stmts[j])
    shared=isexpr(expr, :., 2)
    if shared
        k=j
        j=i
        i=nothing
        pred, expr=width, scale
        width=nothing
    else
        isexpr(expr, :call, 3) && first(expr.args)===:.* || return nothing
        k=previous_statement(stmts, j)
        k===nothing && return nothing
    end
    curve, response=profile_binding(stmts[k])
    isexpr(response, :., 2) && isexpr(last(response.args), :tuple) || return nothing
    isempty(model.conditioned) || return nothing
    for s in view(stmts, (lastobs+1):length(stmts))
        s isa LineNumberNode && continue
        (
            s isa ReturnStatement && (s.expr === nothing || simple_argument(s.expr)) ||
            s isa TrackedQuantity && !s.always_evaluated
        ) || return nothing
        x=syntax(s)
        WrenCore.occurs_in_expr(x, pred) && return nothing
        !shared && WrenCore.occurs_in_expr(x, width) && return nothing
    end

    # Only the time vector can reach the broadcast by reference. Its
    # other inputs are scalars. Check for aliases below.
    prefix=filter(is_statement, stmts[1:(k-1)])
    for stmt in prefix
        site=stmt isa IID ? stmt.tilde : stmt
        site isa Sample && site.lhs isa Symbol || return nothing
    end
    scope=analyze(
        model.mod,
        model.args,
        model.conditioned,
        prefix;
        partial=true,
        aggressive,
    )
    scope===nothing && return nothing
    all(==(1), values(scope.writes)) && isdisjoint(keys(scope.writes), keys(model.args)) ||
        return nothing
    labels=shared ? (curve, pred) : (curve, pred, width)
    allunique(labels) &&
    isdisjoint(labels, keys(scope.args)) &&
    isdisjoint(labels, keys(scope.writes)) || return nothing
    f=first(response.args)
    fn=f isa Symbol && haskey(scope.args, f) ? scope.args[f] : binding(scope, f)
    fn isa Function && Base.issingletontype(typeof(fn)) && binding(scope, :*)===(*) ||
        return nothing
    all(a -> a===fn || plain_argument(a), values(scope.args)) || return nothing
    args=last(response.args).args
    isempty(args) && return nothing
    times=fixed(scope, first(args))
    times isa Vector || return nothing
    all(x->parameter_shape(scope, x)==(), Iterators.drop(args, 1)) || return nothing

    obs=observation(scope, stmts[lastobs])
    obs!==nothing &&
    !(obs.idx in labels) &&
    obs.site isa Observe &&
    obs.D===WD.Normal &&
    length(obs.args)==2 &&
    indexed(obs.args[1], obs.idx)===pred || return nothing
    _, product, profile=expr.args
    isexpr(product, :ref, 2) &&
        first(product.args)===curve &&
        ((product, profile)=(profile, product))
    isexpr(profile, :ref, 2) && first(profile.args)===curve || return nothing
    if shared
        noise=last(obs.args)
        isexpr(product, :ref, 2) || return nothing
        amp, group=product.args
        area=nothing
    else
        indexed(last(obs.args), obs.idx)===width || return nothing
        _, noise, e=scale.args
        isexpr(noise, :ref) && ((noise, e)=(e, noise))
        isexpr(e, :ref, 2) && isexpr(product, :call, 3) && first(product.args)===:.* ||
            return nothing
        _, u, v=product.args
        u==e && ((u, v)=(v, u))
        v==e || return nothing
        exposure, group=e.args
        amp=indexed(u, group)
        area=fixed(scope, exposure)
        area isa Vector{<:Union{Int,Float64}} && all(a->1e-40<=a<=1e40, area) ||
            return nothing
    end
    noise!==obs.idx && sampled_scale(scope, noise) || return nothing
    amp isa Symbol && haskey(scope.samples, amp) || return nothing
    shape=parameter_shape(scope, amp)
    shape isa Tuple{Int} && (shared || shape==size(area)) || return nothing
    rows=fixed(scope, group)
    index=fixed(scope, last(profile.args))
    y=obs.y
    rows isa Vector{Int} &&
    index isa Vector{Int} &&
    length(rows)==length(index)==length(y) &&
    y isa Vector{<:Union{Int,Float64}} &&
    all(isfinite, y) &&
    all(r -> 1<=r<=only(shape), rows) &&
    all(t -> checkbounds(Bool, times, t), index) || return nothing
    # A custom broadcast can write through its array argument. No
    # cached response or index may share storage with that array.
    any(x->Base.mightalias(times, x), (rows, index, y)) && return nothing
    !shared && Base.mightalias(times, area) && return nothing
    factor=shared ? nothing : Float64.(area[rows])
    constant=-length(y)*WD.log2π/2 - (shared ? 0.0 : sum(log, factor))
    grid=profile_grid(rows, index, y, factor, only(shape))
    data=(; y, rows, index, factor, constant, grid)
    term=AddLogLikelihood(
        obs.site.name,
        :($profile_score($(QuoteNode(data)), $curve, $amp, $noise)),
    )
    return (; scope, prefix, amp, curve, noise, data, k, j, i, lastobs, term)
end

function profile_score(d, g, a, σ)
    (; y, rows, index, factor, constant)=d
    if WD.within_compile()
        if factor===nothing
            return batch_normal_score(sum(abs2, y .- a[rows] .* g[index]), σ, length(y))
        end
        z=(y .- a[rows] .* factor .* g[index]) ./ (σ .* factor)
        return constant-length(y)*log(σ)-sum(abs2, z)/2
    end
    # For a common schedule the cross term is a single matrix-vector
    # product. Use the original residual if the norms nearly cancel.
    if d.grid !== nothing &&
       g isa Vector{Float64} &&
       a isa AbstractVector{Float64} &&
       σ isa Float64
        (; schedule, Y, energy)=d.grid
        x=g[schedule]
        aa, xx=sum(abs2, a), sum(abs2, x)
        if aa>=floatmin(Float64) && xx>=floatmin(Float64)
            scale=energy+aa*xx
            residual=scale-2dot(Y*a, x)
            if floatmin(Float64)<scale<Inf && residual>1e-4*scale && isfinite(residual)
                factor===nothing && return batch_normal_score(residual, σ, length(y))
                return constant-length(y)*log(σ)-(residual/σ)/σ/2
            end
        end
    end
    total=zero(eltype(a))+zero(eltype(g))
    for i in eachindex(y)
        e=factor===nothing ? 1.0 : factor[i]
        μ=a[rows[i]]*e*g[index[i]]
        # BatchedNormal scales the sum of squares only for shared noise.
        residual=y[i]-μ
        total+=abs2(factor===nothing ? residual : residual/(σ*e))
    end
    factor===nothing && return batch_normal_score(total, σ, length(y))
    return constant-length(y)*log(σ)-total/2
end

function profile_inputs(g, a, s)
    return !WD.within_compile() &&
           g isa Vector{Float64} &&
           a isa AbstractVector{Float64} &&
           s isa Float64 &&
           1e-100<s<1e100
end

function rewrite_profile(p, original)
    output=copy(original)
    (; scope, amp, curve, noise, i, j, lastobs, term)=p
    guard=:($profile_inputs($curve, $amp, $noise))
    for pos in (i, j)
        pos===nothing && continue
        s=original[pos]
        # Tracked expressions still run when reporting results.
        skip=s isa TrackedQuantity ? WrenExpr(:(=), Any[s.name, nothing]) :
             OtherStatement(nothing)
        output[pos]=Rewrite(s, skip, scope, guard)
    end
    output[lastobs]=Rewrite(original[lastobs], term, scope, guard)
    return output
end

# The common log location has a Normal prior. After integrating it,
# the covariance is s²I + τ²11'. The group contrasts and grand mean
# have different variances, so no dense factorization is needed.
struct ProfileAmplitudes{D,S,V} <: WD.MultivariateDist
    parent::D
    s::S
    shift::V
end

# This norm only chooses the origin of the sampling coordinates. Cap
# each term before squaring so even a full vector has a finite sum.
profile_square(x) = abs2(clamp(1.0*x, -1e140, 1e140))

function profile_amplitudes(parent, s, σ, g, n, data)
    # The likelihood measures the product of the amplitude and the
    # profile norm. Include a reference error for groups with no data.
    # Only the shift depends on the reference. Limit its squared norm
    # to the normal range without restricting the model's parameters.
    ref=log(σ)-parent.μ
    base=exp(clamp(2ref, log(floatmin(Float64)), log(1e280)))
    if data.grid!==nothing
        h=fill(base + sum(profile_square, g[data.grid.schedule]), n)
    elseif WD.within_compile()
        h=base .+ vec(
            sum(
                (1:n .== permutedims(data.rows)) .*
                permutedims(profile_square.(g[data.index]));
                dims=2,
            ),
        )
    else
        h=fill(base+zero(eltype(g)), n)
        for i in eachindex(data.rows)
            h[data.rows[i]]+=profile_square(g[data.index[i]])
        end
    end
    return ProfileAmplitudes(parent, s, log.(h) ./ 2)
end

Base.size(d::ProfileAmplitudes) = size(d.shift)
function Base.rand(rng::WrenCore.AbstractRNG, d::ProfileAmplitudes)
    return rand(rng, WrenCore.iid(WD.LogNormal(rand(rng, d.parent), d.s), length(d.shift)))
end

function WrenCore.logdensityof(d::ProfileAmplitudes, x::AbstractVector)
    size(x)==size(d) || throw(DimensionMismatch("invalid group count"))
    return WD.select(
        all(a->isfinite(a) & (a>0), x),
        () -> begin
            k=length(x)
            a=log.(x)
            origin=series_entry(a, 1)
            offset=sum(v -> v-origin, a)/k
            r=hypot(d.s, sqrt(k)*d.parent.σ)
            q=sum(v -> abs2(((v-origin)-offset)/d.s), a)+k*abs2(
                ((origin-d.parent.μ)+offset)/r,
            )
            -(q+k*WD.log2π)/2-(k-1)*log(d.s)-log(r)-sum(a)
        end,
        () -> -Inf,
    )
end

Plaice.vec_length(d::ProfileAmplitudes) = length(d.shift)
Plaice.unconstrained_vec_length(d::ProfileAmplitudes) = length(d.shift)
Plaice.optic_vec(d::ProfileAmplitudes) =
    Plaice.optic_vec(WrenCore.iid(WD.Normal(), length(d.shift)))
Plaice.unconstrained_optic_vec(d::ProfileAmplitudes) = Plaice.optic_vec(d)
Plaice.from_unconstrained_vec(d::ProfileAmplitudes) = Restore(d)
Plaice.to_unconstrained_vec(d::ProfileAmplitudes) = Standardize(d)
function Plaice.with_logabsdet_jacobian(
    t::Standardize{<:ProfileAmplitudes},
    x::AbstractVector,
)
    a=log.(x)
    return a .+ t.dist.shift, -sum(a)
end
function Plaice.with_logabsdet_jacobian(t::Restore{<:ProfileAmplitudes}, z::AbstractVector)
    a=z .- t.dist.shift
    return restored_vector(z, exp.(a)), sum(a)
end

struct ProfileConditional{O,S,D,P}
    order::O
    sites::S
    parent::D
    fit::P
end
function restore(original, c::ProfileConditional{O,Val{sites}}, rng, values) where {O,sites}
    μ, s, amp=sites
    if c.fit!==nothing
        fit=WrenCore.return_value(c.fit, values)
        m=rand(rng, WD.Normal(fit.center, fit.width))
        a=fit.offset .+ fit.weight .* m .+ fit.sd .* randn(rng, length(fit.offset))
        return ordered_draw(c.order, merge(values, named_draw(Val((μ, amp)), m, a)))
    end
    a=values[WrenCore.VarName{amp}()]
    width=values[WrenCore.VarName{s}()]/sqrt(length(a))
    origin=log(first(a))
    stats=(; origin, offset=sum(v->log(v)-origin, a)/length(a), width, peak=0.0)
    law=first(update(c.parent, stats))
    return ordered_draw(c.order, merge(values, named_draw(Val((μ,)), rand(rng, law))))
end

# A precise observation can cancel the prior mean in the usual
# innovation update. In that case use its mean y/x directly. Otherwise
# keep x in the numerator, including when the curve is zero.
function profile_update(a, t, x, σ, h, y)
    w=x*t/h
    precise=abs(x*t)>σ
    gain=w*ifelse(precise, w, t)
    return (σ/h)^2*a+gain*(y/ifelse(precise, x, h))
end

# Given the population mean m, group j has a Normal amplitude with
# mean offset[j] + weight[j]*m. First update m with the predictive
# distribution of one reading. Then condition that group's amplitude
# on the reading at fixed m. No large fitted residual is subtracted.
function profile_fit(parent, s, σ, g, n, data)
    (; rows, index, observed)=data
    z=zero(s+σ+1.0*series_entry(g, 1))
    center=parent.μ+z
    width=parent.σ+z
    offset=fill(z, n)
    weight=fill(one(z), n)
    sd=fill(s+z, n)
    score=data.constant+z
    for i in eachindex(rows)
        j=rows[i]
        x=1.0*series_entry(g, index[i])
        c, d, u=series_entry(offset, j), series_entry(weight, j), series_entry(sd, j)
        v=hypot(σ, x*u)
        r=observed[i]-x*c
        b=x*d
        h=hypot(v, b*width)
        e=(r-b*center)/h
        score-=log(h)+abs2(e)/2
        center=profile_update(center, width, b, v, h, r)
        width*=v/h
        c=profile_update(c, u, x, σ, v, observed[i])
        d*=(σ/v)^2
        u*=σ/v
        if WD.within_compile()
            at=(1:n) .== j
            offset=ifelse.(at, c, offset)
            weight=ifelse.(at, d, weight)
            sd=ifelse.(at, u, sd)
        else
            offset[j], weight[j], sd[j]=c, d, u
        end
    end
    return (; center, width, weight, offset, sd, score)
end

# On a shared schedule, rotate groups into a normalized mean and
# n-1 contrasts. Only the mean sees the population effect. The
# contrasts need at most one triangular factor the size of the schedule.
function profile_grid(rows, index, y, factor, n)
    t, r=divrem(length(rows), n)
    iszero(r) && 0<t<n || return nothing
    key=i->(rows[i], index[i])
    ids=eachindex(rows)
    order=issorted(ids; by=key) ? ids : sortperm(ids; by=key)
    schedule=index[order[1:t]]
    for (i, k) in pairs(order)
        j, v=divrem(i-1, t)
        rows[k]==j+1 && index[k]==schedule[v+1] || return nothing
    end
    normalized=factor===nothing ? Float64.(y[order]) : y[order] ./ factor[order]
    all(isfinite, normalized) || return nothing
    return (; schedule, Y=reshape(normalized, t, n), energy=sum(abs2, normalized))
end

profile_panel(::Nothing) = nothing
function profile_panel(grid)
    (; schedule, Y)=grid
    t=length(schedule)
    origin, offset, R=panel_contrasts(Y)
    all(isfinite, offset) && all(isfinite, R) || return nothing
    means=(; rows=ones(Int, t), index=schedule, observed=origin+offset, constant=0.0)
    return (; schedule, origin, offset, R), (; means, Y)
end

# The population mean only sees the mean response. All groups have
# the same conditional variance. One matrix product recovers their
# distinct conditional locations.
function profile_panel_fit(parent, s, σ, g, n, panel)
    (; means, Y)=panel
    fit=profile_fit(parent, s/sqrt(n), σ/sqrt(n), g, 1, means)
    x=1.0 .* g[means.index]
    v=hypot(σ, s*norm(x))
    offset=(transpose(Y)*(x .* s ./ v)) .* s ./ v
    return (; fit.center, fit.width, weight=(σ/v)^2, offset, sd=s*(σ/v))
end

profile_integral(args...) = profile_fit(args...).score
function profile_panel_score(parent, s, σ, g, n, constant, panel)
    (; schedule, origin, offset, R)=panel
    scale=sqrt(n)
    a=parent.μ
    t=hypot(s, scale*parent.σ)
    u=s
    z=zero(s+σ+1.0*series_entry(g, 1))
    b=fill(z, length(schedule))
    score=constant+z
    for i in eachindex(schedule)
        x=1.0*series_entry(g, schedule[i])
        h=hypot(σ, x*t)
        e=((origin[i]-x*a)+offset[i])/h
        a=profile_update(a, t, x, σ, h, origin[i]+offset[i])
        t*=σ/h
        v=hypot(σ, x*u)
        score-=log(h)+(n-1)*log(v)+n*abs2(e)/2
        if WD.within_compile()
            residual=(R[:, i] .- x .* b) ./ v
            score-=sum(abs2, residual)/2
            b=profile_update.(b, u, x, σ, v, R[:, i])
        else
            for j in 1:i
                r=(R[j, i]-x*b[j])/v
                score-=abs2(r)/2
                b[j]=profile_update(b[j], u, x, σ, v, R[j, i])
            end
        end
        u*=σ/v
    end
    return score
end

function profile_marginal(model, names)
    length(names)<=2 || return nothing
    stmts=original_statements(model)
    p=profile_terms(model, stmts)
    p===nothing && return nothing
    (; scope, prefix, amp, curve, noise, data, k, term)=p
    child=scope.samples[amp]
    info=site_call(scope, child)
    info!==nothing && info.D in (WD.LogNormal, WD.Normal) && length(info.rhs.args)==3 ||
        return nothing
    _, μ, s=info.rhs.args
    isempty(names) ||
        names===(info.D===WD.Normal ? (μ, amp) : (μ,)) ||
        (info.D===WD.Normal && names===(amp, μ)) ||
        return nothing
    sampled_scale(scope, s) && haskey(scope.samples, μ) || return nothing
    parent=scope.samples[μ]
    prior=site_call(scope, parent; inference=true)
    prior!==nothing && prior.D===WD.Normal && prior.shape==() || return nothing
    law=prior_law(scope, prior)
    law isa WD.Normal && WD.masstype(law, 0)===Float64 || return nothing
    law = WD.Normal(Float64(law.μ), Float64(law.σ))
    scope.uses[μ]==2 && scope.uses[amp]==1 || return nothing
    WrenCore.occurs_in_expr(syntax(stmts[k]), μ) && return nothing
    # The profile and noise must be available before choosing coordinates.
    # All other draws are independent of this group and its parent.
    order=Tuple(x isa IID ? x.tilde.lhs : x.lhs for x in prefix)
    filter!(x->x!==parent && x!==child, prefix)
    push!(prefix, WrenExpr(:(=), Any[curve, last(profile_binding(stmts[k]))]))
    n=only(info.shape)
    inputs=(QuoteNode(law), s, noise, curve, n)
    fit=nothing
    if info.D===WD.Normal
        panel=profile_panel(data.grid)
        if panel===nothing
            observed=data.factor===nothing ? Float64.(data.y) : data.y ./ data.factor
            all(isfinite, observed) || return nothing
            rows=QuoteNode((; data.rows, data.index, observed, data.constant))
            expr=:($profile_fit($(inputs...), $rows))
            score=:($profile_integral($(inputs...), $rows))
        else
            expr=:($profile_panel_fit($(inputs...), $(QuoteNode(last(panel)))))
            score=:($profile_panel_score(
                $(inputs...),
                $(QuoteNode(data.constant)),
                $(QuoteNode(first(panel))),
            ))
        end
        fit=inference_model(model, scope, [prefix; ReturnStatement(expr)], :conditional)
        term=AddLogLikelihood(term.name, score)
    else
        push!(
            prefix,
            WrenCore._with_rhs(
                info.site,
                :($profile_amplitudes($(inputs...), $(QuoteNode(data)))),
            ),
        )
    end
    small=inference_model(model, scope, [prefix; term; ReturnStatement(nothing)], :marginal)
    return reconstruction(
        model,
        small,
        ProfileConditional(Val(order), Val((μ, s, amp)), law, fit),
    )
end
