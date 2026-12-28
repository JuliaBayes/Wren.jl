# For a wide Gaussian coefficient vector, condition on the part visible
# through the design. Keep all thin singular vectors, including zero modes.
# This never rounds a small but nonzero singular value to zero.
struct ProjectionConditional{M,A}
    weights::M
    basis::A
    site::Symbol
end

function predictor_sample(left, basis, w, x)
    C = (basis .* transpose(w .^ 2))*transpose(basis)
    if WD.within_compile()
        # Form L*x one column at a time without scalar indexing.
        z = zero.(x)
        for i in eachindex(x)
            column = C[:, i:i] ./ sqrt(sum(C[i:i, i:i]))
            z = z .+ vec(column) .* sum(x[i:i])
            C = C .- column * transpose(column)
        end
        return left*z
    end
    return left*(cholesky(Symmetric(C)).L*x)
end

function restore(original, c::ProjectionConditional, rng, values)
    w = WrenCore.return_value(c.weights, values)
    z = retained_value(values, c.site)
    B = c.basis .* transpose(w)
    L = cholesky(Symmetric(B*transpose(B))).L
    # Correct an independent prior draw only in the observed row space.
    x = randn(rng, size(B, 2))
    x .+= transpose(B)*(transpose(L)\(z-L\(B*x)))
    return WrenCore.parameters(original, merge(values, WrenCore.VarNamedTuple(; c.site=>x)))
end

# Only a product can move through the projection. The scale may itself
# be computed in a local let. Prove its sign and shape from positive
# inputs, without evaluating user code or inspecting function bodies.
function scale_shape(scope, x, dims)
    if x isa Symbol && haskey(dims, x)
        return dims[x]
    end
    v = fixed(scope, x)
    v isa Real && positive_scale(v) && return 0
    v isa Vector{Float64} && all(positive_scale, v) && return length(v)
    if calls(scope, x, sqrt, 1)
        return scale_shape(scope, x.args[2], dims)==0 ? 0 : nothing
    elseif unary_broadcast(x) && binding(scope, x.args[1])===sqrt
        return scale_shape(scope, only(x.args[2].args), dims)
    elseif isexpr(x, :call, 3)
        f, a, b=x.args
        n=scale_shape(scope, a, dims)
        n===nothing && return nothing
        f in (:^, :.^) && b===2 && return n
        f in (:.*, :*, :.+, :./) || return nothing
        m=scale_shape(scope, b, dims)
        m===nothing && return nothing
        f===:* && n!=0 && m!=0 && return nothing
        (m==0 || n==0 || m==n) && return max(n, m)
    end
    return nothing
end

function weight_product(scope, expr, dims, site)
    expr===site && return 1.0
    isexpr(expr, :call, 3) && first(expr.args)===:.* || return nothing
    _, a, b=expr.args
    WrenCore.occurs_in_expr(b, site) && ((a, b)=(b, a))
    scale_shape(scope, b, dims)===nothing && return nothing
    left = weight_product(scope, a, dims, site)
    return left===nothing ? nothing : :($left .* $b)
end

function coefficient_weights(scope, expr, dims, site, p)
    if isexpr(expr, :let, 2)
        first, body=expr.args
        isexpr(body, :block) || return nothing
        lines=filter(is_statement, body.args)
        isempty(lines) && return nothing
        for line in (first, lines[1:(end-1)]...)
            isexpr(line, :(=), 2) || return nothing
            name, rhs=line.args
            name isa Symbol &&
            name!==site &&
            !haskey(dims, name) &&
            !haskey(scope.args, name) &&
            !haskey(scope.writes, name) || return nothing
            size=scale_shape(scope, rhs, dims)
            size===nothing && return nothing
            dims[name]=size
        end
        w=weight_product(scope, last(lines), dims, site)
        w!==nothing && scale_shape(scope, w, dims)==p || return nothing
        return Expr(:let, first, Expr(:block, lines[1:(end-1)]..., w))
    end
    w=weight_product(scope, expr, dims, site)
    return w!==nothing && scale_shape(scope, w, dims)==p ? w : nothing
end

function projection_marginal(model, names)
    original=original_statements(model)
    # A live row covariance can cost more than sampling the long vector.
    # Reserve this change of coordinates for an explicitly requested site.
    length(names)==1 && any(s->s isa TrackedQuantity && s.always_evaluated, original) ||
        return nothing
    isempty(model.conditioned) && all(plain_argument, values(model.args)) || return nothing
    stmts=filter(is_statement, original)
    if last(stmts) isa ReturnStatement
        simple_argument(pop!(stmts).expr) || return nothing
    end
    filter!(s->!(s isa TrackedQuantity && !s.always_evaluated), stmts)
    length(stmts)>=4 || return nothing
    beta, pred, obs=stmts[(end-2):end]
    beta isa TrackedQuantity && pred isa TrackedQuantity && obs isa Batch || return nothing
    prefix=stmts[1:(end-3)]
    scope=analyze(model.mod, model.args, model.conditioned, prefix)
    scope===nothing && return nothing
    all(==(1), values(scope.writes)) && isdisjoint(keys(scope.writes), keys(model.args)) ||
        return nothing
    all(f->binding(scope, f)===getfield(Base, f), (:+, :*, :/, :^, :sqrt)) || return nothing
    for name in (beta.name, pred.name)
        haskey(scope.writes, name) || haskey(scope.args, name) || continue
        return nothing
    end
    expr=syntax(pred.expr)
    term, bias=split_intercept(scope, expr, nothing)
    calls(scope, term, *, 2) && last(term.args)===beta.name || return nothing
    X=fixed(scope, term.args[2])
    X isa Matrix{Float64} && all(isfinite, X) || return nothing
    n, p=size(X)
    0<n<p && (bias===nothing || (bias isa Symbol && parameter_shape(scope, bias)==())) ||
        return nothing
    data=observation(scope, obs)
    data!==nothing &&
    data.D===WD.BernoulliLogit &&
    length(data.y)==n &&
    length(data.args)==1 &&
    indexed(only(data.args), data.idx)===pred.name || return nothing
    dims=Dict{Symbol,Int}()
    lengths=Dict{Symbol,Int}()
    index=0
    for (i, s) in pairs(prefix)
        if isexpr(s, :(=), 2)
            dimensions(scope, last(s.args))==p || return nothing
            lengths[s.args[1]]=p
            continue
        end
        site=s isa IID ? s.tilde : s
        site isa Sample && site.lhs isa Symbol || return nothing
        width=s isa IID ? get(lengths, s.size, dimensions(scope, s.size)) : 0
        width in (0, p) || return nothing
        D=distribution(scope, site.rhs, WD.WrenDist)
        D===nothing && return nothing
        if D <: WD.PositiveUnivariateDist
            dims[site.lhs]=width
        elseif D===WD.Normal && width==p
            index==0 || return nothing
            index=i
        end
    end
    index>0 || return nothing
    sample=prefix[index].tilde
    site=sample.lhs
    names===(site,) && scope.uses[site]==1 && site!==bias || return nothing
    law=prior_law(scope, site_call(scope, sample))
    law isa WD.Normal && law.μ==0 && law.σ==1 || return nothing
    weights=coefficient_weights(scope, syntax(beta.expr), dims, site, p)
    weights===nothing && return nothing
    U, d, basis=svd(X)
    left=U .* transpose(d)
    A=permutedims(basis)
    prefix[index]=IID(sample, n)
    conditional=inference_model(
        model,
        scope,
        [prefix; ReturnStatement(weights)],
        :conditional,
    )
    draw=:($predictor_sample($(QuoteNode(left)), $(QuoteNode(A)), $weights, $site))
    value=bias===nothing ? draw : :($bias .+ $draw)
    forecast=TrackedQuantity(pred.name, value, true, Symbol[])
    reduced=inference_model(
        model,
        scope,
        [prefix; forecast; obs; ReturnStatement(nothing)],
        :marginal,
    )
    return reconstruction(model, reduced, ProjectionConditional(conditional, A, site))
end
