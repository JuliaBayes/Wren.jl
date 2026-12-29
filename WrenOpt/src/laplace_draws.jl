# Integrate the Gaussian coefficients first. Of the remaining Laplace
# slopes, draw strongly measured ones from a Gaussian regression. Tilt
# the others towards the data while keeping both exponential tails.
struct LaplaceDrawPlan{O,S,P} <: JointProposal
    order::O
    sites::S
    plan::P
end

function laplace_draw_plan(graph, i, obs)
    (; scope, priors, stmts) = graph
    blocks = NamedTuple[]
    regression_block!(graph, i, obs, (), copy(stmts), blocks, Set{Symbol}()) ||
        return nothing
    block = only(blocks)
    length(block.keep)==1 || return nothing
    β, σ = only(block.keep), block.σ
    haskey(priors, σ) && length(block.take)+2==length(priors) || return nothing
    slopes, noise = priors[β], priors[σ]
    slopes.D===WD.Laplace &&
    slopes.shape isa Tuple{Int} &&
    noise.D===WD.HalfNormal &&
    noise.shape==() || return nothing
    d, law = prior_law(scope, slopes), prior_law(scope, noise)
    d isa WD.Laplace && law isa WD.HalfNormal && d.μ==law.μ==0 || return nothing
    all(x -> sqrt(floatmin(Float64)) <= x <= sqrt(floatmax(Float64)), (d.b, law.σ)) ||
        return nothing
    p=laplace_proposal(block.score, only(slopes.shape), Float64(d.b), Float64(law.σ))
    p===nothing && return nothing
    # Check before cancellation of opposite terms in the predictor.
    # Either the Laplace slope or an integrated Gaussian coefficient can
    # hide the other term at the fitted noise scale.
    bound = block.bound/min(1.0, sqrt(p.x))
    all(x -> small_design(x, bound), (d.b, block.μ, block.τ)) || return nothing
    return LaplaceDrawPlan(
        source_order(priors),
        Val((β, σ, block.take...)),
        (; p..., block),
    )
end

# Completing the square at y-σ²d moves X'd into the Laplace exponents.
# Minimize the log proposal mass, with a small barrier for the slopes
# that will use a Gaussian proposal. Any feasible d gives a valid bound.
function laplace_tilt(X, y, x, A, d)
    w = ones(size(X, 2))
    w[A] .= 0.001
    function loss(d)
        l = X'*d
        maximum(abs, l)<1 || return Inf
        return x*dot(d, d)/2-dot(y, d)-dot(w, log1p.(-l .^ 2))
    end
    for _ in 1:40
        l=X'*d
        h=1 .- l .^ 2
        g=x*d-y+X*(2w .* l ./ h)
        norm(g)<1e-10 && break
        H=x*I+X*Diagonal(2w .* (1 .+ l .^ 2) ./ h .^ 2)*X'
        all(isfinite, H) || break
        f=cholesky(Symmetric(H); check=false)
        issuccess(f) || break
        step=f \ g
        base, t=loss(d), 1.0
        descent=dot(g, step)
        descent<=1e-12*max(1.0, abs(base)) && break
        while t>eps() && !(loss(d-t*step) <= base-1e-4*t*descent)
            t/=2
        end
        t>eps() || break
        d -= t*step
    end
    return d
end

function laplace_proposal(s, q, width, noise)
    (; d, B, tail, n)=s
    # Limit the dense pivot search. Exact fits can have an improper
    # posterior at zero noise, even if QR leaves a small roundoff error.
    0<q<=64 && size(tail)==(q+1, q+1) && n>length(d)+q+1 || return nothing
    minimum(d)>n*eps()*maximum(d) || return nothing
    residual=abs(tail[end, end])
    residual>n*eps()*hypot(norm(view(B, :, q+1)), norm(view(tail, :, q+1))) ||
        return nothing
    X=width .* tail[1:q, 1:q]
    y=tail[1:q, end]
    x=residual^2/(n-length(d)-q-1)
    floatmin(Float64)<=x<floatmax(Float64) && all(isfinite, X) || return nothing

    # Compare the Gaussian width along the residual column with the
    # mass of a tilted Laplace. Choose a pivot only if it saves mass.
    active, rest = Int[], collect(1:q)
    tilt=zero(y)
    while !isempty(rest)
        tilt=laplace_tilt(X, y, x, active, tilt)
        l=X'*tilt
        Z=isempty(active) ? X[:, rest] : qr!(X[:, active]).Q'*X[:, rest]
        cost, i=findmin([
            sqrt(2π*x)*(1-l[j]^2)/(2norm(view(Z, (length(active)+1):q, i))) for
            (i, j) in pairs(rest)
        ])
        cost<1 || break
        push!(active, popat!(rest, i))
    end
    k=(n-length(d)-length(active)-1)/2
    for _ in 1:3
        x=residual^2/(2k-x*dot(tilt, tilt))
        floatmin(Float64)<=x<floatmax(Float64) || return nothing
        tilt=laplace_tilt(X, y, x, active, tilt)
    end
    l=X'*tilt
    maximum(abs, l)<1 || return nothing
    a, b, D=residual^2/(2x), x*dot(tilt, tilt)/2, dot(tilt, y)
    iszero(b) && !iszero(D) && return nothing
    c=max(D, 2b)
    r=iszero(b) ? 1.0 : c/(2b)
    shape, rate=k-c, a+b-c
    shape>2 && positive_scale(rate) && isfinite(r) || return nothing
    order=[active; rest]
    F=qr!(X[:, order])
    Q=F.Q
    M=F.R[:, invperm(order)]
    R=UpperTriangular(M[1:length(active), active])
    all(t->abs(t)>q*eps()*norm(X), diag(R)) || return nothing
    p=(;
        width,
        noise,
        active,
        rest,
        l,
        M,
        R,
        y=Q'*y,
        tilt=Q'*tilt,
        x,
        b,
        D,
        r,
        c,
        shape,
        rate,
    )
    floor=laplace_floor(p, s)*exp(-2*64eps(Float64)^(2/3))
    0.002<=floor<=1 || return nothing
    return (; p..., floor)
end

# Jensen gives a lower bound on the integrated target for any Gaussian
# distribution on the slopes and independent inverse Gamma on σ². Newton
# updates improve that bound. They never substitute for the exact draw.
function laplace_floor(p, s)
    (; active, rest, M, y, x, D, b, c, shape, rate, width, R, noise, l)=p
    η=(s.n-length(s.d)-1)/2
    q=length(l)
    G=M'M/x
    t=zeros(q)
    sd=ones(q)
    F=Matrix{Float64}(I, q, q)
    # First and second derivatives of E|z| for a Normal with mean t.
    for _ in 1:8
        w=sqrt(2/π) .* exp.(-0.5 .* abs2.(t ./ sd)) ./ sd
        h=1 .- WD.erfc.(t ./ (sqrt(2) .* sd))
        C=Symmetric(G+Diagonal(w))
        all(isfinite, C) || return 0.0
        L=cholesky(C; check=false)
        issuccess(L) || return 0.0
        t .-= L \ (M'*(M*t-y)/x+h)
        F=inv(L.U)
        sd .= vec(sqrt.(sum(abs2, F; dims=2)))
    end
    # F*F' is the covariance. Integrate the residual quadratic and
    # retain a lower bound on the projected Gaussian likelihood.
    scale=(s.tail[end, end]^2+sum(abs2, y-M*t)+sum(abs2, M*F))/(2x)
    e=x*scale/(η-1)
    w=sqrt(2/π) .* exp.(-0.5 .* abs2.(t ./ sd))
    h=1 .- WD.erfc.(t ./ (sqrt(2) .* sd))
    entropy=sum(log, diag(F))+q*(1+log(2π))/2
    penalty=dot(h, t)+dot(w, sd)+e/(2noise^2)
    P=width .* s.B[:, 1:q] ./ s.d
    penalty+=(sum(log1p, e ./ s.d .^ 2)+sum(abs2, P*t-s.B[:, end] ./ s.d)+sum(abs2, P*F))/2
    offset=D-2b+c+sum(z->log(abs(z)), diag(R); init=0.0)-length(rest)*log(2) -
           length(active)/2*log(2π*x)+sum(j->log1p(-l[j]^2), rest; init=0.0)
    return exp(
        offset+WD.loggamma(η)-η*log(scale)-WD.loggamma(shape)+shape*log(rate)+entropy-penalty,
    )
end

# v=x/σ² and m=min(1,rv). Above 1/r the positive correction is
# b*(v-1)^2/v <= 2rb*(v-1-log(v)). Below 1/r the uncorrected exponent
# is affine and the full correction increases up to the boundary.
function propose(rng, model::LaplaceDrawPlan)
    p=model.plan
    (; active, rest, l, M, R, y, tilt, x, b, D, r, c, shape, rate, block)=p
    z=similar(l)
    residual=similar(y)
    u=view(residual, 1:length(active))
    for _ in 1:50000
        v=proposal_gamma(rng, shape)/rate
        positive_scale(v) || continue
        σ=sqrt(x/v)
        m=min(1.0, r*v)
        shift=x*min(r, 1/v)
        ratio=(1-m)*D+b*(m*min(r, 1/v)+v-2)-c*(v-1-log(v))-(σ/p.noise)^2/2
        residual .= y .- shift .* tilt
        # With pivoted columns the last slope finishes the last
        # residual. Charge each row immediately. Every term still
        # to come can only lower the acceptance probability.
        threshold=log(rand(rng))+64eps(Float64)^(2/3)
        for h in reverse(eachindex(rest))
            j=rest[h]
            row=length(active)+h
            t=m*l[j]
            z[j]=-log1p(-rand(rng))/(2rand(rng)<1+t ? 1-t : -1-t)
            for i in 1:row
                residual[i]-=z[j]*M[i, j]
            end
            m<1 && (ratio+=log((1-l[j]^2)/(1-t^2)))
            ratio-=(residual[row]/σ)^2/2
            ratio<=threshold && break
        end
        ratio<=threshold && continue
        for i in eachindex(u)
            u[i]+=σ*randn(rng)
        end
        isempty(active) || ldiv!(R, u)
        for (i, j) in pairs(active)
            z[j]=u[i]
            ratio-=abs(z[j])-m*l[j]*z[j]
        end
        ratio<=threshold && continue
        ratio<=64eps(Float64)^(2/3) ||
            throw(ArgumentError("proposal does not bound the posterior"))
        # The remaining correction is nonpositive. Evaluate it only
        # after the cheaper test succeeds.
        δ=p.width .* z
        projected=block.score.B*augmented_slopes(δ)
        penalty=0.0
        for (h, t) in zip(block.score.d, projected)
            penalty+=(log1p((σ/h)^2)+(t/hypot(h, σ))^2)/2
        end
        accept_ratio(rng, -penalty) || continue
        gaussian=conditional_coefficients(block, rng, σ, projected)
        return ordered_draw(model.order, named_draw(model.sites, δ, σ, gaussian...))
    end
    error("Laplace regression proposal failed to accept a draw")
end
