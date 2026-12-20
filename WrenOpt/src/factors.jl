# A short inner dimension lets each column share the same latent factors.
# Score entries as they are computed, without a matrix of fitted values.
function factor_rows(scope, expr, rhs, data, y)
    length(rhs.args) in (2, 3) || return nothing
    σ = length(rhs.args) == 3 ? last(rhs.args) : 1
    parameter_shape(scope, σ) == () || return nothing
    bias = nothing
    if isexpr(expr, :call, 3) && first(expr.args) === :.+
        _, expr, bias = expr.args
        parameter_shape(scope, bias) == (size(y, 1),) || return nothing
    end
    isexpr(expr, :call, 3) && binding(scope, first(expr.args)) === (*) || return nothing
    _, A, B = expr.args
    left, right = matrix_shape(scope, A), matrix_shape(scope, B)
    left === nothing && return nothing
    n, k = left
    # Wider products favor BLAS even when the intermediate uses more memory.
    n == size(y, 1) && 0 < k <= 2 && right == (k, size(y, 2)) || return nothing
    value = :($factor_score($data, $A, $B, $bias, $σ, $(Val(k))))
    guard = :($short_product($data, $A, $B, $bias, $k, $σ))
    return (; value, guard)
end

function short_product(y, A, B, bias, k, σ)
    return !WD.within_compile() &&
           wide_slope(A) &&
           wide_slope(B) &&
           (σ === 1 || wide_slope(σ)) &&
           size(A) == (size(y, 1), k) &&
           size(B) == (k, size(y, 2)) &&
           (bias === nothing || size(bias) == (size(y, 1),))
end

function factor_score(y, A, B, bias, σ, ::Val{K}) where {K}
    total = zero(promote_type(eltype(A), eltype(B)))
    for j in axes(y, 2)
        b = ntuple(k -> B[k, j], Val(K))
        for i in axes(y, 1)
            μ = zero(total)
            for k in 1:K
                μ += A[i, k] * b[k]
            end
            bias === nothing || (μ += bias[i])
            total += abs2((y[i, j] - μ) / σ) / 2
        end
    end
    z = zero(total)
    return length(y) * logdensityof(WD.Normal(z, σ), z) - total
end

# Recognize a single-use covariance factor. Its only consumer must be a
# Gaussian observation, since another caller can inspect the factor itself.
function gram_likelihood(scope, stmt, output, previous)
    site = stmt isa IID ? stmt.tilde : stmt
    site isa Observe && site.lhs isa Symbol || return stmt
    Y = fixed(scope, site.lhs)
    Y isa Matrix{Float64} || return stmt
    info = site_call(scope, stmt)
    info !== nothing &&
    info.D === WD.MvNormalScale &&
    info.shape == (size(Y, 2),) &&
    length(info.rhs.args) == 3 || return stmt
    _, μ, L = info.rhs.args
    prior = output[previous]
    name, access = prior.args
    name isa Symbol &&
    name === L &&
    scope.writes[name] == 1 &&
    scope.uses[name] == 2 &&
    parameter_shape(scope, μ) == (size(Y, 1),) || return stmt
    isexpr(access, :., 2) && last(access.args) == QuoteNode(:L) || return stmt
    factor = first(access.args)
    isexpr(factor, :call, 2) && binding(scope, first(factor.args)) === cholesky ||
        return stmt
    sym = last(factor.args)
    isexpr(sym, :call, 2) && binding(scope, first(sym.args)) === Symmetric || return stmt
    cov = last(sym.args)
    isexpr(cov, :call, 3) && binding(scope, first(cov.args)) === (+) || return stmt
    _, product, shift = cov.args
    isexpr(product, :call, 3) &&
    binding(scope, first(product.args)) === (*) &&
    isexpr(shift, :call, 3) &&
    binding(scope, first(shift.args)) === (*) &&
    binding(scope, last(shift.args)) === I || return stmt
    _, left, X = product.args
    X isa Symbol &&
    X !== L &&
    (
        is_call(scope, left, transpose, X) ||
        is_call(scope, left, adjoint, X) ||
        (isexpr(left, Symbol("'"), 1) && only(left.args) === X)
    ) || return stmt
    d = fixed(scope, shift.args[2])
    d isa Float64 && isfinite(d) && d > 0 || return stmt
    guard = :($small_gram($X, $(size(Y, 1)), $d))
    value = :($gram_score($(site.lhs), $μ, $X, $d))
    reduced = WrenExpr(:block, Any[AddLogLikelihood(site.name, value), site.lhs])
    output[previous] = Rewrite(prior, OtherStatement(nothing), scope, guard)
    return Rewrite(stmt, reduced, scope, guard)
end

function small_gram(X, n, d)
    X isa AbstractMatrix && wide_slope(X) && size(X, 2) == n && 0 < 2 * size(X, 1) < n ||
        return false
    WD.within_compile() && return size(X, 1) <= 8
    return X isa Matrix && d > sqrt(eps(Float64)) * sum(abs2, X)
end

# The determinant lemma and a ridge solve replace the n by n factorization
# by a k by k one. Use the residual norm to avoid cancellation near a fit.
function gram_score(Y, μ, X, d)
    n, m = size(Y)
    scale = sqrt(d)
    A = X ./ scale
    R = (Y .- μ) ./ scale
    WD.within_compile() && return projected_score(A, R, d)
    F = cholesky(Symmetric(A * transpose(A) + I))
    B = F \ (A * R)
    ss = sum(abs2, R .- transpose(A) * B) + sum(abs2, B)
    logdet = n * log(d) + 2 * sum(log, diag(F.L))
    return -(m * (n * WD.log2π + logdet) + ss) / 2
end

# The same ridge problem is least squares on [A'; I] with response [R; 0].
# Project one column at a time on array backends. Its squared length gives
# the next determinant factor, using only differentiable array operations.
function projected_score(A, R, d)
    n, m = size(R)
    k = size(A, 1)
    panel = vcat(hcat(transpose(A), R), hcat(Matrix{Float64}(I, k, k), zeros(k, m)))
    logdet = n * log(d)
    for i in 1:k
        x = panel[:, 1:1]
        rest = panel[:, 2:end]
        length2 = sum(abs2, x)
        logdet += log(length2)
        panel = rest .- x * ((transpose(x) * rest) ./ length2)
    end
    return -(m * (n * WD.log2π + logdet) + sum(abs2, panel)) / 2
end
