"""
    CategoricalLogit(logits)

Categorical distribution over `1:length(logits)` with probability vector `softmax(logits)`.
`logits` does not need to be normalised.

**Customised batched implementations**: Yes
"""
struct CategoricalLogit{V<:AbstractVector{<:Number}} <: DiscreteUnivariateDist
    logits::V
end

Base.eltype(::Type{CategoricalLogit{V}}) where {V} = float(eltype(V))

# `log(softmax(l)[x]) = l[x] - logsumexp(l)`. The logsumexp is computed in two passes (find
# the maximum, then sum the shifted exponentials), which is faster than the one-pass
# streaming version in LogExpFunctions.
@inline function DensityInterface.logdensityof(d::CategoricalLogit, x::Number)
    T = masstype(d, x)
    l = d.logits
    K = length(l)
    valid = isinteger(x) & (1 <= x) & (x <= K)
    return if within_compile()
        H = (1:K) .== x
        m = maximum(l)
        lse = m + log(sum(exp.(l .- m)))
        lx = sum(l .* H)
        convert(T, ifelse(valid, lx - lse, convert(T, -Inf)))
    else
        m = convert(T, maximum(l))
        acc = zero(T)
        lx = zero(T)
        for (i, lᵢ) in enumerate(l)
            # Use a new name rather than rebinding `lᵢ`: a rebound variable captured by
            # the closure below gets boxed, which allocates on every iteration.
            tᵢ = convert(T, lᵢ)
            acc += exp(tᵢ - m)
            lx += select(x == i, () -> tᵢ, () -> zero(T))
        end
        ifelse(valid, lx - (m + log(acc)), convert(T, -Inf))
    end
end

@inline function Base.rand(rng::AbstractRNG, d::CategoricalLogit)
    return rand(rng, Categorical(softmax(d.logits)))
end

# --- Batched CategoricalLogit ---
# L is a (K, N) matrix: K categories × N batch elements, each column a vector of logits.

struct BatchedCategoricalLogit{P<:AbstractMatrix} <: DiscreteBatchedUnivariate
    L::P
end
Base.size(d::BatchedCategoricalLogit) = (size(d.L, 2),)
function Base.rand(rng::AbstractRNG, d::BatchedCategoricalLogit)
    return rand(rng, BatchedCategorical(softmax(d.L; dims=1)))
end
function DensityInterface.logdensityof(d::BatchedCategoricalLogit, x)
    L = d.L
    return if within_compile()
        K = size(L, 1)
        T = eltype(L)
        H = T.(1:K) .== reshape(x, 1, :)
        m = maximum(L; dims=1)
        lse = m .+ log.(sum(exp.(L .- m); dims=1))
        sum(L .* H) - sum(lse)
    else
        T = float(promote_type(eltype(L), eltype(x)))
        K = size(L, 1)
        s = zero(T)
        valid = true
        for i in eachindex(x)
            # don't return -Inf inside the loop: see #317
            k = x[i]
            validi = isinteger(k) & (1 <= k) & (k <= K)
            valid &= validi
            m = convert(T, L[1, i])
            for j in 2:K
                m = max(m, convert(T, L[j, i]))
            end
            acc = zero(T)
            for j in 1:K
                acc += exp(convert(T, L[j, i]) - m)
            end
            # if `k` is invalid, we will return -Inf at the end of the loop; so the
            # zero(T) is just a placeholder.
            s += (validi ? convert(T, L[Int(k), i]) : zero(T)) - (m + log(acc))
        end
        ifelse(valid, s, convert(T, -Inf))
    end
end
