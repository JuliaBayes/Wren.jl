"""
    LogDensityProblems.capabilities(::Type{<:VecModel})

LogDensityProblems.LogDensityOrder{0} if the `VecModel` was constructed without an AD
backend, and LogDensityProblems.LogDensityOrder{1} otherwise.
"""
function LogDensityProblems.capabilities(::Type{T}) where {T<:VecModel}
    return if fieldtype(T, :lp_and_grad_prep) === Nothing
        LogDensityProblems.LogDensityOrder{0}()
    else
        LogDensityProblems.LogDensityOrder{1}()
    end
end
"""
    LogDensityProblems.dimension(vecmodel::VecModel)

The dimension of the parameter vector for `vecmodel`.
"""
LogDensityProblems.dimension(vecmodel::VecModel) = vecmodel.dimension
"""
    LogDensityProblems.logdensity(vecmodel::VecModel, params)

Evaluate the log-density of `vecmodel` at the given parameter vector. Equivalent to
[`lp`](@ref).
"""
function LogDensityProblems.logdensity(vecmodel::VecModel, params::AbstractVector{<:Number})
    return lp(vecmodel, params)
end
"""
    LogDensityProblems.logdensity_and_gradient(vecmodel::VecModel, params)

Evaluate the log-density of `vecmodel` at the given parameter vector and its gradient.
Equivalent to [`lp_and_grad`](@ref).
"""
function LogDensityProblems.logdensity_and_gradient(
    vecmodel::VecModel,
    params::AbstractVector{<:Number},
)
    return lp_and_grad(vecmodel, params)
end
