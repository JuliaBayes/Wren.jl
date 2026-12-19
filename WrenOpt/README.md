# WrenOpt

WrenOpt specializes a Wren model for repeated log density and gradient evaluations.

```julia
using WrenOpt
fast = optimize_model(model)
```

Use `fast` anywhere you use a Wren model. Apply conditioning first.
The optimizer returns the input unchanged when it finds no applicable rule.

To try the package from the repository root, activate a temporary environment and develop the local packages.

```julia
using Pkg
Pkg.activate(; temp=true)
Pkg.develop([Pkg.PackageSpec(path=p) for p in ("WrenCore", "WrenDists", "Wren", "WrenOpt")])

using Wren, Wren.Dists, WrenOpt

@wren function measurements(y)
    μ ~ Normal()
    σ ~ Exponential()
    @observe @iid y ~ Normal(μ, σ)
end

model = measurements(randn(100_000))
fast = optimize_model(model)
@bmodel model
@bmodel fast
```

## What changes

For the example above, WrenOpt computes the mean and the sum of squared deviations once.
Each evaluation then uses the identity

```math
\sum_i (y_i - \mu)^2 = \sum_i (y_i - \bar y)^2 + n(\bar y - \mu)^2.
```

The likelihood keeps its normalization. Its evaluation cost no longer grows with the number of measurements.

| Fixed observations                                        | Work done once                                               |
|:--------------------------------------------------------- |:------------------------------------------------------------ |
| Normal, HalfNormal, LogNormal                             | Centered moments and the log transform term where needed     |
| Bernoulli, Binomial, their logit forms, Geometric         | Successes, failures and any binomial coefficients            |
| Poisson, PoissonLog                                       | Total count and log likelihood at the empirical rate         |
| NegativeBinomial with fixed dispersion                    | Total count and log beta terms                               |
| Weibull with fixed shape                                  | Sum of logs and scaled powers                                |
| Laplace                                                   | Sorted observations and distances to each side               |
| Categorical, Cauchy, HalfCauchy, HalfTDist, Logistic      | Frequencies of repeated values                               |
| Exponential, Gamma, InverseGamma, Beta, Uniform           | Sums, log sums, reciprocal sums or bounds                    |
| Flat, PositiveFlat, TruncatedFlat                         | Endpoints of the sample                                      |
| Dirichlet, Multinomial                                    | Log sums or counts per category and constant terms           |
| MvNormalScale                                             | QR factor of the centered observations and a constant column |
| Repeated group labels such as `μ[group[i]]`               | Separate summaries for the distinct labels                   |
| Normal means with repeated groups and covariates          | Centered moments for each distinct combination               |
| Normal means with known observation scales                | Sum of log scales                                            |
| Binomial counts and varying log rates                     | Binomial coefficients and Poisson corrections                |
| Binary logistic regression                                | Sign each design row using its observed outcome              |
| Categorical probabilities from a matrix product           | Count distinct pairs of outcome and column                   |
| Absolute and squared residual sums in `@addloglikelihood` | Sorted distances or centered moments                         |
| Gaussian regression with a fixed tall matrix              | Centered QR factorization when there is an intercept         |
| Grouped Gaussian lines                                    | Center and project the data within each group                |
| Balanced crossed Gaussian effects                         | Row and column means and the remaining residual norm         |

## Scope

WrenOpt reads Wren's model statements. It recognizes WrenDists observations in
`@iid`, explicit `iid` calls and single-site loops over all rows, including `@batch`.
It also precomputes simple reductions such as `maximum(group)` over fixed inputs.
It leaves unfamiliar calls and possible mutations alone.

The regression rule recognizes `Normal(a + b*x[i], σ)` and the corresponding broadcast predictor.
It also recognizes `μ = X * β` with an optional scalar broadcast intercept.
The next loop must use `μ[i]` as the Normal mean with a shared scale.
Returning `μ` keeps the full predictor. A tracked predictor can wait until the caller requests it.
Float32 designs keep the original product
because rounding the triangular factor can overwhelm a small residual.
With integer covariates, WrenOpt checks the slope precision at evaluation time.
It preserves the original arithmetic for Float32 slopes.
With an intercept, WrenOpt centers the design and response before QR and adjusts the
intercept inside the likelihood. The caller still supplies the original coefficients.

For `μ = a[group] .+ b[group] .* x`, WrenOpt centers both variables within each group
and projects the centered response onto the centered covariate. Each group contributes
three squared residuals for the mean, slope and remaining variation. Either coefficient
can be shared. Constant covariates contribute no slope residual.

For `μ = a[g] .+ b[h]`, WrenOpt checks the number of observations in every pair of groups.
If all pairs occur equally often, the centered effects are orthogonal.
The score then needs one sum over each set of effects and the fixed residual norm.
The public parameters and their priors stay in the original coordinates.

For vector observations, give `@iid` the dimensions of the batch.
For example, `@observe @iid Y ~ Dirichlet(α) size=size(Y, 2)` uses one draw per column.
WrenOpt checks each column before forming the summaries. It keeps the original
Multinomial score for Float32 probabilities to preserve rounding of log factorials.

For more complex predictors, WrenOpt groups rows by all their fixed selectors
and covariates. It evaluates one mean per distinct combination when at least half
the rows repeat. It keeps the full predictor if another calculation needs it.

For `P = A * B` followed by `Categorical(P[:, group[i]])`, each observation selects one
entry of `P`. WrenOpt computes one dot product per distinct entry and weights its log
by the number of occurrences. This avoids building the full probability matrix.
The rule needs known matrix sizes and valid indices.

For `BernoulliLogit`, a zero contributes `-log1pexp(η)` and a one contributes
`-log1pexp(-η)`. WrenOpt folds these signs into a fixed Float64 design and applies
the same signs to an optional scalar intercept.

The same centered identity simplifies `@addloglikelihood -sum(abs2, y .- μ) / 2`.
An expression such as `sum(abs2, y .- X * β)` can use the same QR factor as a Normal regression.
For absolute deviations, two binary searches locate the observations below, at and above
the current location. Ties use the original absolute value. Traced arrays use a direct reduction.
These rules apply directly to likelihood arithmetic. A rounded sum used as a bound or
converted to an integer could change the model's support.

When a fixed array contains repeated values, a transform such as `exp.(-0.5 .* distances ./ ρ^2)`
can evaluate each distinct distance once. WrenOpt restores the original shape and order.
For a sum that contributes directly to the likelihood, it can instead weight each result by its frequency.

For deterministic assignments, WrenOpt checks the input shapes and counts references.
It removes unused calculations in reverse order and shares repeated scalar expressions.
It retains separate arrays, every sampling site and the final implicit return value.

Wren generates its usual evaluators from the rewritten statements.
The original statements remain available for other conditioning and custom accumulators.
Copying conditioned arrays, including a device transfer, can also select the original statements.
Both paths keep the model arguments, latent sites, tracked quantities and return values.
The private evaluator type can change.

Treat the optimized model's data as read-only. Call `optimize_model` again after changing the conditioning.
The evaluator embeds the summaries, so a new dataset can trigger compilation.
Reuse the optimized model across evaluations. Measure setup and evaluation separately, especially for small datasets.
The same model can use Enzyme or Reactant. Backend limits still apply to the model's
other operations, including transformations of constrained parameters.
Floating-point reductions can differ in their last digits.
