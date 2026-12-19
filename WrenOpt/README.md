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
| Shared Normal mean with unequal known errors              | Precision-weighted mean and residual                         |
| Shared Poisson rate with known exposures                  | Total exposure, count and log likelihood at the fitted rate  |
| Shared binomial probability or logit                      | Success and failure totals with each original coefficient    |
| Binomial counts and varying log rates                     | Binomial coefficients and Poisson corrections                |
| Binary logistic regression                                | Sign each design row using its observed outcome              |
| Categorical probabilities from a matrix product           | Count distinct pairs of outcome and column                   |
| Absolute and squared residual sums in `@addloglikelihood` | Sorted distances or centered moments                         |
| Gaussian regression with a fixed tall matrix              | Centered QR factorization when there is an intercept         |
| Grouped Gaussian lines                                    | Center and project the data within each group                |
| Balanced crossed Gaussian effects                         | Row and column means and the remaining residual norm         |

## Scope of `optimize_model`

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

## Exact inference

Two optional calls use the relationship between a prior and its likelihood.
Use a model with fixed data. Both calls also accept the result of `optimize_model`.
Rebuild from the original model when the data or conditioning change.

### Draw directly from a posterior

```julia
using Random, Wren, Wren.Dists, WrenOpt

@wren function two_groups(first_count, second_count)
    p ~ Uniform(0.0, 1.0)
    @observe first_count ~ Binomial(10, p)
    @observe second_count ~ Binomial(10, p)
    return p
end

model = two_groups(5, 7)
post = posterior(model)
draw = parameters(post, Xoshiro(42))
```

The two groups have 12 successes and 8 failures. A uniform prior contributes one to each Beta shape.
The returned Wren model draws `p` from `Beta(13, 9)`. Each draw is independent.
`logprior(post, draw)` is the normalized log posterior and `loglikelihood(post, draw)` is zero.
Use `simulate(model, draw)` for the original prior and likelihood scores.

`optimize_model(model)` keeps the uniform prior. It combines the two counts only when scoring the likelihood.
It keeps both binomial coefficients. Pooling the counts into a single binomial distribution would change that constant.

### Integrate out part of a model

```julia
@wren function schools(y, s)
    μ ~ Normal(0.0, 5.0)
    τ ~ HalfCauchy(0.0, 5.0)
    @iid θ ~ Normal(μ, τ) size=length(y)
    @batch for i in eachindex(y)
        @observe y[i] ~ Normal(θ[i], s[i])
    end
    return θ
end

model = schools([2.0, 4.0, 6.0], [1.0, 1.5, 2.0])
small, reconstruct = marginalize(model, :θ)
```

The measurement error and the variation between schools are independent. Their variances add.
Each observation now has mean `μ` and standard deviation `hypot(τ, s[i])`.
Only `μ` and `τ` remain in the parameter vector.
The marginal likelihood includes the normalization that depends on `τ`.

Use `small` for inference. For each draw in model coordinates, restore the effects conditionally.

```julia
rng = Xoshiro(42)
# A single example point. Supply a posterior draw here when sampling.
point = VarNamedTuple(μ=3.0, τ=1.5)
full = reconstruct(rng, point)
result = simulate(model, full)
```

`reconstruct` returns the full set of parameters. It draws the omitted sites given both the retained parameters and the data.
Reusing the original model recovers the tracked quantities and return value.
Omit the site names in `marginalize(model)` to select all supported blocks.
A fully integrated model with proper priors scores the log probability or density of the data.

### Which relationships can WrenOpt use?

| Prior                                          | Observations or parameterization                                                           |
|:---------------------------------------------- |:------------------------------------------------------------------------------------------ |
| Beta or Uniform(0, 1)                          | Bernoulli, Binomial, Geometric and NegativeBinomial with fixed dispersion                  |
| Dirichlet                                      | Categorical or Multinomial with a fixed concentration vector for the prior                 |
| Gamma or Exponential                           | Poisson with optional fixed exposures, a precision, or a reciprocal scale                  |
| InverseGamma                                   | A Normal or LogNormal variance, or an Exponential or Gamma scale                           |
| Normal                                         | A Normal mean or LogNormal log-location, including unequal known errors                    |
| Normal conditional on an InverseGamma variance | A shared unknown mean and variance with prior variance `v / k` on the mean                 |
| Independent Normal effects                     | Centered and standardized effects, grouped intercepts and slopes, and fixed matrix designs |
| Flat regression coefficients                   | A full-rank, tall design with a common noise scale                                         |

WrenDists uses **scale** for the second Gamma argument.
For `λ ~ Gamma(a, θ)` and `y[i] ~ Poisson(λ * e[i])`, the posterior has shape `a + sum(y)` and scale `inv(inv(θ) + sum(e))`.

A flat coefficient prior needs a full-rank design. QR separates the fitted coefficients from the residual.
With a flat prior on the positive standard deviation, the posterior variance is inverse gamma.
The shape is `(n - p - 1) / 2` for `n` rows and `p` coefficients. The scale is half the residual sum of squares.
Both must be positive. The posterior draws the standard deviation before the coefficients and accounts for the square-root transformation.
An improper prior leaves the marginal score defined only up to the prior's arbitrary constant.

For a grouped line, the mean and the projection on the centered covariate give two scalar observations per group.
The projection informs the slope. The mean informs the intercept and slope together.
For repeated designs WrenOpt summarizes these pairs across groups. Reconstruction keeps each group's own data.

These are structural rules. WrenOpt checks the whole use of each site, including other likelihood terms.
`posterior` throws `ArgumentError` when it cannot account for every factor.
`marginalize` throws when it cannot eliminate a requested site or finds no complete block.
A smaller parameter vector can still cost more per evaluation. Measure both the cost per gradient and sampling efficiency.
