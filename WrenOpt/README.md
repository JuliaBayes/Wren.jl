# WrenOpt

WrenOpt is a graph-based model optimizer for Wren. It computes fixed parts of a likelihood once and reuses them at each proposal.

```julia
using WrenOpt
fast = optimize_model(model)
```

Apply conditioning first. Use `fast` anywhere you use the original model.
If no rule applies, `optimize_model` returns the input unchanged.

| Goal                                       | Call                                                                              | What changes                              |
|:------------------------------------------ |:--------------------------------------------------------------------------------- |:----------------------------------------- |
| Evaluate the same model many times         | [`optimize_model(model)`](#one-likelihood-two-ways)                               | The work per evaluation                   |
| Sample the same posterior                  | [`optimize_model(model; aggressive=true)`](#when-only-density-ratios-matter)      | Scores and sampler coordinates can change |
| Draw directly from a known joint posterior | [`posterior(model)`](#draw-directly-from-a-posterior)                             | The distribution of the draws             |
| Get independent parameter draws            | [`posterior_draws(rng, model, n)`](#independent-draws-without-a-normalized-score) | Returns a vector of draws                 |
| Integrate out selected parameters          | [`marginalize(model, :θ)`](#integrate-out-part-of-a-model)                        | The parameter vector and the density      |

The last three calls require a [supported relationship](#which-relationships-can-wrenopt-use) between the prior and the observations.

## One likelihood, two ways

WrenOpt uses the conditioning hook in this checkout of WrenCore.
From the repository root, activate a temporary environment and develop the local packages.

```julia
using Pkg
Pkg.activate(; temp=true)
Pkg.develop([Pkg.PackageSpec(path=p) for p in ("WrenCore", "WrenDists", "Wren", "WrenOpt")])

using Random, Wren, Wren.Dists, WrenOpt

@wren function measurements(y)
    μ ~ Normal()
    σ ~ Exponential()
    @observe @iid y ~ Normal(μ, σ)
end

model = measurements(randn(Xoshiro(42), 100_000))
fast = optimize_model(model)
point = VarNamedTuple(μ=0.25, σ=1.5)
@assert loglikelihood(fast, point) ≈ loglikelihood(model, point)
@bmodel model
@bmodel fast
```

Suppose the readings are 2, 4 and 6. At each new mean `μ`, a loop computes three squared distances.
The readings have mean 4 and their squared distances from 4 sum to 8. We can reuse that work.

```math
(2-\mu)^2 + (4-\mu)^2 + (6-\mu)^2 = 8 + 3(4-\mu)^2.
```

In general, the cross term vanishes because the deviations from the sample mean sum to zero.
For any number of readings, the count, mean and centered sum of squares suffice.

```math
\sum_i (y_i - \mu)^2 = \sum_i (y_i - \bar y)^2 + n(\bar y - \mu)^2.
```

WrenOpt computes the quantities on the right that depend only on `y` once.
It centers the data relative to the first reading to retain small differences between large values.
The score still includes the full Normal normalization, including `-n * log(σ)`.

Why keep the data-dependent constants too? A likelihood for the sample mean and the sum of squares
can give the same posterior while assigning a different log density to the summaries.
Callers of `loglikelihood(fast, point)` expect the density of the original readings.

## When only density ratios matter

```julia
kernel = optimize_model(model; aggressive=true)
full = optimize_model(kernel)
```

At the same **named parameter values**, the log density of `kernel` can differ from the original by an additive constant.
That constant must be independent of **every** parameter. The sampler can also use [different coordinates](#noncentered-group-effects).
Use the default for absolute scores, model comparison and evidence. Keep one mode throughout a run.

For the readings above, suppose the scale is fixed at 2. The Normal log likelihood becomes

```math
-3\log(2\sqrt{2\pi}) - 8/8 - 3(4-\mu)^2/8.
```

Only the last term changes with `μ`. WrenOpt can skip the entire pass that computes the residual sum of squares.
In `measurements` above, the model samples `σ`. Both the residual term and the normalization then depend on `σ` and must stay.

The same distinction applies to counts. A binomial coefficient with fixed trials and observed successes can disappear.
A negative binomial coefficient with sampled dispersion must stay.
Even a literal `@addloglikelihood 1.0` can matter if an earlier return depends on a parameter.
WrenOpt keeps constants when control flow can skip a term.
An impossible observation, such as a positive count at zero exposure, still has zero probability.

Aggressive mode also reorders arithmetic in explicit likelihood terms. For positive fixed `x` and a positive scalar `s`,
`sum(log.(x .* s))` becomes `sum(log, x) + length(x) * log(s)`.
If a parameter multiplies that expression, even the first sum matters.
For nonzero fixed entries, `sum(abs2, x ./ s)` can use `abs2(norm(x) / s)`.
These rewrites change where rounding, underflow and overflow occur. They can save a pass over the data per proposal.
Dropping a coefficient that the default already precomputes mainly saves setup time.

Both `posterior` and `marginalize` read the original statements and retain the normalizers required for exact inference.

### Noncentered group effects

Suppose a model samples a positive scale `τ` and a vector of effects.

```julia
μ ~ Normal()
τ ~ Exponential()
@iid a ~ Normal(μ, τ) size=J
```

In the original coordinates, a small `τ` forces all `a[j]` close to `μ`.
In aggressive mode, [the coordinate map](src/coordinates.jl) can give the sampler
`z[j] = (a[j] - μ) / τ`. Each `z[j]` has a standard Normal prior.
The model still sees `a[j] = μ + τ * z[j]`.

The inverse map adds `J * log(τ)` to the log density. This cancels the scale
term in the prior. Forgetting this Jacobian would change the posterior for `τ`.
The gradient now differentiates with respect to `z`, including the effects of
`μ` and `τ` on every observation.

**Do not reuse a raw vector across modes.** Transfer a point through its named values.

```julia
original = VecModel(model, nothing)
optimized = VecModel(optimize_model(model; aggressive=true), nothing)
point = parameters(original, original.sample)
z = vector_parameters(optimized, point)
restored = parameters(optimized, z)
```

The rule needs an unobserved, one-dimensional group and a sampled scalar scale
with known positive support. Fixed scales and already standardized groups keep
their coordinates. A conditioned observation array can accompany an unobserved group.

#### When the observations identify each group

For a balanced Normal model, WrenOpt can set the coordinates from the
conditional posterior. This is called **whitening**. Suppose each group has an
estimate `ŷ[j]` with the same standard error `s`. For a group mean based on
`n` observations with noise scale `σ`, this is `s = σ / sqrt(n)`.

```math
v = (1/\tau^2 + 1/s^2)^{-1}, \qquad
m_j = v (\mu/\tau^2 + \hat y_j/s^2), \qquad
a_j = m_j + \sqrt{v}\,z_j.
```

Conditional on the population parameters and observations, the `z[j]` are
independent standard Normals. The log Jacobian is `J * log(v) / 2`. The sampler
keeps every dimension, so this needs no reconstruction step.

When the largest standard error is at most twice the smallest, WrenOpt
uses their geometric mean for `s` in the map above. This keeps the shared
variance within a factor of two of each conditional variance. For example,
groups with one and four readings use the scale for two readings. The
likelihood still counts one and four. The `z[j]` can now have different
variances. The Jacobian preserves the posterior for the original effects.

For a CPU log density, the grouped likelihood can restore each effect as it
reads it. This saves the temporary vector and its gradient. Asking for named
draws still returns the full vector in the original units.

The prior still scores the original effects. When `τ` is tiny, rounding
can make `a[j]` equal to `μ`. WrenOpt calculates the prior residual
`(a[j] - μ) / τ` directly from `z[j]` and the estimate. That keeps the
penalty for moving away from zero even when the subtraction would lose it.

The rule needs a sampled population mean, an observation scale available
before the group draw and a single grouped likelihood. For lines centered
within groups, the intercept and slope estimates are independent. The slope
uses the sum of squared covariates in place of `n`. WrenOpt checks the
range of standard errors separately for each set of coefficients. It skips
the map if the smallest estimated error is zero or too small to resolve
at the precision of a Float32 draw.

#### When to keep the original coordinates

When each group has precise data, changing `μ` forces every `z[j]` to compensate
to keep `a[j]` near its fitted value. Sampling `a` directly can then be easier.
For grouped Normal means, WrenOpt compares the variance of the observed group
means with their average sampling variance, `mean(σ² / n[j])`. The first includes
the second. If the observed variance exceeds twice the sampling variance,
the estimated variation between groups exceeds the noise. For a model of
group means alone, WrenOpt keeps that vector centered. Its direct score
is cheap, and restoring each mean can cost more than whitening saves.

WrenOpt uses the same variance comparison to choose between centered and
prior-standardized effects when the errors exceed that range, the population
mean is fixed or the noise scale comes later in the model. It uses a fixed
noise scale when available or estimates it from pooled residuals. It chooses
once before sampling. This is a heuristic. Compare effective samples per
second on your model.

### Correlated regression coefficients

When columns of `X` almost agree, the data can constrain a sum of coefficients much more tightly than their difference.
NUTS may need many small steps to move along the difference.
Aggressive mode can rotate iid Normal slopes using the small triangular factor from the regression QR.

Suppose the model draws the intercept and noise scale before the slopes, or fixes them.
For a Gaussian regression with slope prior `Normal(m, t)`, WrenOpt can compute the exact conditional mean and widths.
In a direction with singular value `s`, the conditional precision is `1/t^2 + s^2/σ^2`.
The sampler uses a standard Normal coordinate in that direction.
WrenOpt shifts and scales it, rotates it back and includes the log determinant in the score.
Other uses of the slopes still see the original coefficients and can still couple the coordinates.

If a needed draw comes later, standard Normal slopes can use a fixed rotation and a residual noise estimate.
WrenOpt skips this fallback for nearly equal widths and poorly resolved maps.
Transfer draws by name. One sampler coordinate can contribute to several coefficients.

### Binary logistic regression

In a binary logistic regression, a change to the intercept can cancel a change to a slope.
NUTS then takes many short steps along a narrow ridge. With flat priors and a fixed design,
[aggressive mode](src/glm.jl) can use the curvature at zero log odds to choose the units of those steps.

For a single coefficient vector, write `X = Q * R`. The sampler uses `z = R * β / 2` because
a Bernoulli observation contributes curvature `1/4` at zero. If the model draws a separate intercept first,
WrenOpt puts its column last in the factorization. Back substitution then recovers the intercept first.
The rule skips weak correlations and poorly resolved designs. The likelihood still uses the original log odds.

When there are more coefficients than observations, the design alone cannot identify every slope.
A regularized horseshoe also changes the scale of each slope during sampling.
For a tracked predictor `f = α .+ X * β`, [the wide regression rule](src/wide.jl) can still center the intercept.
It needs a Normal intercept and tracked slopes made from standard Normal draws and positive scales.

Let `m` contain the column means of `X`. The sampler uses `α + dot(m, β)`, the mean log odds.
Changing a slope can then leave the mean prediction fixed.
The map adds a shift to one coordinate, so its Jacobian determinant is one.
WrenOpt restores `α` before scoring its prior or returning a draw, even when the model declares it first.
The rule requires the mean row to explain more than a quarter of the squared norm of the design.
In either mode, WrenOpt can also fuse a local scale used once into the product that forms the slopes.

### Count regressions with random effects

Suppose a Poisson regression has one Normal effect per count.
The log rate is `m[i] + e[i]`, where `m` is the linear predictor and `e[i] ~ Normal(0, σ)`.
A large count can pin the log rate down much more tightly than the prior does.

[Aggressive mode](src/glm.jl) gives the sampler a coordinate `z[i]` for each effect.
It uses a location `a` and an approximate precision `k` for the log rate.
With `v = 1 + k * σ^2`, the change of variables is

```math
e_i = (1-1/v)(a-m_i) + \frac{\sigma}{\sqrt{v}} z_i.
```

For small `σ`, the effect follows its prior. For large `k`, the log rate stays near `a`.
The log Jacobian is `log(σ) - log(v)/2` per effect.
With `u = y[i] + 0.5`, the same map works for three families.

| Likelihood                                                  | Location `a` | Precision `k` |
|:----------------------------------------------------------- |:------------ |:------------- |
| Poisson with log rate                                       | `log(u)`     | `u`           |
| Binomial with log odds and `N` trials, `w = N - y[i] + 0.5` | `log(u/w)`   | `u*w/(u+w)`   |
| Negative binomial with shape `r` and log mean               | `log(u)`     | `r*u/(r+u)`   |
| Negative binomial with shape `r` and log odds of success    | `log(r/u)`   | `r*u/(r+u)`   |

The half count keeps the coordinates finite at zero. Each likelihood still scores the actual count.
The negative binomial counts failures before `r` successes. Increasing the odds of success **reduces** the expected count.
The model can fix `r` or draw it before the effects. In the latter case each proposal changes the effect map,
its log determinant and the likelihood normalizer. All three contribute to the derivative with respect to `r`.

A weighted QR can also rescale scalar Normal, Uniform or flat coefficients drawn before the effects.
This also works without random effects when the weighted columns are correlated.
For a sampled shape, only the fixed QR uses a reference shape of one.
Fixed Normal priors contribute their own precision. Uniform bounds and their Jacobians still apply.
If a model draws flat effects immediately before the scale and scores their Normal prior later,
WrenOpt reads both sites in order and decodes the scale first.

For a native `Float64` sampler vector, WrenOpt can restore each effect and score its prior,
Jacobian and observation in one loop. This saves the effect and predictor arrays during differentiation.
A model that subtracts the mean effect needs a second pass. Another consumer can prevent fusion
while leaving the coordinate change available. Draws, tracked quantities and Reactant use the array calculation.

### Indexed Normal draws

The same change of variables applies when the mean is the previous state.

```julia
h = zeros(n)
h[1] ~ Normal(0.0, σ)
for i in 2:n
    h[i] ~ Normal(h[i-1], σ)
end
```

By default, the sampler still sees `h`. For native score and gradient calls,
WrenOpt checks that Wren maps these sites to consecutive scalar entries in the
parameter vector. It can then read one block, restore the states and compute
the common Normal normalization once. The same rule works for a shared mean.
It does not depend on the observation model.

With `aggressive=true` and a sampled positive scale, the sampler sees
`z[1] = h[1] / σ` and `z[i] = (h[i] - h[i-1]) / σ`. Restoring each state
only needs the preceding state and the current increment. The Jacobian is
triangular with diagonal `σ`, so its log determinant is `n * log(σ)`.
This gives the same target as independent standard Normal increments and
`h = cumsum(σ .* z)`. The model still records and returns `h` in its original units.

For an explicit `cumsum(σ .* z)`, WrenOpt can give Julia's cumulative sum
the scaled increments one at a time. This saves an intermediate vector
and keeps the pairwise summation order, including for returned paths.
On the CPU, a fixed standard Normal prior on at least 32 increments
can also use a single dot product for their sum of squares. This works
for other iid arrays too. A sampled mean or scale keeps its derivative,
even at a proposal where the mean is zero and the scale is one.

The block calculation requires a local `Vector{Float64}`, a unit range and
one draw per iteration. Other layouts and Reactant use the scalar sites.
They use the same coordinate map when noncentering applies.

## Which calculations can disappear?

For fixed Fahrenheit readings `f`, a model might compute `y = to_celsius.(f)` before scoring a Normal likelihood.
WrenOpt can convert once when Julia proves the scalar call deterministic, free of side effects and unable to throw.
A sampled calibration still runs at every proposal.

The last expression matters. A final `@observe @iid y ~ Normal(μ, σ)` returns a fresh array, so the conversion stays.
An observation loop or explicit `return nothing` lets WrenOpt remove it when the score is its only reader.

## How the rewrite works

 1. [Analysis](src/analysis.jl) records reads and writes before resolving names. A local `Normal` can hide the constructor.
 2. [Matching](src/rewrite.jl) checks which rows a loop visits and which parameters they share.
 3. [Summarization](src/statistics.jl) separates fixed data from the score. [Pruning](src/simplify.jl) removes unused work when safe.
 4. [Evaluation](src/WrenOpt.jl) keeps the original statements for changes in conditioning and accumulators that need individual sites.

The model keeps its arguments, sites, tracked quantities and return values. The default also keeps sampler coordinates and absolute scores.
The private evaluator type can change. Reductions can round differently. The [tests](test/runtests.jl) compare values and gradients at matching points.
For noncentered effects the comparison includes the inverse map and its Jacobian.

Only a failed initial scan needs a separate graph traversal. WrenOpt links statements through shared names and possible aliases.
An unknown helper that reads a sampled mean can coexist with a summary of the readings.
Pass the readings to that helper and it might change them. WrenOpt leaves that region alone.
Macros with hidden dependencies can prevent the whole rewrite. Exact inference requires all factors to match.

For diagnostics, `WrenOpt.explain(model)` returns two lists of source statements.
`rewritten` shows which statements changed. `blocked` shows where dependency analysis prevented a rewrite.
Safe statements without a matching rule appear in neither list. This helper is internal.

### Can WrenOpt see inside a custom likelihood?

Consider a `logdensityof` method that scores a vector of LogNormal observations.

```julia
sum(@. -0.5 * abs2((log(y) - μ) / σ) - log(y) - log(σ) - 0.9189385332046727)
```

The [tracer](src/trace.jl) reads the lowered Julia code for one method. It can compute `log(y)` at setup, `log(σ)` once per proposal
and the squared residual per row. The native evaluator sums the terms without allocating a vector of scores.

It follows field reads and supported arithmetic through a broadcast and sum. A scalar test can select two returns or guard
the support with `return -Inf`. Ambiguous dispatch, unknown calls and branches that rejoin mid-calculation keep the original method.

The rule needs dense `Float64` data and scalar or matching array fields. It follows conditioned observations through nested
`@wren` calls, skips possible aliases and stops at recursion. Constructors still run. The submodel evaluator must match the inspected definition.
Reactant traces the original method. After editing a method, optimize the original model again.

A parent can also take a ready-made child model as an argument.
Suppose the parent uses that child twice, with a different vector of readings at each site.
WrenOpt prepares two summaries using the observations that reach each site.
If another call might change the readings, the child keeps its original evaluator.

### How does WrenOpt choose a calculation?

WrenOpt applies local rules until none match. Each step removes work. For real data, squaring removes the sign and gives a nonnegative result.

```julia
sum(abs, abs2.(abs.(y .- μ)))
sum(abs2, abs.(y .- μ))
sum(abs2, y .- μ)
```

The last line uses the [centered summary](#one-likelihood-two-ways). Two squares would give a fourth power, so the rule stops there.
In `sum(exp.(abs.(log.(x)) .- t))`, folding the fixed maps exposes a [shared shift](#explicit-likelihood-terms-and-repeated-calculations).

For a fixed switch such as `if !prior_only`, WrenOpt prepares only the active branch. A switch that depends on a draw needs both paths.

```julia
if μ > 0
    @observe @iid y ~ Normal(μ, 2.0)
else
    @observe @iid y ~ Normal(μ, 0.5)
end
return μ
```

Both branches use the same summary. When only a fixed scalar differs and the observation's result is unused,
the [branch rule](src/rewrite.jl) selects the scale with `ifelse`, which Reactant can trace.
For distinct blocks the native evaluator keeps the `if` and each branch's normalizer, even in aggressive mode.
Dropping it could change the odds across the threshold. Changes to the set of latent variables keep the original branch.

WrenOpt uses dimensions at setup to choose a [fixed-size dot product](src/predictors.jl), a dense product or sparse columns.
A binary regression with one or two slopes can compute each logit as it scores the row. This saves the predictor array and its derivative.
Sparse binary designs trade a copy at setup for fewer multiplies in both directions.
For [Gaussian regression](#gaussian-regression-and-groups) the size after QR matters. Reactant uses array operations. WrenOpt never times user code.

### What if every observation has a different scale?

The [log-scale rules](src/log_scales.jl) recognize `exp(h[i])` and a single-use `σ = exp.(h)` before a loop.
For a Student's t likelihood with fixed location `μ`, shared degrees of freedom `ν` and daily log scales `h`, each day needs

```math
\log\left(1+\frac{(y_i-\mu)^2}{\nu\exp(2h_i)}\right)
=\operatorname{softplus}\left(2\log|y_i-\mu|-\log\nu-2h_i\right).
```

WrenOpt stores log residuals once. A zero residual contributes zero here. The score still includes `-sum(h)` and the normalizer in `ν`.
For `h = cumsum(s .* steps)`, a native `Float64` loop can accumulate and score together after a range check.
Extreme scales keep the original calculation. Returning the scales still produces the full vector.
Reactant uses Wren's batched density or broadcasts an inline density.

Here and in binary logistic regression the native loop can share a logarithm across 32 rows.
Separating each argument's positive part bounds each factor between 1 and 2.

Gamma uses `r = log(y[i]) - h[i]`. InverseGamma reverses its sign.
The row score is `α * r - exp(r) - loggamma(α) - log(y[i])`. Shared shape saves repeated normalizations.
Keeping the subtraction per row protects small differences at large shapes.

### What runs once?

For a Poisson log rate `exp(t) * log(x[i])`, WrenOpt computes the fixed logarithms at setup and `exp(t)` once per proposal.
Each row still needs a multiplication and a density. Fused broadcasts can share this work and still return fresh arrays.
An invalid logarithm stays in the model so that setup cannot raise the error early.

Independent large summaries can use several Julia threads without changing reduction order.
Use `optimize_model(model; threaded=false)` for serial setup. Neither choice adds threads to evaluation.

Each live model definition caches its last [native evaluator](src/evaluator.jl) per mode.
`marginalize` caches the marginal score and conditional reconstruction separately.
When you fit the same model to new observations, WrenOpt computes fresh summaries and compares the generated statements.
A match reuses the compiled code. Each fit retains its own data. Changing which sites you integrate can require compilation.
**Treat input data as read-only.** Optimize the original model again after changing data, conditioning or a conversion.
Chain copies, deep copies and device transfers keep the summaries and sampler coordinates.
Calling `condition` or `decondition` restores the original statements and evaluator together.
When a parent supplies observations to a separately optimized child, Wren selects the original child.
Optimize the conditioned parent to prepare a summary for each use of the child.
For example, two groups can share a model argument but observe different arrays.
Each group gets its own sufficient statistics. A sampled parent argument stays live.
WrenOpt skips this step if a child could change another group's data.

Time setup separately. Saving 10 µs per gradient recovers 5 ms of setup in 500 calls.
Measure on your backend and data sizes. Transfers or other model terms can dominate the cost.

## Supported likelihoods

| Fixed observations                                        | Work done once                                               |
|:--------------------------------------------------------- |:------------------------------------------------------------ |
| Normal, HalfNormal, LogNormal                             | Centered moments and the log transform term where needed     |
| Bernoulli, Binomial, their logit forms, Geometric         | Successes, failures and any binomial coefficients            |
| Poisson, PoissonLog                                       | Total count and log likelihood at the empirical rate         |
| NegativeBinomial with fixed dispersion                    | Total count and log beta terms                               |
| NegativeBinomial with unknown dispersion                  | Counts at or above each threshold or a histogram             |
| Gamma, InverseGamma, NegativeBinomial with row shapes     | Total shape, data or reciprocal sum and row constants        |
| Exponential, Gamma, InverseGamma, fixed-shape Weibull     | For scales `θ * e[i]`, summarize `y ./ e` and its Jacobian   |
| Weibull with fixed shape                                  | Sum of logs and scaled powers                                |
| Laplace                                                   | Sum of distances for a fixed center, sorted data otherwise   |
| Categorical, HalfCauchy, HalfTDist                        | Frequencies of repeated values                               |
| Cauchy, Logistic, TDist                                   | Frequencies of values or distances from a fixed center       |
| Exponential, Gamma, InverseGamma, Beta, Uniform           | Sums, log sums, reciprocal sums or bounds                    |
| Flat, PositiveFlat, TruncatedFlat                         | Endpoints of the sample                                      |
| Dirichlet, Multinomial                                    | Log sums or counts per category and constant terms           |
| MvNormalScale                                             | QR factor of the centered observations and a constant column |
| Repeated group labels such as `μ[group[i]]`               | Separate summaries for the distinct labels                   |
| Repeated means, logits and log rates                      | One summary per distinct combination of fixed inputs         |
| Normal means with known observation scales                | Sum of log scales                                            |
| Shared Normal mean with unequal known errors              | Precision-weighted mean and residual                         |
| Poisson rates with exposures or log offsets               | Total exposure, count and score at the fitted rate per group |
| Shared binomial probability or logit                      | Success and failure totals with each original coefficient    |
| Binomial counts and varying log rates                     | Binomial coefficients and Poisson corrections                |
| Binary logistic regression                                | Sign each design row using its observed outcome              |
| Categorical probabilities from a matrix product           | Count observed pairs and group them by column                |
| Absolute and squared residual sums in `@addloglikelihood` | Sorted distances or centered moments                         |
| Gaussian regression with a fixed tall matrix              | Centered QR factorization when there is an intercept         |
| Grouped Gaussian lines or shared slopes                   | Group means and a projection of the centered data            |
| Balanced crossed Gaussian effects                         | Row and column means and the remaining residual norm         |

For varying log scales, WrenOpt uses the following rules.

| Likelihood                                                          | Work done once                               |
|:------------------------------------------------------------------- |:-------------------------------------------- |
| TDist, Cauchy and zero-centered HalfCauchy                          | Log absolute residuals at a fixed location   |
| Normal, Laplace, Logistic, Exponential and zero-centered HalfNormal | Residuals at a fixed location                |
| LogNormal                                                           | Log observations, residuals and log Jacobian |
| Gamma and InverseGamma with a shared shape                          | Log observations                             |

### Priors passed as arguments

You can pass a scalar prior into the model. WrenOpt leaves the prior and its transform alone.
For example, the only data needed to score these tosses are the numbers of heads and tails.

```julia
@wren function tosses(prior, n)
    p ~ prior
    @iid y ~ Bernoulli(p) size=n
end

data = Bool[true, false, false, true]
fast = optimize_model(tosses(Beta(2.0, 3.0), length(data)) | (; y=data))
```

WrenOpt recognizes univariate priors with plain numeric fields from WrenDists and Distributions.
For conjugate models you can also pass the prior this way to `posterior`, `posterior_draws` and `marginalize`.
In this example, `posterior(fast)` draws from `Beta(4, 5)`. Each set of prior parameters gets its own update.

### Models written with Distributions.jl

The [Distributions extension](ext/WrenOptDistributionsExt.jl) loads automatically. Keep your imports and call `optimize_model(model)`.
WrenOpt converts supported distributions to WrenDists when scoring. This gives both packages the same reductions.
For example, the following loop uses the [regression rule](src/regression.jl). WrenOpt factors the design once, then scores a small triangular system at each proposal.

```julia
import Distributions as D

@wren function trend(x, y)
    a ~ D.Normal()
    b ~ D.Normal()
    s ~ D.Exponential()
    for i in eachindex(y)
        @observe y[i] ~ D.Normal(a + b * x[i], s)
    end
end

x = collect(1.0:100.0)
fast = optimize_model(trend(x, sin.(x)))
```

Sampling still uses the original constructors and random draws. A tracked distribution keeps its type.
For scalar Normal, LogNormal, Exponential, Laplace and Cauchy sites, WrenOpt can use WrenDists when scoring a parameter vector.
Independent Float64 likelihoods can also use Gamma, Beta, Poisson, Categorical, Binomial, Geometric and NegativeBinomial summaries.
For example, repeated NegativeBinomial counts share the same factors of the dispersion parameter.
The count rules require integer observations. Unsupported boundaries retain the source package's mass function.
Bernoulli counts keep the original mass function because Distributions rounds `1 - p` before taking its logarithm.

On the CPU the original constructor checks the parameters. Zero Normal scales, other precisions and extreme counts keep the original density.
For example, a zero scale represents a point mass. A sum of squared residuals cannot distinguish all the cases that matter there.
For traced numbers WrenOpt can construct the native law directly when it can establish support from the model, as for `s` above.
Unsupported calls keep their original code and backend requirements.

For a finite Gaussian mixture, spell out the vector of component laws. For example, use
`@observe @iid y ~ D.MixtureModel([D.Normal(m, s), D.Normal(-m, 1.0)], [p, 1-p])`.
The native Float64 score computes each component's log weight and normalizer once per proposal.
It combines the components on the log scale and can score repeated observations once per distinct value.
A zero probability or singular component keeps the original score. An arbitrary component constructor can run user code,
so WrenOpt leaves that form alone.

### Custom exponential families

For independent observations with a shared parameter, an exponential family has log likelihood

```math
\sum_i \log h(y_i) + \eta(\theta)^\top \sum_i T(y_i) - n A(\theta).
```

WrenOpt can compute both sums once. Each evaluation then needs only the natural parameters
`η` and the log normalizer `A`. The default keeps the first sum to recover the log density of the original data.
Aggressive mode can omit it after checking support.

For example, a Rayleigh distribution with positive scale `s` has density
`x * exp(-x² / (2s²)) / s²` for positive `x`. Given a distribution type
`Rayleigh` with a `scale` field, define one method.

```julia
function WrenOpt.exponential_family(::Type{<:Rayleigh})
    return (;
        statistics=x -> x > 0 ? (log(x), abs2(x)) : nothing,
        canonical=d -> (2 * log(d.scale), -inv(2 * abs2(d.scale))),
    )
end
```

`statistics(x)` returns `(logh, T₁, …)`. Return `nothing` for a row that needs the original likelihood.
`canonical(d)` returns `(A, η₁, …)` in the same order. See the [complete example](test/runtests.jl).
Use pure functions and a distribution whose support stays fixed as its parameters change.
Choose floating-point statistics that preserve the result type and stay accurate after summation.
For example, a raw sum of squares can lose small differences between large readings.
The built-in Normal rule uses centered moments for that reason.

Some rows can also share just one parameter. For `Gamma(r[i], θ)`, the part that depends on
`θ` is `-sum(r) * log(θ) - sum(y) / θ`. WrenOpt keeps each row's log gamma term.
For a known positive scale multiplier `e[i]`, it scores `y[i] / e[i]` at the common scale
and subtracts `sum(log, e)` for the Jacobian.

Division reverses both operations. For example, an Exponential waiting time with rate
`r * e[i]` has scale `inv(r * e[i])`. The joint log likelihood is

```math
n \log r - r \sum_i e_i y_i + \sum_i \log e_i.
```

Only the total time at risk and the log exposure sum depend on the data.
For a Gamma prior on `r`, the total time at risk adds to the prior rate.
The same calculation works for an InverseGamma prior on `t` with scale `t / e[i]`.

## Supported model forms

WrenOpt recognizes WrenDists observations in `@iid`, explicit `iid` calls and loops over all rows.
Writing `d = Normal(μ, σ)` immediately before `@observe @iid y ~ d` gives the same summary as writing the constructor inline.
Each simple indexed observation in an `@batch` can use a different rule.
An ordinary loop can also combine several independent `@observe` statements over the same fixed range.
Reactant can broadcast a scalar density over directly indexed vectors.
Accumulators that need each observation still see the original sites in order.

### Counts with different probabilities

For `NegativeBinomial(r, p[i])`, the coefficient depends on the count and the shared shape `r`.
If the counts are 0, 1 and 2, the three coefficients multiply to `r² * (r + 1) / 2`.
[WrenOpt](src/fixed_rows.jl) counts how many observations reach each positive integer.
Here two reach 1 and one reaches 2. Each proposal needs just two log terms for the coefficient.

With `p[g[i]]`, each group contributes its size times `r * log(p[g])` and its total count times `log1p(-p[g])`.
The coefficient still uses the original counts across all groups. A zero total skips the second term, even at probability one.
For a wide spread of counts, the row calculation can reuse log factorials and `loggamma(r)` or keep WrenDists' log-beta calculation.
The rule recognizes both `NegativeBinomial(r, r / (r + μ[i]))` inside the loop and `p = r ./ (r .+ μ)` before it.
The inline form reads the means directly and avoids an array of probabilities. A conditioned `independent(NegativeBinomial.(r, p))` also qualifies.
Prefer `@batch` on Reactant to avoid an array of distributions.

### Gaussian regression and groups

The [regression rules](src/regression.jl) use QR on tall designs. Centering changes the likelihood calculation.
The caller still supplies the original coefficients. Returning a predictor keeps its array. Tracking it can defer the work until requested.

Writing `a + b*x[i] + c*z[i]` in a loop can give the same reduction as `a .+ X * β`.
WrenOpt collects the fixed `Float64` columns at setup and reads the coefficients in expression order.
It can also sign the columns of a binary logistic regression using the observed outcomes.

A slope can occur in more than one product. For example, a change in slope `d[j]` at time `c[j]`
adds `(t[i] - c[j]) * d[j]` to the trend after that time. A model can write this as

```julia
trend = t .* (k .+ A*d) .+ A*(-c .* d)
loc = trend .+ X*b
```

Here `A[i,j]` indicates whether time `i` has reached change point `j`.
[WrenOpt collects the columns](src/designs.jl) for each coefficient before QR.
Both occurrences of `d` share the columns of `A .* (t .- c')`.
The reduced likelihood multiplies one small factor by the coefficients and a final `-1` for the response.
All coefficients keep their priors and sampler coordinates in default mode.

The rule needs fixed `Float64` matrices and readings, a common Normal noise scale and single-use predictors.
A fixed zero mask can disable a multiplicative term. An active product of two unknowns is nonlinear and keeps the original calculation.

When the noise scale varies by instrument, a single residual norm no longer determines the score.
For `Normal(a + b*x[i], σ[g[i]])`, WrenOpt factors the design and response once for each observed label.
It stacks the small factors for one matrix product. Each group keeps its scale and its original count in the Normal normalizer.
The same calculation works on log readings for `LogNormal`, including the change of variables.
This helps even when every predictor row differs. Short designs and large offsets keep the row calculation.

Consider `Normal(μ[clinic[i]], σ[instrument[i]])` with fixed labels and Float64 readings.
Two readings can share a summary when both labels agree. WrenOpt stores a count, mean and centered sum of squares for each observed pair.
Pooling all instruments within a clinic would lose the residual sum that each scale divides.
The same rule covers a single label vector and a shared mean with group-specific scales.
Other families use their own summaries, including log sums for Beta observations and scaled powers for fixed-shape Weibull observations.

| Model expression                            | What the rule needs                                                                                                                                                                    |
|:------------------------------------------- |:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Normal(a + b*x[i], σ)` or `μ = a .+ X * β` | A fixed design and shared scale. Fixed columns can include `log.(x)` or `sqrt.(x)`. Float32 designs keep the original product. Integer covariates need a precision check on the slope. |
| `Normal(μ[i], σ * e[i])`                    | Known positive errors. Divide the response and design by the errors before QR. Subtract `sum(log, e)` from the score. LogNormal also subtracts `sum(log, y)`.                          |
| `Normal(μ[g[i]], σ * e[i])`                 | Each group needs only a precision-weighted mean, a residual and normalization terms. The errors can differ within a group.                                                             |
| `a[g] .+ b[g] .* x`                         | Center both variables within groups. Constant covariates contribute no slope residual. Either coefficient can be shared.                                                               |
| `a[g] .+ X * β`                             | Consecutive labels from 1 and at least twice as many rows as groups. One QR factor handles within-group deviations. Only the means need the intercepts.                                |
| `a[g] .+ b[h]`                              | Equal counts allow separate row and column summaries. For uneven replication, store counts and means only for observed pairs and pool the within-pair residuals.                       |
| `@track a = μ .+ τ .* z`                    | A native grouped likelihood can read one effect at a time while tracking still returns the full vector.                                                                                |

In a [conditional AR(p) model](src/series.jl), a loop over `t = (p+1):length(y)` can use the first `p` observations as history.
WrenOpt turns `μ += β[k] * y[t-k]` into a fixed lag matrix. Differencing fixed data gives the same opportunity for the AR part of ARIMA.

An estimated moving-average coefficient changes the history on every proposal. For `x[t] = a + b * (y[t-1] - x[t-1])`,
WrenOpt can score each state immediately. This works for a changing scale too, as in GARCH.
It requires a local vector, one initial value, one lag and a single observation loop. Returning the path keeps the vector.
For a shared Normal scale, WrenOpt accumulates the squared residuals and scores the scale once.

Suppose `s[t] = sqrt(a + b * (y[t-1] - μ)^2 + c * s[t-1]^2)` and the observation
is `Normal(μ, s[t])`. The next step only needs `s[t]^2`. WrenOpt scores the initial
scale as supplied, then carries the variance and uses its logarithm directly.
This avoids a square root and a square on every subsequent step. The rule
requires a `Float64` state and nonnegative terms. With signed terms, cancellation
can expose the rounding of the square root, so WrenOpt keeps the scale.
For a run of ordinary variances it takes the log of a product of up to 16 terms.
Only variances between `2.0^-30` and `2.0^30` enter these products. This keeps both the product and its reciprocal finite.

With `aggressive=true`, WrenOpt also changes the sampler coordinates when `a ~ PositiveFlat()`
and `c` has a flat or uniform prior between zero and `1-b`. The data often constrain the
long-run variance `a / (1-b-c)` more tightly than either coefficient. Increasing `a` then
requires a smaller `c`. WrenOpt shifts the log odds of `c/(1-b)` by twice the log of `a`
relative to a fixed reference. This follows the constant-variance curve at the midpoint
of the interval. The shift has unit Jacobian. Draws still contain the original coefficients.

### Count models

Suppose every row and column pair occurs `r` times and its Poisson log rate is `a[i] + b[j]`.
The observed counts enter the linear term only through their row and column totals.
The total rate is `r * sum(exp, a) * sum(exp, b)`. WrenOpt shifts both vectors before exponentiating to avoid overflow.
It checks every cell for equal replication and keeps the original log factorials for the normalized score.

| Model expression                          | What stays in the score                                                                                                                     |
|:----------------------------------------- |:------------------------------------------------------------------------------------------------------------------------------------------- |
| `Poisson(λ[g[i]] * e[i])`                 | Group totals for counts and exposures, plus the score at the fitted rate.                                                                   |
| `PoissonLog(η[g[i]] + offset[i])`         | Shift offsets by their maximum before summing exponentials. Distinct rates can use cached factorials where Float64 subtraction is accurate. |
| `NegativeBinomial(r, p)` with sampled `r` | Count how many rows reach each threshold. A histogram handles sparse counts. The first log factor uses `log(r)` for accuracy near zero.     |
| `η = X * β` then `BernoulliLogit(η[i])`   | The observed outcomes sign the fixed Float64 design and any scalar intercept.                                                               |

Native Float64 scores can also use a vector of logits from a nonlinear predictor.
For Bernoulli observations, the outcome selects the sign of each logit.
For Binomial observations, rows with the same trial count share a multiplier on the sum of the softplus terms.
Each row keeps its own logit and binomial coefficient. Large trial counts or too many distinct counts keep the row formula.

### Vector observations and repeated predictors

For `@observe @iid Y ~ Dirichlet(α) size=size(Y, 2)`, each column is a draw. WrenOpt checks every column.
Multinomial observations keep the original score for Float32 probabilities to preserve factorial rounding.

For latent draws such as `@iid p ~ Dirichlet(α) size=n`, each column has its own simplex coordinates.
The [native Float64 score](src/coordinates.jl) restores the columns into one matrix.
With Plaice 0.1.8 or later, it computes both sides of each split from the same exponential.
This retains the remaining probability even when the fraction taken rounds to one.
Earlier releases clip the probabilities. WrenOpt uses their matrix transform and groups four Jacobian factors per logarithm.
If a final stick is tiny, it leaves that Jacobian to Plaice to preserve reverse derivatives.
With `α` written as `ones(k)`, each valid column contributes `loggamma(k)`.
A sampled concentration that happens to equal one still needs its derivative, so it keeps the full prior score.

The [predictor rules](src/predictors.jl) group repeated pairs in `a[g] .+ b .* x` or identical rows of a fixed Float64 design.
For `Poisson(exp(a + b*x[i]))`, they compute the exponential once per distinct input.
An explicit `logistic` link also stays in the score. It can round to exactly one even at a finite logit.
The rules need at least twice as many rows as distinct predictors. The search can stop after 128 distinct inputs.
This can miss later repeats. The ordinary row scores still work.

Grouping must keep each observation's coefficient. With a shared probability, 1 success in 2 trials and 2 in 4 have mass
`12p³(1-p)³`. Pooling the trials would give `20p³(1-p)³`.

For `Categorical(P[:, group[i]])`, a table of counts needs one log probability per observed outcome and group.
Unused entries contribute nothing, even when their probability is zero.
For `P = A * B`, known dimensions and valid indices allow one dot product per observed pair.
A topic model can share repeated word and document pairs. For a growing partition, `Categorical(vcat(counts[1:k], α) ./ total)`
can read the chosen weight directly from local counts. Draws still visit the categories and subsequent observations see updated counts.

### Small Gaussian factors

For `fit = W * Z .+ μ`, a native Normal score can consume each entry directly when it is the only reader.
One or two factors qualify. Larger products keep matrix multiplication.

For `V = X' * X + d * I`, an iid `MvNormalScale` observation must be the sole reader of `cholesky(Symmetric(V)).L`.
The [factor rule](src/factors.jl) replaces a large factorization with one over the rows of `X`.
The native rule requires a positive shift large enough to resolve in Float64.
Reactant can use an equivalent least squares problem for up to eight factors.

### Gaussian process covariances

A regularly spaced grid has many more pairs of inputs than distinct distances.
For a fixed matrix of squared distances, WrenOpt can recognize a helper of this form.

```julia
covariance(d, s, l) = s^2 .* exp.(-0.5 .* d ./ l^2)
```

The native Float64 rule checks the helper's operations and bindings without executing it.
On a regular grid one kernel value fills two matching diagonals.
WrenOpt checks the entire distance matrix before using this symmetry.
For other grids, up to 256 repeated distances can share a lookup. Larger irregular tables keep the original expression.
Two such kernels added with `.+` can share the same plan.
The diagonal adjustment, Cholesky factorization and any check for factorization failure stay in the model.
Expect little gain when the factorization dominates or the distances rarely repeat.

### Fixed selection matrices

For fixed `C`, a column with a single one selects a column of `A` in `A * C`.
A native [submodel](src/trace.jl) that uses `C` only for its dimensions and that product can store one index per column.
Empty columns select zero. Repeated columns add to the same gradient entry. A custom multiplication method still receives a dense matrix.

For `cumsum(steps * C; dims=2)`, steps must occur once in order.
WrenOpt accumulates the short sequence and repeats levels on empty days. Weighted or reordered events keep the original calculation.

### Delays and recurrences

With reporting probabilities `[0.2, 0.3, 0.4]` at lags zero through two, the shares visible for the last three days are
`[0.9, 0.5, 0.2]`. The missing tail stays outside the window.

| Loaded packages                                                    | Automatic native rule                                                                                                                                                     |
|:------------------------------------------------------------------ |:------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [ComposableRecurrences](ext/WrenOptRecurrencesExt.jl)              | Compute `Convolution(p)'(ones(rows, days))` with one cumulative sum in lag order. Solve `growth` for one independent stratum as a scalar and return a one-element vector. |
| [CensoredDistributions and Distributions](ext/WrenOptDelaysExt.jl) | Share boundaries in `delay_masses(d, n)` for Float64 Gamma, LogNormal, Weibull and Exponential delays. Keep the uniform offset and unit bin width.                        |
| [EpiAwareADTools](ext/WrenOptGammaExt.jl) with the delay packages  | Also share the Gamma partial first moment at each boundary.                                                                                                               |

For a LogNormal delay, each boundary needs the probability and the first moment up to that time.
The moment equals the mean times the CDF of a second LogNormal with log location `μ + σ²`.
Adjacent days reuse both values. WrenOpt leaves extreme tails and very narrow relative windows to the censoring package.

These packages are optional. Reactant traces the original operators. Each [extension suite](test/extensions) runs in its own CI environment.

### Hidden Markov models

The [tracked quantities example](../docs/src/howtos/tracked-quantities.md) computes a likelihood and a most likely state sequence.
Each likelihood step needs only the current state probabilities. The [HiddenMarkovModels extension](ext/WrenOptHiddenMarkovModelsExt.jl)
keeps those probabilities in a tuple and adds one score per observation. This avoids storing two matrices with a column per time step.
Wren still calls `viterbi` when you request the tracked path.

Load HiddenMarkovModels, condition on the observations and call `optimize_model(model)` as usual.
The native rule handles two to five states with dense, time-independent transitions and Float64 parameters.
The initial probabilities, transition matrix and emission vector can use ordinary arrays or static arrays.
The filter accepts `Normal` and `Categorical` emissions from either WrenDists or Distributions. The transition probabilities can be sampled.
Only the filter uses the converted emissions. A tracked HMM keeps its original distributions.
For repeated categorical labels with positive probabilities, WrenOpt can compute the emission weights once per label per proposal.
The filter still applies those weights in observation order.

Each observation site can score a `Vector{Float64}` or `Vector{Int}`.
For independent sequences, use a loop such as `for i in eachindex(lengths)` with a conditioned site `y[i] ~ ...`.
The filter restarts from the initial probabilities for each sequence. Concatenating the data would instead add a transition between sequences.

With a shared `h` and `y[i] ~ h`, the native WrenDists categorical filter can also reuse common histories.
For example, `[1, 2]`, `[1, 2, 1]` and `[1, 2, 2]` share their first two updates.
A prefix tree stores the order of the updates. Each proposal computes new probabilities and a cumulative score at each node.
Every sequence contributes its terminal score, including duplicates.
This requires a single conditioned panel of integer vectors and enough shared prefixes to halve the number of updates.

The site can use the HMM directly. A wrapper can also delegate its entire score to `logdensityof(d.hmm, y)`
or `logdensityof(make_hmm(d), y)` when the helper constructs the HMM. WrenOpt preserves the helper call and the wrapper's sampling law.
The concrete HMM type and state count determine which score runs. A changed model alone does not establish a speedup.

The rule uses the same scaling as HiddenMarkovModels. Extreme emissions can still underflow.
Custom forward loops, including log-domain calculations, keep their original code. Reactant also uses the original code.

### Symmetry

For logits `θ[home[i]] - θ[away[i]]`, reversing the teams swaps wins and losses. Each row keeps its binomial coefficient.
For Normal differences, reverse the observed difference. A home advantage breaks this symmetry.

Cauchy, Logistic and Student's t observations at −1 and 5 can share one evaluation around a fixed center of 2.
When the center moves, only identical observations can share that evaluation.

### Student and Cauchy tails

When most readings differ, a frequency table can cost more than a direct pass.
For shared Student, Cauchy and half-distribution parameters, the [native Float64 score](src/statistics.jl) can still share work.
It computes the scale factor once and groups the terms `log1p((x - μ)^2 / (ν * σ^2))` in blocks of 32.
A Cauchy uses `ν = 1`. The same rule applies to long vectors of independent latent draws.

For two squared residuals `a` and `b`, the product `(1 + a) * (1 + b)` minus one is `a + b + a*b`.
Keeping the difference from one preserves small contributions. Each block needs one logarithm.
The source distribution still supplies the normalizer, including the probability of truncation.
WrenOpt keeps the original calculation for narrow scales, extreme residuals, unsupported numeric types and device traces.

### Explicit likelihood terms and repeated calculations

The [simplifier](src/simplify.jl) applies these identities to likelihood terms. Rounding a bound or integer conversion could change the support.

| Expression                                 | Reduction                                                                                                                                                                               |
|:------------------------------------------ |:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `@addloglikelihood -sum(abs2, y .- μ) / 2` | Use centered moments, or QR for a regression residual. For absolute deviations, use two binary searches. Ties retain the original absolute value. Traced arrays use a direct reduction. |
| `exp.(-0.5 .* distances ./ ρ^2)`           | Evaluate each distinct distance once. Restore shape and order or weight the sum by frequency.                                                                                           |
| `sum(exp.(x .+ a))`                        | Store `m = maximum(x)` and `sum(exp.(x .- m))`. Multiply by `exp(m + a)` at evaluation. Reversing the sign in aggressive mode uses the minimum.                                         |
| `sum(abs2, (y .- μ .- bias) ./ 2.0)`       | In aggressive mode, shift the mean and scale both the mean and the residual norm. A reciprocal such as `a ./ (y .+ b)` keeps its original calculation.                                  |

A penalty can span several assignments. WrenOpt checks shapes and removes single-use intermediates in reverse order.
A return, a second reader or a possible error keeps the work. Separate arrays, sample sites and the implicit return stay distinct.

### Survival likelihoods

For a constant hazard `r`, the log likelihood `sum(event .* log(r) .- r .* time)` needs an event count and total time at risk.
For log rates `z = a[group]`, the corresponding sum `sum(event .* z .- time .* exp.(z))` needs those totals per group.
Censored observations contribute exposure even when the event flag is zero.
The durations can be fixed positive times or differences `stop .- start`.

In a Cox model with a fixed risk matrix `R`, tied events can repeat rows of `R`.
The term `sum(log.(R * exp.(η)))` can use one row per distinct risk set and weight each log denominator by its multiplicity.
This preserves the model's treatment of ties.

If the sets are nested, the same term can use a running sum even when every event time differs.
WrenOpt orders subjects by the number of sets that contain them. It verifies that every row selects a prefix of that order.
Each new subject then contributes one hazard to the sum. Tied events share a denominator.
The scan preserves the overflow behavior of the original matrix product, including zero times an infinite hazard.
A few distinct sets can cost less as a short matrix product. Nonnested rows still qualify for the repeated-row rule.

## Exact inference

Use a model with fixed data. These calls also accept the result of `optimize_model`.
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

### Independent draws without a normalized score

For the same two groups, this call repeatedly draws from `posterior(model)` with the supplied random number generator.

```julia
draws = posterior_draws(Xoshiro(42), model, 1_000)
result = simulate(model, first(draws))
```

A batch can use a faster sampler for the same conditional law. For example, a regression can draw the residual precision directly from a Gamma distribution.
The same seed can therefore give different draws from repeated calls to `parameters(post, rng)`, a batch and a reconstructed chain.

Some models admit independent draws even when we cannot compute the posterior normalizer.
For example, consider a Normal regression with a half-Cauchy prior on the noise scale.
After integrating the coefficients, the residual sum of squares gives an inverse gamma proposal for the variance.
The prior and the projections onto the design columns supply a correction.
[Rejection sampling](src/draws.jl) accepts a proposal with probability proportional to that correction.
For a Student intercept, the correction also includes its prior density.
Each accepted draw gets a fresh set of conditional coefficients.

The schools model below has a different proposal. Integrating the effects and the population mean leaves one scale.
WrenOpt draws that scale from its half-Cauchy prior and uses the marginal likelihood for acceptance.
The observation errors and the prior on the mean determine a fixed covariance.
Adding the squared scale shifts all its eigenvalues by the same amount, so one factorization serves every proposal.

Each proposal needs a bound over the full support. Poor bounds can make rejection sampling impractical.
WrenOpt normally requires at least 1% average acceptance and allows 10,000 attempts per draw.
For the Laplace slopes below it accepts a lower bound of 0.2% and allows 50,000 attempts.
In both cases the chance of exhausting the budget is at most `exp(-100)` per draw under the bound.
If no direct method applies, `posterior_draws` throws `ArgumentError`. Try `marginalize` and sample the remaining parameters.
Use `posterior` when you need a model that scores the normalized posterior.

#### Laplace location and scale

```julia
@wren function readings(y)
    m ~ Normal()
    b ~ InverseGamma(2.0, 3.0)
    @observe @iid y ~ Laplace(m, b)
end

data = readings([0.0, 1.0, 1.0, 2.0, 9.0])
draws = posterior_draws(Xoshiro(42), data, 1_000)
```

Here the data enter through `T(m) = sum(abs, y .- m)`.
After integrating `b`, the likelihood of `m` is proportional to `(3 + T(m))^(-2 - length(y))`.
The [sampler](src/laplace_draws.jl) sorts the readings once and records how fast the error grows on either side of the median.
It can then evaluate `T` by binary search.

The error is convex. Beyond a point on either side of the median, the line from the minimum through that point bounds the error below.
This gives a proposal with a flat center and two power tails. The acceptance test uses the exact error and the prior on `m`.
After acceptance, draw `b` from `InverseGamma(2 + length(y), 3 + T(m))`.

A fixed scale gives exponential tails. A Gamma or Exponential prior on the reciprocal scale works too.
The location prior can be Normal, Laplace, Uniform, Flat, PositiveFlat or TruncatedFlat.
A tight location prior can make the acceptance bound too small. You can still call `marginalize(data, :b)` and sample `m`.

#### Gaussian regression with Laplace slopes

A trend can have a Gaussian intercept and Laplace changes in slope. The [Gaussian integral](#integrate-only-the-gaussian-coefficients)
leaves the changes and the noise scale. With one vector of up to 64 independent, zero-centered Laplace slopes
and a zero-centered half-Normal noise prior, [the sampler](src/laplace_draws.jl) can sometimes draw all of them directly.

The design tells us which slopes the data measure well. Use a Gaussian proposal for those slopes.
For the rest, tilt the two exponential tails toward the data. A triangular factorization lets us check
one residual at a time and reject a poor proposal before drawing all the slopes.
Each row waits until its last coefficient arrives. Rejected proposals often need only a few rows.
The test includes the prior penalties and the determinant from the Gaussian integral.
A separate lower bound from Jensen's inequality decides whether to try the method.
An exact fit, a nearly singular Gaussian block or an inadequate bound rules it out.

#### Logistic and Poisson regression

For example, a logistic regression can have a proper posterior even with flat priors.

```julia
@wren function votes(X, y)
    a ~ Flat()
    @iid b ~ Flat() size=size(X, 2)
    η = a .+ X*b
    @batch for i in eachindex(y)
        @observe y[i] ~ BernoulliLogit(η[i])
    end
end

X = reshape([zeros(80); ones(80)], :, 1)
y = repeat([1, 0, 0, 0], 20)
draws = posterior_draws(Xoshiro(42), votes(X, [y; 1 .- y]), 1_000)
```

Here the two logits are `a` and `a + b[1]`. The linear change of variables has a constant Jacobian.
With flat priors on the coefficients, the two probabilities have independent `Beta(20, 60)` and `Beta(60, 20)` posteriors.
WrenOpt draws both and recovers the original coefficients. A zero count of successes or of failures would make that cell's posterior improper.

The same calculation works when the distinct design rows form a square, well-conditioned matrix and all coefficient priors are flat.
For Poisson counts, the rate in each cell follows a Gamma law with shape equal to the total count and rate equal to the number of rows.
Each cell must have a positive total.

More generally, the [regression sampler](src/glm_draws.jl) supports small fixed designs with Bernoulli or Binomial logits and Poisson log rates.
Each of the 16 or fewer coefficients needs a fixed Normal, flat or bounded uniform prior.
Repeated design rows share one predictor. WrenOpt adds the responses and trial counts in each group.
For a Poisson model, a group of `k` rows contributes `k * exp(η)` to the total rate. WrenOpt adds `log(k)` to its log rate.

WrenOpt finds a center near the mode and uses the local curvature to rescale the coefficients.
A bound on how fast the curvature can change gives a proposal with exponential tails.
The center only helps choose the proposal. The acceptance test corrects for the full posterior.

For each proposal, WrenOpt estimates the change in log density with a cubic polynomial.
A small matrix of products of design columns bounds the error in the proposed direction.
When the bounds disagree on acceptance, WrenOpt sums the exact changes over the rows and tests the same uniform variate.
Separation, an ill-conditioned design or a poor acceptance bound can rule out this method.

#### Poisson regression with a Gaussian effect per count

A row can have log rate `(X*b)[i] + e[i]`, where the effects are independent `Normal(0, σ)` draws.
The [joint sampler](src/poisson_draws.jl) supports a uniform scale starting at zero or a zero-centered half-Normal scale.
It accepts the same coefficient priors as the fixed regression above.

When `σ` is small, each effect stays close to zero. WrenOpt bounds its conditional density around its mode.
A short interval covers the error in a cubic estimate of that mode. Wider errors trigger a numerical solve.
For large `σ`, the observations can tell us more about the log rates than about the individual coefficients.
A positive count then suggests a log-Gamma proposal for its log rate. Rows with zero counts keep their Gaussian effect proposals.
A QR factorization supplies the coefficients conditional on the proposed rates.

These bounds only determine which values to try.
The acceptance test includes the Gaussian effects, the Poisson probabilities and both the scale and coefficient priors.
The method can decline a model with too few positive counts to constrain the design.

#### Binomial regression with a Gaussian effect per count

Suppose four combinations of two treatments have separate logits. A regression with an intercept, both main effects and their interaction gives the same four coordinates.
The [Binomial sampler](src/binomial_draws.jl) uses this change of variables whenever the distinct design rows form a square, well-conditioned matrix.
It draws a logit for each group and a Gaussian effect for each row, then solves for the original coefficients.
The acceptance test includes the original priors. WrenOpt also accounts for the shared shift if the model subtracts the mean effect.

Near zero, the proposal uses bounds on the curvature of each Binomial log likelihood.
Each group has its own upper bound. After a whole group, the remaining groups and the coefficient prior can only lower the acceptance probability.
WrenOpt draws one uniform threshold in advance and skips the rest of a proposal once it falls below that threshold.
At large scales, an interior count `0 < y < n` gives a simple alternative.
With a flat prior on the logit, the corresponding probability has a `Beta(y, n-y)` posterior.
WrenOpt uses these Beta draws to propose the logits. Rows with zero or all successes keep their Gaussian effect proposals.

The method accepts Normal or flat coefficient priors. The scale can have a half-Cauchy, half-Normal, exponential or bounded uniform prior starting at zero.
It can also come from a Gamma prior on the precision. An unbounded scale requires at least one interior count per group.

#### Capture histories and ordinary Binomial panels

Suppose each individual has `n` chances of detection and a logit `logit(p) + s*z[i]`.
The [panel sampler](src/capture_draws.jl) shares one proposal across individuals with the same count.
Each still gets a separate standard Normal effect. The method uses a uniform prior on `p` and a uniform scale starting at zero.
It accepts up to 16 trials and 1,024 individuals, with an upper bound of at most five on the scale.

A zero count can also mean that an individual was absent. Let `w` be the membership probability with a uniform prior.
A known member contributes `log(w)` as well as the Binomial score.
An unclassified zero contributes `log((1-w) + w*(1-pᵢ)^n)`, where `pᵢ` includes the individual effect.
WrenOpt sums over the number of unclassified zeros that came from members. It then samples which rows those were.
If there are `D` known members and `r` active rows among `U` unclassified zeros, the conditional law of `w` is `Beta(D+r+1, U-r+1)`.
The row lists must partition the effects. Changing either mixture weight can change the posterior, so the matcher checks the whole term.

The zero-count sum alone also helps `optimize_model`. For logits `η` and a fixed `n` from 1 to 16, it recognizes

```julia
sum(logaddexp.(log(w) .- n .* log1pexp.(η[rows]), log1p(-w)))
```

A native Float64 evaluation reads the selected logits directly and shares one logarithm across up to 16 rows.
It keeps the small probability of at least one detection even when the zero probability rounds to one.
The original expression still handles boundary weights and Reactant tracing.

At a fixed logit, the part of the log likelihood that depends on the parameters is linear in the observed count.
WrenOpt uses that relation to build proposals for all observed counts in one pass.
A bound from the corners of a parameter cell can reject a candidate before any effects are drawn.
The Gaussian grid keeps both tails. Rare counts can trigger a second attempt with a wider grid.

#### Grouped Normal regression

The [group sampler](src/group_draws.jl) can also draw the two unknown scales in a regression with varying intercepts and shared slopes.
Write `σ` for the measurement error and `τ` for variation between groups.
After the coefficients are integrated out, the design weights depend on the ratio `τ/σ`.
Within each interval of ratios, the two endpoints bound the determinant and residual sum of squares.
The largest group weight also bounds how fast the two terms change between the endpoints.
WrenOpt uses this to propose `σ²` at the sampled ratio. A Pareto tail covers arbitrarily large ratios.
The acceptance test uses both priors and the exact integrated likelihood. The accepted factor also supplies the conditional coefficient draw.

With [fixed group priors](src/county_draws.jl), a least squares fit supplies the proposal for the noise variance and all coefficients.
The Normal priors shift the proposed coefficients toward their prior means.
After that shift, a penalty on large noise variances remains. WrenOpt uses it to propose smaller variances more often.
The acceptance test corrects for both changes.

With [two balanced sets of effects](src/contrast_draws.jl), as in Rats and Pilots, group differences supply two more variance proposals.
Each contrast variance includes the measurement variance. Near that lower limit, WrenOpt proposes the group scale directly.
This keeps values near zero in the posterior even when most variation comes from measurement error.

Groups can also have different sizes and different predictor values.
With independent Normal priors on the two population means and zero-centered half-Normal priors on all three scales,
the [joint proposal](src/parent_draws.jl) can cover both scale ratios at once.
It uses finer intervals where the bounds are loose and leaves both tails unbounded.
A single solve gives both population coefficients. WrenOpt then draws each group's intercept and slope together.
For precise observations the centered update starts from the measured value, so a distant prior mean cannot erase it by cancellation.

#### Autoregressive moving averages

For an ARMA(1,1) series the next prediction uses the last observation and the last prediction error.
At a fixed moving-average coefficient `θ`, the errors follow a regression in the intercept and autoregressive coefficient.
The [ARMA sampler](src/arma_draws.jl) bounds that regression over short intervals of `θ`.
It draws the noise variance and regression coefficients together, then checks the actual residuals.
The first prediction can be the intercept `μ` or `μ + ϕ*μ`, where `ϕ` is the autoregressive coefficient.

The three coefficients have Normal priors. The noise scale takes a zero-centered half-Normal or half-Cauchy prior.
These priors allow `abs(θ) > 1`. In this region, tiny changes in the first error can grow exponentially.
WrenOpt uses `1/θ` and a correction for the first error to evaluate proposals there.
It declines the whole method if rounding draws to the original coordinates could spoil the score for appreciable posterior mass.

#### Gaussian processes on a line

For a small Gaussian process with a fixed mean, the [GP sampler](src/gp_draws.jl) can draw the length scale, signal and noise jointly.
It recognizes a squared exponential covariance `α^2 .* exp.(-0.5 .* D ./ ρ^2)`, where `D` contains squared distances on a line.
The diagonal can contain either `σ` or `σ^2`. The two cases have different changes of variables.
The length scale has a Gamma prior. The other two parameters have zero-centered half-Normal priors.

The sampler proposes the total variance and the fraction due to the signal.
Two eigendecompositions bound a range of length scales, so most rejected proposals need no new factorization.
For each accepted draw WrenOpt checks the full covariance with a Cholesky factorization.
Repeated locations, very smooth responses and large matrices can prevent a useful bound.

#### Two-component mixtures

Suppose `φ` contains two word distributions and each column of `θ` gives a document's topic proportions.
Both sets of columns have independent Dirichlet priors. An observed word in document `j` has probabilities `(φ * θ)[:, j]`.

If the same word occurs 100 times in one document, only 101 counts can go to the first topic.
The [mixture sampler](src/mixture_draws.jl) counts those splits and integrates both simplex matrices.
Cells that share neither word nor document can be proposed independently once the other counts are fixed.
An acceptance step accounts for the shared topic totals. Conditional Dirichlet draws then recover both matrices in their original order.

This works best when a few word and document pairs account for many observations.
WrenOpt checks the number and size of the tables before building them.
For many distinct pairs, try integrating the [short documents](#other-marginal-models) instead.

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

When several schools report the same error, their marginal observations share a Normal distribution.
WrenOpt can summarize their `Float64` readings together. A single shared error needs just one summary, even when the error is a parameter.
Reconstruction still uses each school's own reading and error in the original order.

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

For a Wren chain, pass all the draws at once.

```julia
using Wren
chain = Wren.nuts(rng, small, 1000, 4; progress=false)
restored = reconstruct(rng, chain)
```

WrenOpt reads each retained parameter column once. It visits iterations in
order within each chain, using the same RNG as a loop over individual draws.
When every draw has the same whole sites, WrenOpt writes the output columns
directly. Indexed sites or varying names use WrenCore's general chain builder.
The new chain keeps the iteration and chain labels. It contains the original
model's parameters, tracked quantities, return values and log scores. Read
sampler diagnostics from `chain`, since NUTS sampled the smaller model.

### Integrate only the Gaussian coefficients

In the trend above, suppose `k` has a Normal prior and `b` has independent Normal priors.
The slope changes `d` have Laplace priors. Keep them and the noise scale in NUTS.

```julia
small, reconstruct = marginalize(model, :k, :b)
chain = Wren.nuts(rng, small, 1000, 4; progress=false)
restored = reconstruct(rng, chain)
```

The [calculation](src/designs.jl) subtracts each fixed prior mean from the response through its design column.
It multiplies that column by the prior standard deviation. This gives a standard Normal prior in the new coordinates.
QR compresses the joint design and response. An SVD of the Gaussian block then separates independent directions.
A direction with singular value `s` contributes variance `σ² + s²`, including when `s` is zero.
The other directions keep variance `σ²`. Both terms enter the density with their normalizers.

Reconstruction draws the Gaussian coefficients jointly given each retained draw and the observations.
The rule accepts fixed scalar and iid Normal priors and `MvNormalScale` with a fixed diagonal scale.
A coefficient that also enters another score stays in the model. Requesting its removal explicitly raises an error.

If a single vector of correlated slopes remains, try `optimize_model(small; aggressive=true)` before calling `nuts`.
WrenOpt can use the projected design and a fixed reference scale to choose new coordinates for Normal or Laplace slopes.
The score still uses the sampled noise scale. The chain keeps the original slope values, so the same `reconstruct` works.

A likelihood can sit inside a top-level `if !prior_only` when `prior_only` is a fixed Boolean model argument.
`marginalize` follows the selected branch before it counts uses of each coefficient.
In the PosteriorDB Diamonds model this removes 24 Gaussian slopes. NUTS samples the intercept and noise scale.
Reconstruction recovers the slopes and the intercept on the original predictor scale.
A whole chain shares a single preparation of the original model's normalized score.
This avoids another pass over the observations for every draw when a regression summary applies.
A switch that depends on a sampled value cannot select a fixed likelihood.

### Integrate means that share a variance

Suppose `v ~ InverseGamma(α, θ)`, `μ ~ Normal(m, sqrt(v/k))` and `y[i] ~ Normal(μ, sqrt(v))`.
Integrating `μ` first leaves a likelihood for `v` that updates the inverse gamma prior.
For `n` readings, the shape increases by `n/2`. The scale increases by

```math
\frac12\left[\sum_i (y_i-\bar y)^2 + \frac{kn}{k+n}(\bar y-m)^2\right].
```

Several means can share `v`. Each contributes its own update, including the normalization for integrating the mean.
For LogNormal observations the calculation uses log readings and retains the change of variables.

`marginalize(model)` can remove the variance once every use has a matching update.
Reconstruction draws the variance first, then each mean given that variance.
Use `marginalize(model, :μ)` to retain `v`. WrenOpt can still remove the mean if another term needs the variance.

### Integrate population means in a grouped regression

Suppose group intercepts and slopes follow Normal distributions with separate population means.
Give the two means independent Normal priors.
If every group shares a centered design, the intercept and slope describe orthogonal directions.
For each direction, differences between groups carry no information about the population mean.
Only the average depends on it. [WrenOpt integrates that average](src/lines.jl) with the population prior
and keeps the separate variance of the differences.

For example, the Rats model has 30 intercepts, 30 slopes, two population means and three scales.
`marginalize(model)` leaves the three scales. Reconstruction draws the population means first,
then the group effects given those means. Use `marginalize(model, :alpha, :beta)` to sample both means yourself.

When group sizes or predictors differ, the two means can be correlated.
WrenOpt combines each group's average and its slope contrast in a joint two-parameter Gaussian update.
Groups with the same design moments share a determinant. A constant predictor contributes only the group average.
This also works with a shared intercept and varying slopes. Another score that uses a population mean can prevent the joint update.

### Groups that share a response curve

A patient's response over time can have a common shape and a different amplitude for each patient.
The [profile rule](src/profiles.jl) leaves the curve function in Julia.
It only needs to recognize the calculation that uses the curve.

```julia
curve = response.(times, speed)
levels = peak[group] .* curve[visit]
@batch for i in eachindex(y)
    @observe y[i] ~ Normal(levels[i], noise)
end
```

With fixed group and visit indices, native scoring can read each level directly.
If a positive exposure multiplies both the mean and the noise, WrenOpt also keeps the exposure's log density correction.
Tracking a level still returns its original value.

Suppose `μ` has a fixed Normal prior and the amplitudes have independent `Normal(μ, s)` priors.
When the curve and other scores use neither `μ` nor the amplitudes, `marginalize(model)` can integrate both.
Each reading updates the population mean and one conditional amplitude. Missing visits and empty groups work too.
When more groups than visits share one schedule, only the average curve depends on the population mean.
A QR factor stores the differences between groups. Each proposal then costs the same for 100 and 1,000 groups on that schedule.
Reconstruction still returns every amplitude.

With `LogNormal(μ, s)` amplitudes the readings depend on the amplitudes themselves.
WrenOpt integrates only `μ` and shifts each log amplitude by the size of its group’s curve relative to the noise.
The shift changes sampler coordinates. Returned amplitudes stay in the original units.

### Integrate shared slopes or crossed effects

When groups share slopes, their sizes can differ. After integrating the intercepts, group `g` has mean error
variance `τ^2 + σ^2/n[g]`. Here `τ` describes variation between intercepts and `σ` describes measurement error.
WrenOpt combines these means with the within-group regression and the Normal priors on the shared coefficients.
Groups with the same count can share a weight. Reconstruction draws the population coefficients jointly, then the intercepts.
In the hierarchical Radon example, `marginalize(model)` leaves two scales. Use `marginalize(model, :alpha)` to retain the population coefficients.
The [group sampler](#grouped-normal-regression) can sometimes draw the scales directly too.

A shared intercept and varying slopes give the same calculation after rotating each group's observations along its predictor.
The sum of squared predictor values replaces the group count. If all those values are zero, the group supplies no slope information.
Its observations still inform the intercept. Reconstruction draws its slope from the conditional prior.

For crossed effects such as `a[row] .+ b[column]`, the rule needs equal replication in every cell.
Subtract the grand mean. Row contrasts now contain no column effects, and column contrasts contain no row effects.
Only the grand mean couples the two families. WrenOpt integrates it once and keeps the remaining measurement error.
In the Pilots example this leaves three scales. Reconstruction draws the coupled averages and the zero-sum deviations.

### Integrate Gaussian paths on a common time grid

Consider measurements at the same times for units nested in groups.
A unit and its group each have a Gaussian path and a random intercept.
A fifth effect shifts every observation at the same time. The measurement errors are independent Normals.

```julia
small, reconstruct = marginalize(model)
chain = Wren.nuts(rng, small, 1000, 4; progress=false)
restored = reconstruct(rng, chain)
```

[The panel rule](src/panels.jl) separates each group into a mean and differences from that mean.
Subtracting the mean cancels the group and time effects. Only the means still depend on the shared time effect.
WrenOpt integrates it with a Gaussian regression over the means. It keeps all density constants and the original covariance checks.

On the CPU, groups of equal size can share a factor even when their unit intercept scales differ.
A rotation puts the constant time direction last. Changing the intercept variance then changes only the last Cholesky pivot.
WrenOpt factors the contrast covariance once and the mean covariance once per distinct group size.
Groups of the same size also share design rows in the final regression. WrenOpt keeps a weighted mean
and adds the squared differences to the score. It retains each group's determinant and normalization.
Reactant and poorly conditioned rotations use the separate group solves.

The model must use five independent standard Normal arrays. Two matrix products form the paths.
The unit intercept scale varies by group. The group, time and measurement scales are scalar.
Each unit needs exactly one reading per observed time, with consistent group labels.
Observation order and group sizes can vary. Request all five sites together or omit the names.

Reconstruction draws the five arrays and measurement noise from their joint prior, then corrects the arrays using the observation residuals.
This preserves dependence between the paths, including any forecast years.
The smaller parameter vector can cost more per gradient. Compare effective draws per second on the retained parameters.

### Integrate a Gaussian random walk

```julia
@wren function noisy_walk(y)
    q ~ Exponential()
    r ~ Exponential()
    @iid step ~ Normal() size=length(y)
    state = cumsum(q .* step)
    @batch for i in eachindex(y)
        @observe y[i] ~ Normal(state[i], r)
    end
    return state
end

model = noisy_walk([0.2, 0.7, -0.5, 0.4])
small, reconstruct = marginalize(model, :step)
```

The marginal sampler sees only `q` and `r`.
First differences give a tridiagonal covariance. A triangular solve uses the same coefficients at every step.
A correction for the first observation preserves the known starting value of the walk.
This moves divisions and logarithms outside the loop. A scalar Kalman filter handles tiny process noise,
extreme readings and Reactant traces. At extreme scales the filter rescales both operands
of each division by the same power of two. This keeps the squared denominator in range during reverse differentiation.
For a retained draw, `reconstruct(rng, draw)` samples the steps jointly in reverse time, conditional on all observations.
This also works for `step ~ Normal(0, q)` in an `@iid` site followed by `cumsum(step)`.
The steps must feed only the walk, and the walk must feed one Gaussian observation per step.
Use `optimize_model` to retain the original parameter sites. Only `marginalize` removes the steps.

### Integrate Gaussian autoregressive innovations

The same call to `marginalize(model, :step)` also handles a noisy AR(1) process.
Replace the cumulative sum in the example above with a sampled coefficient and the recurrence below.

```julia
a ~ Normal()
state = zeros(length(y))
state[1] = q * step[1]
for t in 2:length(y)
    state[t] = a * state[t-1] + q * step[t]
end
```

With 250 readings, the sampler now estimates three parameters instead of 253.
The first state starts at `q * step[1]`. A stationary initial distribution would give a different likelihood.
Subtracting `a` times the previous reading gives another tridiagonal covariance.
For `abs(a) ≤ 1`, the walk's triangular solve applies with different coefficients.
A square-root filter handles larger coefficients, extreme scales and Reactant traces.
It keeps the standard deviations so that even a tiny innovation can grow over time.

Reconstruction runs the filter once per retained draw, then samples the innovations in reverse order.
Each step must enter the recurrence exactly once. Reusing an innovation changes the covariance and rules out the reduction.

### Other marginal models

**Poisson regression.** Suppose `r = a .+ x .* b` feeds `PoissonLog(r[i])`, with a uniform prior on `a`.
For a positive total count, the total rate has a Gamma conditional truncated at the rates implied by the prior bounds.
WrenOpt keeps both limits in the marginal score and in the conditional draw. A zero total leaves the intercept in the model.

**Time series.** For a Gaussian observation with an affine recurrence, the prediction can depend linearly on a Normal coefficient.
For example, fix the feedback `b` in `f[t] = μ + b * (y[t-1] - f[t-1])`.
The prediction and its sensitivity to `μ` determine a one-dimensional Normal update.
WrenOpt can integrate `μ` while the sampler explores `b`.

**Dirichlet mixtures.** For categorical observations from columns of `φ * θ`, each document uses one simplex from `θ`.
WrenOpt groups possible assignments by topic counts and integrates the simplex for each short document.
Reconstruction samples the counts, then draws a simplex from its Dirichlet conditional.
For up to four tokens, each partition of the tokens gives one Dirichlet moment.
With two tokens, for example, the two terms correspond to independent topic choices and a shared topic.
The [moment calculation](src/mixtures.jl) avoids building a count table at each proposal.
Reconstruction still uses the table. Tiny probabilities use a rescaled table for scoring too.

The rule allows up to five observations and 126 count vectors per document.
With longer documents present, `marginalize(model)` removes columns with up to four observations.
It lowers the cutoff to two when most columns exceed the cutoff, to limit the cost of reconstruction.
The remaining columns keep their order. Reconstruction restores the original matrix.

For long documents with many more words than documents, WrenOpt can instead [exchange the two axes](src/word_mixture.jl).
Write `K` for topics, `M` for documents and `V` for words in the vocabulary. The priors use topic concentrations `α`
and word concentrations `β`. Each topic must have positive concentration left over, `ρ[k] = sum(β) - M*α[k]`.
The remaining concentration goes to one unobserved document.

The smaller model uses log ratios for the topic proportions of each word and the document proportions of each topic.
For every assignment of tokens, the change in Dirichlet normalizers depends only on the observed word and document totals.
It enters the score once. This saves `V - M - K` coordinates. WrenOpt requires `V ≥ 2(M + K)` and two to eight topics.

Reconstruction draws one independent unit-rate Gamma mass per word with shape `K*β[w] + count[w]`.
Split each mass by topic and normalize each topic column to recover `φ`.
Use the topic totals to weight the document proportions and normalize within each observed document to recover `θ`.
Only `marginalize(model)` uses this change of variables. Explicit site requests keep their usual meaning.

**Wide logistic regression.** For a tracked coefficient vector `b = z .* w` with independent standard Normal `z` and positive scales,
`marginalize(model, :z)` can retain one coordinate per design row under the name `z`.
Reconstruction draws the remaining directions conditional on the predictor.
Forming the covariance at every proposal can cost more than sampling the full vector, so this rule requires an explicit site name.

### Which relationships can WrenOpt use?

| Prior                                          | Observations or parameterization                                                           |
|:---------------------------------------------- |:------------------------------------------------------------------------------------------ |
| Beta or Uniform(0, 1)                          | Bernoulli, Binomial, Geometric and NegativeBinomial with fixed dispersion                  |
| Dirichlet                                      | Categorical or Multinomial with a fixed concentration vector for the prior                 |
| Gamma or Exponential                           | Poisson with optional fixed exposures, a precision, or a reciprocal scale                  |
| InverseGamma                                   | A Normal or LogNormal variance, or an Exponential, Gamma or Laplace scale                  |
| Normal                                         | A Normal mean or LogNormal log-location, including unequal known errors                    |
| Normal conditional on an InverseGamma variance | One or more unknown means with prior variance `v / k` and a shared variance `v`            |
| Independent Normal effects                     | Centered and standardized effects, grouped intercepts and slopes, and fixed matrix designs |
| Independent Beta or Uniform(0, 1) draws        | Bernoulli, Binomial, Geometric or NegativeBinomial with known dispersion per group         |
| Independent Gamma or Exponential rates         | Poisson rates, Normal or LogNormal precisions, or reciprocal Laplace scales                |
| Independent InverseGamma draws                 | A Normal or LogNormal variance or Laplace scale per group                                  |
| Flat regression coefficients                   | A full-rank, tall design with a common noise scale                                         |

WrenDists uses **scale** for the second Gamma argument.
For `λ ~ Gamma(a, θ)` and `y[i] ~ Poisson(λ * e[i])`, the posterior has shape `a + sum(y)` and scale `inv(inv(θ) + sum(e))`.

Suppose `@iid p ~ Beta(a, b) size=k` and each row uses `Binomial(n[i], p[g[i]])`.
`optimize_model` keeps all `k` probabilities. Calling `marginalize(model, :p)` instead
integrates each probability using its group's successes and failures.
Groups with equal totals share a beta function ratio even when `a` and `b` change.
Each row keeps its own binomial coefficient. Reconstruction needs only the updated
shapes, so it skips the beta functions. Each group gets a separate draw.
Groups with no data draw from the prior.

Several observation sites can update the same group. WrenOpt collects all their
contributions before it integrates the group's parameter. A group with zero events
and zero exposure contributes exactly zero to the log marginal likelihood.
Zero events over **positive** exposure still give information about the rate.

For `@iid v ~ InverseGamma(a, b) size=k` and `Normal(m[i], sqrt(v[g[i]]))`, each reading adds
one half to its group's shape and half the squared residual to its scale.
For LogNormal, use the log reading and keep the change of variables in the score.
Laplace errors add one to the shape and the absolute residual to the scale.
These updates require known locations for the grouped observations.

If only `a` varies, groups of equal size share a log Gamma difference.
With 128 groups of 12 readings each, one difference replaces 128.
Reconstruction still draws every group, including those without observations.
On the CPU, `posterior_draws` and reconstruction sample Float64 Gamma and inverse gamma laws directly.
Ratios of independent Gamma draws also give Beta and Dirichlet draws.
This preserves the conditional law but can change the draws for a given seed.
The normalized `posterior(model)` keeps its ordinary WrenDists sampler.

A flat coefficient prior needs a full-rank design. QR separates the fitted coefficients from the residual.
WrenOpt can read the columns from `X * b` or expressions like `b[1] .+ b[2] .* x`.
With a flat prior on the positive standard deviation, the posterior variance is inverse gamma.
The shape is `(n - p - 1) / 2` for `n` rows and `p` coefficients. The scale is half the residual sum of squares.
Both must be positive. The posterior draws the standard deviation before the coefficients and accounts for the square-root transformation.
An improper prior leaves the marginal score defined only up to the prior's arbitrary constant.

For a grouped line, the mean and the projection on the centered covariate give two scalar observations per group.
The projection informs the slope. The mean informs the intercept and slope together.
For repeated designs WrenOpt summarizes these pairs across groups. Reconstruction keeps each group's own data.

With shared slopes and independent `Normal(μ, τ)` intercepts, only the group means
depend on the intercepts. Calling `marginalize(model, :a)` changes each mean's variance
from `σ² / n_g` to `σ² / n_g + τ²`. The score includes the new normalization.
The same QR factor still describes the deviations within groups.
After integration, counties with the same number of observations also share the
same variance for their means. When enough group sizes repeat, a second QR
factorization compresses the means for each size. The normalizer counts every
county. Reconstruction still uses each county's own data.

These are structural rules. WrenOpt checks the whole use of each site, including other likelihood terms.
`posterior` throws `ArgumentError` when it cannot account for every factor.
`marginalize` throws when it cannot eliminate a requested site or finds no complete block.
A smaller parameter vector can still cost more per evaluation. Measure both the cost per gradient and sampling efficiency.
