# Unreleased

Compute the Dirichlet normalizer once for a batch of independent draws and check each draw's support separately. (#458)

# 0.1.9

Allow `rand` on iid univariate distributions to work under Reactant when the scalar sampler can be traced. (#475)

Support sampling from a `Dirichlet` with constant concentrations under Reactant. (#475)

# 0.1.8

Allow `rand` on iid `Flat` to work under Reactant. (#451, #469)

# 0.1.7

Add a method for `logdensityof(independent(...))` under Reactant. (#446)

# 0.1.6

Speed up `logdensityof` for scalar `Categorical`, which now indexes the probability vector directly instead of scanning every category. (#404, #427)

# 0.1.5

Allow users to specify the return type of `rand(::Poisson)` and `rand(::PoissonLog)` via a type parameter. (#360, #386)

# 0.1.4

Fix `BatchedTDist` sampling with multi-dimensional parameters, and `BatchedLogNormal` sampling under ReverseDiff and ForwardDiff. (#236)

# 0.1.3

Compat bump for DensityInterface@1.

# 0.1.2

Fix performance of IID normal distributions under Reactant. (#368, #369)

# 0.1.1

Fixed `BatchedBernoulliLogit` losing precision at large logits when compiled with Reactant, and made it return `-Inf` for outcomes other than 0 or 1, as `BernoulliLogit` does. (#205, #206)

# 0.1.0

Initial release.
