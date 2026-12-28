# 0.1.0

Add `optimize_model` for repeated evaluation of Wren models. Chain copies reuse the prepared summaries.
Use `aggressive=true` to allow constant offsets and changes of sampler coordinates. (#458)

Add `posterior` and `marginalize` for supported prior and likelihood pairs. (#458)

Add `posterior_draws` for independent draws from conjugate models and selected Gaussian regressions and hierarchies. (#458)

Extend `marginalize` to unequal group designs, bounded Poisson intercepts, affine recurrences, short Dirichlet mixtures and wide logistic regressions. (#458)
