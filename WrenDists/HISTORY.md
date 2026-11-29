# 0.1.3

Allow DensityInterface@1 in compat bounds.

# 0.1.2

Fix performance of IID normal distributions under Reactant. (#368, #369)

# 0.1.1

Fixed `BatchedBernoulliLogit` losing precision at large logits when compiled with Reactant, and made it return `-Inf` for outcomes other than 0 or 1, as `BernoulliLogit` does. (#205, #206)

# 0.1.0

Initial release.
