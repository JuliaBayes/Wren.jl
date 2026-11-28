# 0.1.1

Convert conditioned values in models using `Reactant.to_rarray` (just like model arguments).
This avoids unexpectedly slow code paths where Reactant would iterate over each element of a conditioned value one by one. (#371)

Fixed a bug where `@addloglikelihood` nodes evaluated to a `WrenCore.AccumulatorTuple`, which caused internal details to leak through to the user.
They now evaluate to `nothing`. (#372)

# 0.1.0

Initial release.
