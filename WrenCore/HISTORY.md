# 0.2.0

Breaking changes to `benchmark_model` and `@bmodel`:

  - By default, these now only benchmark `lp` and `lp_and_grad`. To also benchmark `parameters` and `logjoint`, pass `extras=true`.
  - The `verbose` keyword argument has been removed. The result is no longer printed; it is only returned (and so is still displayed in the REPL).

`@bmodel` now accepts keyword arguments, which are passed on to `benchmark_model`, e.g. `@bmodel model adtype seconds=0.5 extras=true`.

# 0.1.1

Convert conditioned values in models using `Reactant.to_rarray` (just like model arguments).
This avoids unexpectedly slow code paths where Reactant would iterate over each element of a conditioned value one by one. (#371)

Fixed a bug where `@addloglikelihood` nodes evaluated to a `WrenCore.AccumulatorTuple`, which caused internal details to leak through to the user.
They now evaluate to `nothing`. (#372)

# 0.1.0

Initial release.
