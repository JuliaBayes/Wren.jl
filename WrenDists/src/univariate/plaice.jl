# Plaice interface for univariate distributions.
# See Plaice.jl/src/univariate/univariate.jl for the OnlyWrap/VectWrap pattern.

Plaice.from_unconstrained_vec(d::UnivariateDist) =
    Plaice.OnlyWrap(Plaice.inverse(Plaice.scalar_to_scalar_bijector(d)))
Plaice.to_unconstrained_vec(d::UnivariateDist) =
    Plaice.VectWrap(Plaice.scalar_to_scalar_bijector(d))
Plaice.from_vec(::UnivariateDist) = Plaice.OnlyWrap(Plaice.TypedIdentity())
Plaice.to_vec(::UnivariateDist) = Plaice.VectWrap(Plaice.TypedIdentity())

Plaice.vec_length(::UnivariateDist) = 1
Plaice.unconstrained_vec_length(::UnivariateDist) = 1

Plaice.optic_vec(::UnivariateDist) = [VarNames.Iden()]
Plaice.unconstrained_optic_vec(::UnivariateDist) = [VarNames.Iden()]

# scalar_to_scalar_bijector by abstract type
Plaice.scalar_to_scalar_bijector(::UnconstrainedUnivariateDist) = Plaice.TypedIdentity()
Plaice.scalar_to_scalar_bijector(::DiscreteUnivariateDist) = Plaice.TypedIdentity()
Plaice.scalar_to_scalar_bijector(d::PositiveUnivariateDist) =
    Plaice.Log(zero(noisetype(d)), 1)

# Bounded distributions use Untruncate
Plaice.scalar_to_scalar_bijector(d::Beta) =
    Plaice.Untruncate(zero(noisetype(d)), one(noisetype(d)))
Plaice.scalar_to_scalar_bijector(d::Uniform) = Plaice.Untruncate(d.a, d.b)
Plaice.scalar_to_scalar_bijector(d::TruncatedFlat) = Plaice.Untruncate(d.lower, d.upper)

# The transform must cover every component, even if their parameter types differ.
Plaice.scalar_to_scalar_bijector(d::Mixture) =
    mapreduce(Plaice.scalar_to_scalar_bijector, _mixture_bijector, d.components)
_mixture_bijector(a, b) = Plaice.TypedIdentity()
_mixture_bijector(a::Plaice.Log, b::Plaice.Log) = Plaice.Log(min(a.bound, b.bound), 1)
_mixture_bijector(a::Plaice.Log, b::Plaice.Untruncate) =
    Plaice.Log(min(a.bound, b.lower), 1)
_mixture_bijector(a::Plaice.Untruncate, b::Plaice.Log) = _mixture_bijector(b, a)
_mixture_bijector(a::Plaice.Untruncate, b::Plaice.Untruncate) =
    Plaice.Untruncate(min(a.lower, b.lower), max(a.upper, b.upper))
