# Copying of models and their arguments.

"""
    _copy_array(v::AbstractArray)

Copy an array, only copying its elements if necessary. Views are collected into a new array.
"""
function _copy_array(v::Union{SubArray{T},Base.ReshapedArray{T}}) where {T}
    v = collect(v)  # Avoid copying the entire parent array.
    return _can_shallow_copy_elements(T) ? v : deepcopy(v)
end
function _copy_array(v::AbstractArray{T}) where {T}
    return _can_shallow_copy_elements(T) ? copy(v) : deepcopy(v)
end
# For example, @NamedTuple{x::Union{Missing,Float64}} has an inline union field and
# is not a bits type. It has no GC-managed references, so deepcopy is unnecessary, and is
# much slower as it copies each element separately.
# Before v0.13.242, Enzyme's reverse deepcopy rule also did not support a Const input with
# a duplicated result (fixed in https://github.com/EnzymeAD/Enzyme.jl/pull/4456).
_can_shallow_copy_elements(::Type{T}) where {T} =
    isbitstype(T) ||
    (isconcretetype(T) && !ismutabletype(T) && Base.datatype_pointerfree(T))

"""
    _copy_on_model_construction(v)

Copy a model argument when the model is constructed, so that evaluating the model does not
modify the user's data.

Unlike `_copy_on_model_evaluation_enzyme`, this preserves the type of the argument via
`deepcopy` (see e.g. https://github.com/JuliaBayes/Wren.jl/issues/507 for an example where
this matters). In general `deepcopy` is expensive, but we can afford to do it here because
it's only done once per model construction.

However, for views we still use `_copy_array` to avoid copying more data than we need to.
"""
_copy_on_model_construction(v) = deepcopy(v)
_copy_on_model_construction(v::Union{Array,SubArray,Base.ReshapedArray}) = _copy_array(v)
# Copy each field separately, so that views inside them are handled as above. This means
# that aliasing between fields is not preserved.
_copy_on_model_construction(v::Union{Tuple,NamedTuple}) =
    map(_copy_on_model_construction, v)
# Models contain `Module`s, which can't be deepcopied by default (see the
# `Base.deepcopy_internal` method for `Model`). It is currently my belief that models
# should be immutable (or at least pretend to be), and thus we should not need to deepcopy
# models that are passed as arguments to models. However, this may need to be revisited.
_copy_on_model_construction(model::Model) = model

"""
    _copy_on_model_evaluation_enzyme(v)

Create a copy of a model argument that has the same contents, but avoids aliasing the
model's own copy of it.

This is called on model evaluation under Enzyme, unless the argument has been proven or
annotated to not require copying (see `_maybe_copy_on_model_evaluation`). See [the
docs](@ref enzyme-copyargs) for why this matters.
"""
_copy_on_model_evaluation_enzyme(v) = deepcopy(v)
_copy_on_model_evaluation_enzyme(v::AbstractArray) = _copy_array(v)
_copy_on_model_evaluation_enzyme(v::Union{Tuple,NamedTuple}) =
    map(_copy_on_model_evaluation_enzyme, v)
# unfortunately, we can't extend the above to generic structs, since
# `_copy_on_model_evaluation_enzyme` can change the type, which might make it impossible to
# rebuild the struct.

"""
    _needs_copy_enzyme(::Type{T})

Whether a model argument of type `T` needs to be copied on every evaluation under Enzyme
differentiation, assuming that the dataflow analysis (or the user) has not ruled it out. The
only reason for these copies is to stop differentiable data being written into the model's
arguments (see `_copy_on_model_evaluation_enzyme`), so types that can't hold differentiable
data are never copied. Neither are models (see `_copy_on_model_construction`).

Note that this is separate from the copy made when the model is constructed, which protects
the user's data (see `_copy_on_model_construction`).
"""
_needs_copy_enzyme(::Type{T}) where {T} = !isbitstype(T)
# Integers can't hold differentiable data: writing a float into an integer array either
# errors or creates a new array.
_needs_copy_enzyme(::Type{<:AbstractArray{<:Integer}}) = false
_needs_copy_enzyme(::Type{<:Model}) = false

"""
    _maybe_copy_on_model_evaluation(::EvalContext, ::Val{S}, ::Val{name}, v)

Return `_copy_on_model_evaluation_enzyme(v)` if the following all hold true:

- `EvalContext` tells us that we are running under Enzyme AD, which is the only situation where
  copies need to be made for correctness;
- `name` is in `S`, the set of argument names which must be copied (`S` can be pruned either
  through Wren's dataflow analysis, or by [`reduce_copies`](@ref)); and
- `v` is a type that needs copying (see `_needs_copy_enzyme`).

Otherwise, returns `v`.

The decision only depends on types, so should be resolvable at compile-time.

Apparently, making this a generated function means that it's impossible for e.g. extensions
to overload `_needs_copy_enzyme`, as the generated function only has access to the methods of
`_needs_copy_enzyme` that were present at the compilation world age.
"""
@inline _maybe_copy_on_model_evaluation(
    ::EvalContext{true},
    ::Val{S},
    ::Val{name},
    v::V,
) where {S,name,V} =
    (name in S && _needs_copy_enzyme(V)) ? _copy_on_model_evaluation_enzyme(v) : v
@inline _maybe_copy_on_model_evaluation(::EvalContext{false}, ::Val, ::Val, v) = v

"""
    _copied_args(::Model)

Get the set of argument names that are marked for copying. NOTE: This is for internal use
only. Be careful interpreting the results of this function! For example, even if
`_copied_args(model)` returns a nonempty set, this does not mean that the model's arguments
are actually copied. Outside of Enzyme contexts (i.e., in normal evaluation like
`parameters(model)`, the copies are always disabled. This includes AD with non-Enzyme backends.
And with Enzyme, it's very possible that [`reduce_copies`](@ref) will prune this set of
arguments down.
"""
_copied_args(::Model{A,C,F,Val{CA}}) where {A,C,F,CA} = CA

"""
    _with_copied_args(model::Model, copy_argnames; args=model.args)

Return the same model, but with `copy_argnames` (an iterable of symbols) as its
`enzyme_copy_argnames`. This reuses the evaluation function, so no new code is generated.
The names are sorted so that the same set of arguments always gives the same type (as in the
`@wren` macro). Use `args` to replace submodels with their own copy settings.
"""
function _with_copied_args(model::Model, copy_argnames; args=model.args)
    return Model(
        model.name,
        args,
        model.stmts,
        model.mod;
        conditioned=model.conditioned,
        enzyme_copy_argnames=Val(Tuple(sort!(collect(Symbol, copy_argnames)))),
        _unsafe_reuse_evaluation_fn=model.evaluation_fn,
    )
end

"""
    _copy_for_thread(model::Model)

Return the same model with its own copies of the arguments and conditioned values, so that
evaluations on different threads cannot write into each other's data. Outside Enzyme,
evaluation does not copy arguments (see `_maybe_copy_on_model_evaluation`). Models passed
as arguments are copied too. This reuses the evaluation function, so no new code is generated.
"""
function _copy_for_thread(model::Model)
    return Model(
        model.name,
        map(_copy_model_arg, model.args),
        model.stmts,
        model.mod;
        conditioned=deepcopy(model.conditioned),
        enzyme_copy_argnames=model.enzyme_copy_argnames,
        # Safe as the model is not changed in any way.
        _unsafe_reuse_evaluation_fn=model.evaluation_fn,
    )
end
# The constructor copies all other arguments with `_copy_on_model_construction`.
_copy_model_arg(v) = v
_copy_model_arg(v::Union{Tuple,NamedTuple}) = map(_copy_model_arg, v)
_copy_model_arg(model::Model) = _copy_for_thread(model)

# The default `deepcopy` fails on models because the `mod` field is a `Module`. The module,
# the evaluation function, and the statements never change, so they are shared; the
# arguments and conditioned values are deepcopied. The constructor's copying step is
# skipped so that the copied arguments stay the same objects as those in `stackdict` (e.g.
# a `VecModel`'s log-density function refers to the model's arguments too).
function Base.deepcopy_internal(model::Model, stackdict::IdDict)
    haskey(stackdict, model) && return stackdict[model]::typeof(model)
    copied = Model(
        model.name,
        Base.deepcopy_internal(model.args, stackdict),
        model.stmts,
        model.mod;
        conditioned=Base.deepcopy_internal(model.conditioned, stackdict),
        enzyme_copy_argnames=model.enzyme_copy_argnames,
        _unsafe_reuse_evaluation_fn=model.evaluation_fn,
        _unsafe_skip_copy_on_construction=true,
    )
    stackdict[model] = copied
    return copied
end
