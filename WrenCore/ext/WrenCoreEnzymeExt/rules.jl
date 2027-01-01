@inline Enzyme.EnzymeRules.inactive(::typeof(WrenCore._get_range_and_transform), args...) =
    nothing
@inline Enzyme.EnzymeRules.inactive(::typeof(WrenCore.target_transform), args...) = nothing
