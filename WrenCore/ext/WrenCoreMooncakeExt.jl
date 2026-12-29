module WrenCoreMooncakeExt

using Mooncake: Mooncake
using WrenCore: WrenCore

Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(WrenCore._get_range_and_transform),
    Vararg,
}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(WrenCore.target_transform),
    Vararg,
}

# model IR doesn't contain differentiable data
Mooncake.tangent_type(::Type{WrenCore.WrenStmts}) = Mooncake.NoTangent

end # module WrenCoreMooncakeExt
