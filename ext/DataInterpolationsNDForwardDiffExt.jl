module DataInterpolationsNDForwardDiffExt

using DataInterpolationsND
using ForwardDiff: ForwardDiff

function DataInterpolationsND.search_value(d::ForwardDiff.Dual)
    return DataInterpolationsND.search_value(ForwardDiff.value(d))
end

@inline DataInterpolationsND.half_delta(a::ForwardDiff.Dual{Tag, V}) where {Tag, V} =
    a * DataInterpolationsND.half_delta(one(V))
@inline DataInterpolationsND.unhalf_delta(a, ::Type{ForwardDiff.Dual{Tag, V, N}}) where {Tag, V, N} =
    DataInterpolationsND.unhalf_delta(a, V)

end
