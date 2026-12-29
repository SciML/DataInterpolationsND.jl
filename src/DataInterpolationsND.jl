module DataInterpolationsND
import Adapt: adapt_structure
using EllipsisNotation: EllipsisNotation, (..)
using RecipesBase: RecipesBase, @recipe, @series

abstract type AbstractInterpolationDimension end
abstract type AbstractInterpolationCache end

struct EmptyCache <: AbstractInterpolationCache end

"""
    NDInterpolation(u, interp_dims; cache = EmptyCache())

The interpolation object containing the interpolation dimensions and the data to interpolate `u`.
Given the number of interpolation dimensions `N_in`, for first `N_in` dimensions of `u`
the size of `u` along that dimension must match the length of `t` of the corresponding interpolation dimension.

## Arguments

  - `interp_dims`: A tuple of identically typed interpolation dimensions.
  - `u`: The array to be interpolated.

## Keyword Arguments

  - `cache`: Optional global cache
"""
struct NDInterpolation{
        N_in, N_out,
        ID <: AbstractInterpolationDimension,
        gType <: AbstractInterpolationCache,
        uType <: AbstractArray,
        dimsType <: NTuple{N_in, ID},
    }
    u::uType
    interp_dims::dimsType
    cache::gType
    # Dimensions and their modes are immutable: cache None/folding bits once on the
    # host, without adding mode-dependent type parameters or per-point tuple scans.
    extrapolation_flags::UInt8
    function NDInterpolation(u, interp_dims, cache)
        if interp_dims isa AbstractInterpolationDimension
            interp_dims = (interp_dims,)
        end
        N_in = length(interp_dims)
        N_out = ndims(u) - N_in
        @assert N_out ≥ 0 "The number of dimensions of u must be at least the number of interpolation dimensions."
        validate_size_u(interp_dims, u)
        validate_cache(cache, interp_dims, u)
        return new{
            N_in, N_out, eltype(interp_dims), typeof(cache), typeof(u), typeof(interp_dims),
        }(
            u, interp_dims, cache, extrapolation_flags(interp_dims)
        )
    end
end

# Field-based reconstruction must derive flags from the replacement dimensions,
# rather than reuse the cached bits supplied by ConstructionBase and lens libraries.
NDInterpolation(u, interp_dims, cache, ::UInt8) = NDInterpolation(u, interp_dims, cache)

# Constructor with optional global cache
function NDInterpolation(u, interp_dims; cache = EmptyCache())
    return NDInterpolation(u, interp_dims, cache)
end

function adapt_structure(to, interp::NDInterpolation)
    return NDInterpolation(
        adapt_structure(to, interp.u),
        adapt_structure(to, interp.interp_dims),
        adapt_structure(to, interp.cache),
    )
end

# The extension supplies backend selection for arrays when KA is loaded.
# CPU work always uses the same loop implementations.
struct CPUBackend end
execution_backend(_) = CPUBackend()
execution_backend(::Union{Array, AbstractRange}) = CPUBackend()

include("extrapolation.jl")
include("interpolation_dimensions.jl")
include("spline_utils.jl")
include("interpolation_utils.jl")
include("interpolation_methods.jl")
include("interpolation_parallel.jl")
include("plot_rec.jl")
include("show.jl")

# Multiple `t` arguments to tuple (can these 2 be done in 1?)
@inline function (interp::NDInterpolation)(t_args::Vararg{Number}; kwargs...)
    return interp(t_args; kwargs...)
end

function (interp::NDInterpolation)(
        out::AbstractArray, t_args::Vararg{Number}; kwargs...
    )
    return interp(out, t_args; kwargs...)
end

# In place single input evaluation
@inline function (interp::NDInterpolation{N_in})(
        out::Union{Number, AbstractArray{<:Number}},
        t::Tuple{Vararg{Number, N_in}};
        derivative_orders::NTuple{N_in, <:Integer} = ntuple(_ -> 0, N_in)
    ) where {N_in}
    validate_derivative_orders(derivative_orders, interp)
    if !iszero(interp.extrapolation_flags)
        if !iszero(interp.extrapolation_flags & 0x01)
            check_extrapolation(interp.interp_dims, t)
        end
        if needs_folding(interp)
            return interpolate_folded(out, interp, t, derivative_orders)
        end
    end
    idx = get_idx(interp.interp_dims, t)
    @assert size(out) == size(interp.u)[(N_in + 1):end] "The size of out must match the size of the last N_out dimensions of u."
    return @inline _interpolate!(out, interp, t, idx, derivative_orders, nothing)
end

@noinline function interpolate_folded(out, interp::NDInterpolation{N_in}, t, derivative_orders) where {N_in}
    t_folded, keep_sign = fold_extrapolation(interp.interp_dims, t)
    idx = map((dim, original, folded) -> search_folded(get_idx, dim, original, folded), interp.interp_dims, t, t_folded)
    @assert size(out) == size(interp.u)[(N_in + 1):end] "The size of out must match the size of the last N_out dimensions of u."
    out = interpolate_query!(out, interp, t, t_folded, idx, derivative_orders, nothing)
    return fold_flips_sign(keep_sign, derivative_orders) ? negate!!(out) : out
end

# Out of place single input evaluation
@inline function (interp::NDInterpolation)(t::Tuple{Vararg{Number}}; kwargs...)
    out = make_out(interp, t)
    return interp(out, t; kwargs...)
end

export ExtrapolationType, NDInterpolation, LinearInterpolationDimension, ConstantInterpolationDimension,
    BSplineInterpolationDimension, NURBSWeights,
    eval_unstructured, eval_unstructured!, eval_grid, eval_grid!

include("precompilation.jl")

end # module DataInterpolationsND
