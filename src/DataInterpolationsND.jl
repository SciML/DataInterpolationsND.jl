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
            u, interp_dims, cache
        )
    end
end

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
include("interpolation_grid.jl")
include("plot_rec.jl")
include("show.jl")

# Multiple `t` arguments to tuple (can these 2 be done in 1?)
function (interp::NDInterpolation)(t_args::Vararg{Number}; kwargs...)
    return interp(t_args; kwargs...)
end

function (interp::NDInterpolation)(
        out::AbstractArray, t_args::Vararg{Number}; kwargs...
    )
    return interp(out, t_args; kwargs...)
end

# In place single input evaluation
function (interp::NDInterpolation{N_in})(
        out::Union{Number, AbstractArray{<:Number}},
        t::Tuple{Vararg{Number, N_in}};
        derivative_orders::Union{Nothing, NTuple{N_in, <:Integer}} = nothing
    ) where {N_in}
    orders = derivative_orders === nothing ? ntuple(_ -> 0, Val(N_in)) : derivative_orders
    validate_derivative_orders(orders, interp)
    idx = get_idx(interp.interp_dims, t)
    @assert size(out) == size(interp.u)[(N_in + 1):end] "The size of out must match the size of the last N_out dimensions of u."
    if derivative_orders === nothing
        return _interpolate_value!(out, interp, t, idx, nothing)
    end
    return _interpolate!(out, interp, t, idx, orders, nothing)
end

# Out of place single input evaluation
function (interp::NDInterpolation)(t::Tuple{Vararg{Number}}; kwargs...)
    out = make_out(interp, t)
    return interp(out, t; kwargs...)
end

export ExtrapolationType, NDInterpolation, LinearInterpolationDimension, ConstantInterpolationDimension,
    BSplineInterpolationDimension, NURBSWeights,
    eval_unstructured, eval_unstructured!, eval_grid, eval_grid!

include("precompilation.jl")

end # module DataInterpolationsND
