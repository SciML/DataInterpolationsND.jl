Base.length(itp_dim::AbstractInterpolationDimension) = length(itp_dim.t)

function validate_derivative_orders(
        derivative_orders::NTuple{N_in, <:Integer},
        ::NDInterpolation{N_in};
        kwargs...
    ) where {N_in}
    return @assert all(≥(0), derivative_orders) "Derivative orders must me non-negative."
end

function validate_derivative_orders(
        derivative_orders::NTuple{N_in, <:Integer},
        A::NDInterpolation{N_in, N_out, <:BSplineInterpolationDimension};
        multi_point::Bool = false
    ) where {N_in, N_out}
    @assert all(≥(0), derivative_orders) "Derivative orders must me non-negative."

    if multi_point
        @assert all(
            i -> derivative_orders[i] ≤ A.interp_dims[i].max_derivative_order_eval, 1:N_in
        ) "For BSpline interpolation, when using multi-point evaluation the derivative orders cannot be \
        larger than the `max_derivative_order_eval` eval of of the `BSplineInterpolationDimension`. If you want \
        to compute higher order multi-point derivatives, pass a larger `max_derivative_order_eval` to the \
        `BSplineInterpolationDimension` constructor(s)."
    end

    return if A.cache isa NURBSWeights
        @assert all(==(0), derivative_orders) "Currently partial derivatives of NURBS are not supported."
    end
end

function validate_t(t)
    @assert t isa AbstractVector{<:Number} "t must be an AbstractVector with number like elements."
    return @assert all(>(0), diff(t)) "The elements of t must be sorted and unique."
end

function validate_size_u(
        interp_dims::NTuple{N_in, AbstractInterpolationDimension},
        u::AbstractArray
    ) where {N_in}
    return @assert ntuple(i -> length(interp_dims[i]), N_in) == size(u)[1:N_in] "For the first N_in dimensions of u the length must match the t of the corresponding interpolation dimension."
end

function validate_size_u(
        interp_dims::NTuple{N_in, BSplineInterpolationDimension},
        u::AbstractArray
    ) where {N_in}
    expected_size = ntuple(dim_in -> get_n_basis_functions(interp_dims[dim_in]), N_in)
    return @assert expected_size == size(u)[1:N_in] "Expected the size of the first N_in dimensions of u to be $expected_size based on the BSplineInterpolation properties."
end

validate_cache(::EmptyCache, ::Tuple, ::AbstractArray) = nothing

function validate_cache(
        nurbs_weights::NURBSWeights,
        interp_dims::NTuple{N_in, BSplineInterpolationDimension},
        u::AbstractArray
    ) where {N_in}
    size_expected = size(u)[1:N_in]
    if any(dim -> dim.extrapolation == ExtrapolationType.Linear, interp_dims)
        throw(ArgumentError("Linear extrapolation is not supported with NURBSWeights; use Constant or Extension."))
    end
    return @assert size(nurbs_weights.weights) == size_expected "The size of the weights array must match the length of the first N_in dimensions of u ($size_expected)."
end

function validate_cache(cache, interp_dims::Tuple, ::AbstractArray)
    return @error("Interpolation dimension type $(eltype(interp_dims)) is not compatible with global cache type $(typeof(cache)).")
end

function get_output_size(interp::NDInterpolation{N_in}) where {N_in}
    return size(interp.u)[(N_in + 1):end]
end

make_zero!!(::T) where {T <: Number} = zero(T)

function make_zero!!(v::T) where {T <: AbstractArray}
    v .= 0
    return v
end

output_type(interp::NDInterpolation, ::Type{T}) where {T} =
    promote_type(eltype(interp.u), T)

linear_output_type(::Type{T}, ::Type{U}) where {T <: Integer, U <: Array} = Rational{BigInt}
linear_output_type(::Type{T}, ::Type{U}) where {T <: Integer, U} = typeof(inv(one(T)))

function output_type(
        interp::NDInterpolation{N_in, N_out, <:LinearInterpolationDimension}, ::Type{T_query}
    ) where {N_in, N_out, T_query}
    knot_types = map(dim -> eltype(dim.t), interp.interp_dims)
    T = promote_type(eltype(interp.u), map(T -> isconcretetype(T) ? T : Union{}, knot_types)..., T_query)
    return T <: Integer ? linear_output_type(T, typeof(interp.u)) : T
end

function output_type(interp::NDInterpolation, t::Tuple)
    return output_type(interp, promote_type(map(typeof, t)...))
end

function output_type(interp::NDInterpolation{N_in, N_out, <:LinearInterpolationDimension}, t::Tuple) where {N_in, N_out}
    knot_types = map(dim -> eltype(dim.t), interp.interp_dims)
    if all(isconcretetype, knot_types)
        return output_type(interp, promote_type(map(typeof, t)...))
    end
    idx = get_idx(interp.interp_dims, t)
    left = ntuple(i -> interp.interp_dims[i].t[idx[i]], N_in)
    right = ntuple(i -> interp.interp_dims[i].t[idx[i] + !isone(length(interp.interp_dims[i].t))], N_in)
    T = promote_type(eltype(interp.u), map(typeof, t)..., map(typeof, left)..., map(typeof, right)...)
    return T <: Integer ? linear_output_type(T, typeof(interp.u)) : T
end

function make_out(
        interp::NDInterpolation{N_in, 0},
        t::NTuple{N_in, >:Number}
    ) where {N_in}
    return zero(output_type(interp, t))
end

function make_out(
        interp::NDInterpolation{N_in},
        t::NTuple{N_in, >:Number}
    ) where {N_in}
    T = output_type(interp, t)
    return similar(interp.u, T, get_output_size(interp))
end

get_left(::AbstractInterpolationDimension) = false
get_left(::LinearInterpolationDimension) = true

get_idx_bounds(::AbstractInterpolationDimension) = (1, -1)
function get_idx_bounds(itp_dim::BSplineInterpolationDimension)
    return (itp_dim.degree + 1, -itp_dim.degree - 1)
end

get_idx_shift(::AbstractInterpolationDimension) = 0
get_idx_shift(::LinearInterpolationDimension) = -1

# ForwardDiff 1 Dual comparisons include partials; search on the primal (see ForwardDiff ext).
search_value(x) = x

# TODO: Implement a more efficient (GPU compatible) version
function get_idx(
        interp_dim::AbstractInterpolationDimension,
        t_eval::Number
    )
    t = if interp_dim isa BSplineInterpolationDimension
        interp_dim.knots_all
    else
        interp_dim.t
    end
    t_query = search_value(t_eval)
    left = get_left(interp_dim)
    lb, ub_shift = get_idx_bounds(interp_dim)
    idx_shift = get_idx_shift(interp_dim)
    ub = max(length(t) + ub_shift, lb)
    return if left
        clamp(searchsortedfirst(t, t_query) + idx_shift, lb, ub)
    else
        clamp(searchsortedlast(t, t_query) + idx_shift, lb, ub)
    end
end

function get_idx(
        interp_dims::NTuple{N_in, AbstractInterpolationDimension},
        t::Tuple{Vararg{Number, N_in}}
    ) where {N_in}
    return map(get_idx, interp_dims, t)
end

function set_eval_idx!(
        interp_dim::AbstractInterpolationDimension,
    )
    return set_eval_idx!(execution_backend(interp_dim.t), interp_dim)
end

function set_eval_idx!(::CPUBackend, interp_dim)
    for i in eachindex(interp_dim.t_eval)
        set_eval_idx_point!(interp_dim, i)
    end
    return nothing
end

function set_eval_idx_point!(interp_dim, i)
    interp_dim.idx_eval[i] = get_idx(interp_dim, interp_dim.t_eval[i])
    return nothing
end

function typed_nan(x::AbstractArray{T}) where {T <: AbstractFloat}
    return x .= NaN
end

function typed_nan(x::AbstractArray{T}) where {T <: Integer}
    return x .= 0
end

typed_nan(::T) where {T <: Integer} = zero(T)
typed_nan(::T) where {T <: AbstractFloat} = T(NaN)
