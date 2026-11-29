linear_difference(::Type{T}, a, b) where {T} = T(a) - T(b)
# Keep the distance between nearby integer coordinates before converting to floating point.
linear_difference(::Type{T}, a::Integer, b::Integer) where {T} = T(widen(a) - widen(b))

function linear_weights(
        A::NDInterpolation{N_in}, t, idx, derivative_orders, ::Type{T}
) where {N_in, T}
    weight_type = promote_type(output_type(A, t), T)
    return ntuple(Val(N_in)) do i
        knots = A.interp_dims[i].t
        left, right = knots[idx[i]], knots[idx[i] + 1]
        width = linear_difference(weight_type, right, left)
        if iszero(derivative_orders[i])
            return (
                linear_difference(weight_type, right, t[i]) / width,
                linear_difference(weight_type, t[i], left) / width
            )
        end
        slope = one(width) / width
        return (-slope, slope)
    end
end

function _interpolate!(
        out,
        A::NDInterpolation{N_in, N_out, ID},
        t::Tuple{Vararg{Number, N_in}},
        idx::NTuple{N_in, <:Integer},
        derivative_orders::NTuple{N_in, <:Integer},
        multi_point_index
) where {N_in, N_out, ID <: LinearInterpolationDimension}
    out = make_zero!!(out)
    any(>(1), derivative_orders) && return out

    weights = linear_weights(A, t, idx, derivative_orders, eltype(out))

    # Loop over the corners of the (hyper)rectangle `t` is in
    for I in Iterators.product(ntuple(i -> (false, true), N_in)...)
        c = prod(i -> weights[i][1 + I[i]], 1:N_in)
        J = (ntuple(i -> idx[i] + I[i], N_in)..., ..)
        if iszero(N_out)
            out += c * A.u[J...]
        else
            @. out += c * A.u[J...]
        end
    end
    return out
end

function _interpolate!(
        out,
        A::NDInterpolation{N_in, N_out, ID},
        t::Tuple{Vararg{Number, N_in}},
        idx::NTuple{N_in, <:Integer},
        derivative_orders::NTuple{N_in, <:Integer},
        multi_point_index
) where {N_in, N_out, ID <: ConstantInterpolationDimension}
    if any(>(0), derivative_orders)
        return if any(i -> !isempty(searchsorted(A.interp_dims[i].t, t[i])), 1:N_in)
            typed_nan(out)
        else
            make_zero!!(out)
        end
    end
    idx = ntuple(
        i -> t[i] >= A.interp_dims[i].t[end] ? length(A.interp_dims[i].t) : idx[i], N_in)
    if iszero(N_out)
        out = A.u[idx...]
    else
        source_indices = CartesianIndices(ntuple(i -> axes(A.u, N_in + i), N_out))
        for (source_index, dest_index) in zip(source_indices, CartesianIndices(out))
            out[dest_index] = A.u[idx..., Tuple(source_index)...]
        end
    end
    return out
end

# BSpline evaluation
function _interpolate!(
        out,
        A::NDInterpolation{N_in, N_out, ID},
        t::Tuple{Vararg{Number, N_in}},
        idx::NTuple{N_in, <:Integer},
        derivative_orders::NTuple{N_in, <:Integer},
        multi_point_index
) where {N_in, N_out, ID <: BSplineInterpolationDimension}
    (; interp_dims) = A

    out = make_zero!!(out)
    degrees = ntuple(dim_in -> interp_dims[dim_in].degree, N_in)
    basis_function_vals = get_basis_function_values_all(
        A, t, idx, derivative_orders, multi_point_index
    )

    for I in CartesianIndices(ntuple(dim_in -> 1:(degrees[dim_in] + 1), N_in))
        B_product = prod(dim_in -> basis_function_vals[dim_in][I[dim_in]], 1:N_in)
        cp_index = ntuple(
            dim_in -> idx[dim_in] + I[dim_in] - degrees[dim_in] - 1, N_in)
        if iszero(N_out)
            out += B_product * A.u[cp_index...]
        else
            out .+= B_product * view(A.u, cp_index..., ..)
        end
    end

    return out
end

# NURBS evaluation
function _interpolate!(
        out,
        A::NDInterpolation{N_in, N_out, ID, <:NURBSWeights},
        t::Tuple{Vararg{Number, N_in}},
        idx::NTuple{N_in, <:Integer},
        derivative_orders::NTuple{N_in, <:Integer},
        multi_point_index
) where {N_in, N_out, ID <: BSplineInterpolationDimension}
    (; interp_dims, cache) = A

    out = make_zero!!(out)
    degrees = ntuple(dim_in -> interp_dims[dim_in].degree, N_in)
    basis_function_vals = get_basis_function_values_all(
        A, t, idx, derivative_orders, multi_point_index
    )

    denom = zero(eltype(t))

    for I in CartesianIndices(ntuple(dim_in -> 1:(degrees[dim_in] + 1), N_in))
        B_product = prod(dim_in -> basis_function_vals[dim_in][I[dim_in]], 1:N_in)
        cp_index = ntuple(
            dim_in -> idx[dim_in] + I[dim_in] - degrees[dim_in] - 1, N_in)
        weight = cache.weights[cp_index...]
        product = weight * B_product
        denom += product
        if iszero(N_out)
            out += product * A.u[cp_index...]
        else
            out .+= product * view(A.u, cp_index..., ..)
        end
    end

    if iszero(N_out)
        out /= denom
    else
        out ./= denom
    end

    return out
end
