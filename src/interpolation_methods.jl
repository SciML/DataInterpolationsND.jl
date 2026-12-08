@inline function _linear_cell_volume(volume, widths)
    for width in widths
        volume *= width
    end
    return volume
end

@inline function _linear_weight_factors(t, derivative_orders, t_left, t_right)
    return map(t, derivative_orders, t_left, t_right) do t_, d, t₁, t₂
        iszero(d) ? (t₂ - t_, t_ - t₁) : (-one(t_), one(t_))
    end
end

@inline function _linear_weight(c, I, factors)
    for (right_point, (left, right)) in zip(I, factors)
        c *= ifelse(right_point, right, left)
    end
    return c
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

    tᵢ = ntuple(i -> A.interp_dims[i].t[idx[i]], N_in)
    tᵢ₊₁ = ntuple(i -> A.interp_dims[i].t[idx[i] + 1], N_in)

    # Size of the (hyper)rectangle `t` is in
    t_vol = _linear_cell_volume(one(eltype(tᵢ)), map(-, tᵢ₊₁, tᵢ))
    factors = _linear_weight_factors(t, derivative_orders, tᵢ, tᵢ₊₁)

    # Loop over the corners of the (hyper)rectangle `t` is in
    for I in Iterators.product(ntuple(i -> (false, true), N_in)...)
        c = _linear_weight(eltype(out)(inv(t_vol)), I, factors)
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
    elseif isnothing(multi_point_index)
        # Materialize the selected payload on its backend for a positional bulk transfer.
        ranges = ntuple(i -> UnitRange(axes(A.u, N_in + i)), N_out)
        copyto!(out, A.u[idx..., ranges...])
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
