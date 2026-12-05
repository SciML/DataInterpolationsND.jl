function _adjoint_weight_parts(::Type{T}, value) where {T <: AbstractFloat}
    fraction, exponent = frexp(float(value))
    return T(fraction), exponent
end

_adjoint_weight_parts(::Type{T}, value) where {T} = (T(value), 0)

@inline function _adjoint_numerator(t, right_point, derivative_order, t_left, t_right)
    if right_point
        return iszero(derivative_order) ? t - t_left : one(t)
    end
    return iszero(derivative_order) ? t_right - t : -one(t)
end

@inline function _adjoint_weight(inv_volume::Float64, t, I, derivative_orders, tᵢ, tᵢ₊₁)
    c = inv_volume
    for (t_, right_point, d, t₁, t₂) in zip(t, I, derivative_orders, tᵢ, tᵢ₊₁)
        c *= _adjoint_numerator(t_, right_point, d, t₁, t₂)
    end
    return c
end

@inline function _adjoint_weight(
        widths::Tuple{Tuple{T, Int}, Vararg{Tuple{T, Int}}}, t, I, derivative_orders, tᵢ, tᵢ₊₁
) where {T}
    c = one(T)
    exponent = 0
    for (t_, right_point, d, t₁, t₂, (width, width_exp)) in zip(
        t, I, derivative_orders, tᵢ, tᵢ₊₁, widths)
        numerator = _adjoint_numerator(t_, right_point, d, t₁, t₂)
        if T <: AbstractFloat
            # Combine exponents so no single derivative factor has to fit in the weight type.
            fraction, numerator_exp = _adjoint_weight_parts(T, numerator)
            c, coefficient_exp = frexp(c * (fraction / width))
            exponent += numerator_exp - width_exp + coefficient_exp
        elseif T <: Integer
            c *= T(numerator // width)
        else
            c *= T(numerator / width)
        end
    end
    return T <: AbstractFloat ? ldexp(c, exponent) : c
end

function _interpolate_adjoint!(
        A::NDInterpolation{N_in, N_out, ID},
        out,
        t::Tuple{Vararg{Number, N_in}},
        idx::NTuple{N_in, <:Integer},
        derivative_orders::NTuple{N_in, <:Integer},
        multi_point_index
)::Nothing where {N_in, N_out, ID <: LinearInterpolationDimension}
    any(>(1), derivative_orders) && return nothing

    tᵢ = ntuple(i -> A.interp_dims[i].t[idx[i]], N_in)
    tᵢ₊₁ = ntuple(i -> A.interp_dims[i].t[idx[i] + 1], N_in)

    weight_type = promote_type(output_type(A, t), eltype(out))
    if weight_type === Float64
        # Leave room for multiplication by a corner factor before using the forward order.
        min_scale = sqrt(floatmin(Float64))
        max_scale = inv(min_scale)
        volume = 1.0
        ordinary_widths = true
        for (t₁, t₂) in zip(tᵢ, tᵢ₊₁)
            width = t₂ - t₁
            volume *= width
            ordinary_widths &= min_scale <= width <= max_scale
        end
        if ordinary_widths && min_scale <= volume <= max_scale
            return _scatter_linear_adjoint!(
                A, out, t, idx, derivative_orders, tᵢ, tᵢ₊₁, inv(volume))
        end
    end

    widths = map(tᵢ, tᵢ₊₁) do t₁, t₂
        _adjoint_weight_parts(weight_type, t₂ - t₁)
    end
    return _scatter_linear_adjoint!(A, out, t, idx, derivative_orders, tᵢ, tᵢ₊₁, widths)
end

@inline function _scatter_linear_adjoint!(
        A::NDInterpolation{N_in, N_out}, out, t, idx, derivative_orders, tᵢ, tᵢ₊₁, weight_data
) where {N_in, N_out}
    for I in Iterators.product(ntuple(i -> (false, true), N_in)...)
        c = _adjoint_weight(weight_data, t, I, derivative_orders, tᵢ, tᵢ₊₁)
        J = ntuple(i -> idx[i] + I[i], N_in)

        if iszero(N_out)
            Atomix.@atomic A.u[J...] += c * out
        else
            dest_indices = CartesianIndices(ntuple(i -> axes(A.u, N_in + i), N_out))
            for (rhs_index, dest_index) in zip(CartesianIndices(out), dest_indices)
                Atomix.@atomic A.u[J..., Tuple(dest_index)...] += c * out[rhs_index]
            end
        end
    end
    return nothing
end
