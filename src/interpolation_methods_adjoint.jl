function _adjoint_weight_parts(::Type{T}, value) where {T <: AbstractFloat}
    fraction, exponent = frexp(float(value))
    return T(fraction), exponent
end

_adjoint_weight_parts(::Type{T}, value) where {T} = (T(value), 0)

@inline function _linear_weight(
        widths::Tuple{Tuple{T, Int}, Vararg{Tuple{T, Int}}}, I, factors
) where {T}
    c = one(T)
    exponent = 0
    for (right_point, (left, right), (width, width_exp)) in zip(I, factors, widths)
        numerator = right_point ? right : left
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
    factors = _linear_weight_factors(t, derivative_orders, tᵢ, tᵢ₊₁)
    widths = map(-, tᵢ₊₁, tᵢ)

    weight_type = promote_type(output_type(A, t), eltype(out))
    if weight_type <: AbstractFloat
        # Form the reciprocal in the knot arithmetic, just as in the forward pass.
        inv_volume = weight_type(inv(_linear_cell_volume(one(eltype(tᵢ)), widths)))
        # Leave headroom for the remaining corner factors before using that order.
        min_scale = sqrt(floatmin(weight_type))
        max_scale = inv(min_scale)
        if (min_scale <= inv_volume) & (inv_volume + sum(widths) <= max_scale)
            # The first factor is shared by every corner with the same first coordinate.
            first_factors = map(factor -> inv_volume * factor, first(factors))
            weighted_factors = (first_factors, Base.tail(factors)...)
            return _scatter_linear_adjoint!(A, out, idx, weighted_factors, one(weight_type))
        end
    end

    scaled_widths = map(width -> _adjoint_weight_parts(weight_type, width), widths)
    return _scatter_linear_adjoint!(A, out, idx, factors, scaled_widths)
end

@inline function _scatter_linear_adjoint!(
        A::NDInterpolation{N_in, N_out}, out, idx, factors, weight_data
) where {N_in, N_out}
    for I in Iterators.product(ntuple(i -> (false, true), N_in)...)
        c = _linear_weight(weight_data, I, factors)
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
