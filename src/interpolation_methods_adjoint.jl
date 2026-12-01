function _adjoint_weight_parts(::Type{T}, value) where {T <: AbstractFloat}
    fraction, exponent = frexp(float(value))
    return T(fraction), exponent
end

_adjoint_weight_parts(::Type{T}, value) where {T} = (T(value), 0)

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
    widths = map(tᵢ, tᵢ₊₁) do t₁, t₂
        _adjoint_weight_parts(weight_type, t₂ - t₁)
    end

    for I in Iterators.product(ntuple(i -> (false, true), N_in)...)
        c = one(weight_type)
        exponent = 0
        for (t_, right_point, d, t₁, t₂, (width, width_exp)) in
            zip(t, I, derivative_orders, tᵢ, tᵢ₊₁, widths)
            numerator = if right_point
                iszero(d) ? t_ - t₁ : one(t_)
            else
                iszero(d) ? t₂ - t_ : -one(t_)
            end
            if weight_type <: AbstractFloat
                # Combine exponents so no single derivative factor has to fit in the weight type.
                fraction, numerator_exp = _adjoint_weight_parts(weight_type, numerator)
                c, coefficient_exp = frexp(c * (fraction / width))
                exponent += numerator_exp - width_exp + coefficient_exp
            else
                c *= weight_type(numerator / width)
            end
        end
        weight_type <: AbstractFloat && (c = ldexp(c, exponent))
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
