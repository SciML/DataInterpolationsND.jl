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

    # Use the forward formula with the destination and RHS types in the accumulator.
    weight_type = promote_type(output_type(A, t), eltype(out))
    t_vol = one(weight_type)
    for (t₁, t₂) in zip(tᵢ, tᵢ₊₁)
        t_vol *= t₂ - t₁
    end

    # Loop over the corners of the (hyper)rectangle `t` is in
    for I in Iterators.product(ntuple(i -> (false, true), N_in)...)
        c = weight_type(inv(t_vol))
        for (t_, right_point, d, t₁, t₂) in zip(t, I, derivative_orders, tᵢ, tᵢ₊₁)
            c *= if right_point
                iszero(d) ? t_ - t₁ : one(t_)
            else
                iszero(d) ? t₂ - t_ : -one(t_)
            end
        end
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
