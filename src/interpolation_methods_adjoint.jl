function _interpolate_adjoint!(
        A::NDInterpolation{N_in, N_out, ID},
        out,
        t::Tuple{Vararg{Number, N_in}},
        idx::NTuple{N_in, <:Integer},
        derivative_orders::NTuple{N_in, <:Integer},
        multi_point_index
)::Nothing where {N_in, N_out, ID <: LinearInterpolationDimension}
    any(>(1), derivative_orders) && return nothing

    weights = linear_weights(A, t, idx, derivative_orders, eltype(out))

    # Loop over the corners of the (hyper)rectangle `t` is in
    for I in Iterators.product(ntuple(i -> (false, true), N_in)...)
        c = prod(i -> weights[i][1 + I[i]], 1:N_in)
        J = ntuple(i -> idx[i] + I[i], N_in)

        if iszero(N_out)
            Atomix.@atomic A.u[J...] += c * out
        else
            for component in CartesianIndices(out)
                Atomix.@atomic A.u[J..., Tuple(component)...] += c * out[component]
            end
        end
    end
    return nothing
end
