@inline interpolate_query!(out, A, original, folded, idx, orders, point) =
    _interpolate!(out, A, folded, idx, orders, point)

@inline function interpolate_query!(
        out, A::NDInterpolation{N, M, ID}, original, folded, idx, orders, point
    ) where {N, M, ID <: ConstantInterpolationDimension}
    return _interpolate!(out, A, folded, idx, orders, point, original)
end

query_outside(dim, t) = extrapolation_boundary(dim, t)[3]
query_at_knot(dim, t) = !isempty(searchsorted(dim.t, search_value(t)))
query_at_end(dim, t) = search_value(t) >= last(dim.t)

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

    held = ntuple(i -> hold_edge(A.interp_dims[i], t[i]), N_in)
    single = ntuple(i -> isone(length(A.interp_dims[i].t)), N_in)
    any(i -> (held[i][2] || single[i]) && derivative_orders[i] > 0, 1:N_in) && return out
    t_eval = ntuple(i -> held[i][1], N_in)

    # Grid points in their coordinate type, so that differences with the query cannot
    # wrap around on unsigned grids
    tᵢ = ntuple(i -> to_coordinate(A.interp_dims[i].t[idx[i]]), N_in)
    tᵢ₊₁ = ntuple(i -> to_coordinate(A.interp_dims[i].t[idx[i] + !single[i]]), N_in)

    # Size of the (hyper)rectangle `t` is in
    t_vol = one(eltype(tᵢ))
    for (t₁, t₂, s) in zip(tᵢ, tᵢ₊₁, single)
        s || (t_vol *= t₂ - t₁)
    end

    # Loop over the corners of the (hyper)rectangle `t` is in
    for I in Iterators.product(ntuple(i -> (false, true), N_in)...)
        any(i -> single[i] && I[i], 1:N_in) && continue
        c = eltype(out)(inv(t_vol))
        for (t_, right_point, d, t₁, t₂, s) in zip(
                t_eval, I, derivative_orders, tᵢ, tᵢ₊₁, single
            )
            c *= if s
                one(t_)
            elseif right_point
                iszero(d) ? coordinate_difference(typeof(c), t_, t₁) : one(t_)
            else
                iszero(d) ? coordinate_difference(typeof(c), t₂, t_) : -one(c)
            end
        end
        J = (ntuple(i -> idx[i] + I[i], N_in)..., ..)
        if iszero(N_out)
            out += c * A.u[J...]
        else
            @views @. out += c * A.u[J...]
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
        multi_point_index,
        original_queries::Tuple = ntuple(_ -> nothing, Val(N_in))
    ) where {N_in, N_out, ID <: ConstantInterpolationDimension}
    if any(>(0), derivative_orders)
        if any(
                i -> derivative_orders[i] > 0 &&
                    (
                    isone(length(A.interp_dims[i].t)) ||
                        search_folded(query_outside, A.interp_dims[i], original_queries[i], t[i])
                ),
                1:N_in
            )
            return make_zero!!(out)
        end
        return if any(
                i -> !isone(length(A.interp_dims[i].t)) &&
                    search_folded(query_at_knot, A.interp_dims[i], original_queries[i], t[i]),
                1:N_in
            )
            typed_nan(out)
        else
            make_zero!!(out)
        end
    end
    # Use a new variable to avoid shadowing/capturing idx in the ntuple closure
    idx_adjusted = ntuple(N_in) do i
        search_folded(query_at_end, A.interp_dims[i], original_queries[i], t[i]) ? length(A.interp_dims[i].t) : idx[i]
    end
    if iszero(N_out)
        out = A.u[idx_adjusted...]
    else
        out .= view(A.u, idx_adjusted..., ..)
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
        B_product = prod(ntuple(dim_in -> basis_function_vals[dim_in][I[dim_in]], Val(N_in)))
        cp_index = ntuple(
            dim_in -> idx[dim_in] + I[dim_in] - degrees[dim_in] - 1, N_in
        )
        if iszero(N_out)
            out += B_product * A.u[cp_index...]
        else
            out .+= B_product .* view(A.u, cp_index..., ..)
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
        B_product = prod(ntuple(dim_in -> basis_function_vals[dim_in][I[dim_in]], Val(N_in)))
        cp_index = ntuple(
            dim_in -> idx[dim_in] + I[dim_in] - degrees[dim_in] - 1, N_in
        )
        weight = cache.weights[cp_index...]
        product = weight * B_product
        denom += product
        if iszero(N_out)
            out += product * A.u[cp_index...]
        else
            out .+= product .* view(A.u, cp_index..., ..)
        end
    end

    if iszero(N_out)
        out /= denom
    else
        out ./= denom
    end

    return out
end
