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

    tᵢ = ntuple(i -> A.interp_dims[i].t[idx[i]], N_in)
    tᵢ₊₁ = ntuple(i -> A.interp_dims[i].t[idx[i] + !single[i]], N_in)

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
                iszero(d) ? t_ - t₁ : one(t_)
            else
                iszero(d) ? t₂ - t_ : -one(t_)
            end
        end
        J = (ntuple(i -> idx[i] + I[i], N_in)..., ..)
        if iszero(N_out)
            out += c * A.u[J...]
        else
            out .+= c .* view(A.u, J...)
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
        if any(
                i -> derivative_orders[i] > 0 &&
                    (
                    isone(length(A.interp_dims[i].t)) ||
                        extrapolation_boundary(A.interp_dims[i], t[i])[3]
                ),
                1:N_in
            )
            return make_zero!!(out)
        end
        return if any(
                i -> !isone(length(A.interp_dims[i].t)) &&
                    !isempty(searchsorted(A.interp_dims[i].t, search_value(t[i]))),
                1:N_in
            )
            typed_nan(out)
        else
            make_zero!!(out)
        end
    end
    # Use a new variable to avoid shadowing/capturing idx in the ntuple closure
    idx_adjusted = ntuple(N_in) do i
        search_value(t[i]) >= A.interp_dims[i].t[end] ? length(A.interp_dims[i].t) : idx[i]
    end
    if iszero(N_out)
        out = A.u[idx_adjusted...]
    else
        out .= view(A.u, idx_adjusted..., ..)
    end
    return out
end

# BSpline evaluation
# Inlined, because the derivative branch would otherwise keep this from being inlined into the
# evaluation kernels, which makes value evaluation noticeably slower in 1D.
@inline function _interpolate!(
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
    if any(d -> derivative_orders[d] > degrees[d], 1:N_in)
        if iszero(N_out)
            # Zero-order weights have the ordinary arithmetic type without
            # indexing a derivative cache beyond its supported orders.
            weights = get_spline_weights_all(
                A, t, idx, ntuple(_ -> 0, Val(N_in)), multi_point_index
            )
            T0 = promote_type(
                isconcretetype(eltype(A.u)) ? eltype(A.u) : Union{},
                map(eltype, weights)...,
                map(dim -> eltype(dim.knots_all), interp_dims)...
            )
            return zero(promote_type(typeof(out), T0))
        end
        return out
    end
    # For derivatives these are the lower degree basis function values (see `get_spline_weights`)
    basis_function_vals = get_spline_weights_all(
        A, t, idx, derivative_orders, multi_point_index
    )

    if any(>(0), derivative_orders)
        return _interpolate_derivative!(
            out, A, idx, map(Int, derivative_orders), degrees, basis_function_vals
        )
    end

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

# BSpline partial derivative evaluation: the derivative of a BSpline is a BSpline of lower degree
# with differenced control points, see `differenced_contraction`. The weights of these
# differenced control points are the last `degree - derivative_order + 1` entries of `weights`.
@inline function _interpolate_derivative!(
        out,
        A::NDInterpolation{N_in, N_out},
        idx::NTuple{N_in, <:Integer},
        derivative_orders::NTuple{N_in, Int},
        degrees::NTuple{N_in, Int},
        weights
    ) where {N_in, N_out}
    # The type the control points are converted to before differencing
    T0 = promote_type(
        isconcretetype(eltype(A.u)) ? eltype(A.u) : Union{},
        map(eltype, weights)...,
        map(dim -> eltype(dim.knots_all), A.interp_dims)...
    )
    T = derivative_work_type(T0)
    if any(map((order, weight) -> !iszero(order) && all(iszero, weight), derivative_orders, weights))
        return iszero(N_out) ? zero(promote_type(typeof(out), T0)) : out
    end
    # Use a scalar accumulator for each output component. In particular, do not
    # round each local contribution back to Float16 or allocate an output array
    # inside a device kernel.
    if iszero(N_out)
        return convert(promote_type(typeof(out), T0), derivative_component(A, idx, derivative_orders, degrees, weights, (), T))
    end
    for J in CartesianIndices(out)
        out[J] = derivative_component(A, idx, derivative_orders, degrees, weights, Tuple(J), T)
    end
    return out
end

@inline function derivative_component(
        A::NDInterpolation{N_in}, idx, derivative_orders, degrees, weights, out_index, ::Type{T}
    ) where {N_in, T}
    work = zero(T)
    # Contract undifferentiated axes after differencing to preserve small deltas.
    for I in CartesianIndices(
            ntuple(
                d -> iszero(derivative_orders[d]) ? (1:(degrees[d] + 1)) : (1:1), N_in
            )
        )
        B_product = prod(
            ntuple(Val(N_in)) do d
                iszero(derivative_orders[d]) ? T(weights[d][I[d]]) : one(T)
            end
        )
        cp_index = ntuple(d -> idx[d] + I[d] - degrees[d] - 1, N_in)
        work += B_product * differenced_contraction(
            A, idx, cp_index, derivative_orders, weights, out_index, T
        )
    end
    return work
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
    basis_function_vals = get_spline_weights_all(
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
