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
                derivative_control_type(A, idx, degrees),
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
# with differenced control points. The weights of these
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
        derivative_control_type(A, idx, degrees),
        map(eltype, weights)...,
        map(dim -> eltype(dim.knots_all), A.interp_dims)...
    )
    seed_type = iszero(N_out) ? typeof(out) : eltype(out)
    T0 = promote_type(T0, isconcretetype(seed_type) ? seed_type : Union{})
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

# Abstract storage needs the actual participating controls, including typed zeros.
function derivative_control_type(A::NDInterpolation{N}, idx, degrees) where {N}
    isconcretetype(eltype(A.u)) && return eltype(A.u)
    ranges = (
        ntuple(d -> (idx[d] - degrees[d]):idx[d], N)...,
        axes(A.u)[(N + 1):end]...,
    )
    T = Union{}
    for I in CartesianIndices(ranges)
        T = promote_type(T, typeof(A.u[I]))
    end
    return T
end

@generated function derivative_component(
        A::NDInterpolation{N, NO, ID, C, U, Dims}, idx, orders, degrees, weights, out_index, ::Type{T}
    ) where {N, NO, ID, C, U, Dims, T}
    sizes = ntuple(d -> Dims.parameters[d].parameters[end] + 1, N)
    return :(block_derivative(A, idx, orders, weights, out_index, T, Val($sizes)))
end

# A compact local control block: difference every active axis before any basis
# contraction. Loops keep generated code linear in the number of axes.
@generated function block_derivative(A, idx, orders, weights, out_index, ::Type{T}, ::Val{sizes}) where {T, sizes}
    N = length(sizes)
    if prod(sizes) * sizeof(T) > 16384
        return :(stream_derivative(A, idx, orders, weights, out_index, T, Val($sizes)))
    end
    phases = Expr[]
    for d in 1:N
        scale_name = Symbol(:scales_, d)
        push!(
            phases, quote
                if first_axis == $d
                    $scale_name = derivative_scale_row(A.interp_dims[$d], idx[$d], 1, T)
                    load_derivative_block!(block, A, idx, out_index, $scale_name, mixed, T, Val($d), Val($sizes))
                end
            end
        )
    end
    for d in 1:N
        push!(
            phases, quote
                if mixed && orders[$d] > 0 && first_axis != $d
                    raw_difference_block_axis!(block, Val($d), Val($sizes))
                end
            end
        )
    end
    for d in 1:N
        push!(
            phases, quote
                if mixed && orders[$d] > 0
                    scale_first_block_axis!(block, A.interp_dims[$d], idx[$d], T, Val($d), Val($sizes))
                end
            end
        )
    end
    for d in 1:N
        push!(
            phases, :(
                difference_block_axis!(
                    block, A.interp_dims[$d], idx[$d], orders[$d], 2, T, Val($d), Val($sizes)
                )
            )
        )
    end
    return quote
        $(Expr(:meta, :noinline))
        first_axis = findfirst(>(0), orders)
        mixed = count(>(0), orders) > 1
        block = if !isbitstype(T)
            Array{T}(undef, $sizes)
        else
            StackWorkspace{$(prod(sizes)), T}()
        end
        $(phases...)
        contract_derivative_block(block, orders, weights, T, Val($sizes))
    end
end

@inline function contract_derivative_block(block, orders, weights, ::Type{T}, ::Val{sizes}) where {T, sizes}
    N = length(sizes)
    result = zero(T)
    for I in CartesianIndices(ntuple(k -> (orders[k] + 1):sizes[k], Val(N)))
        factor = prod(ntuple(k -> T(weights[k][I[k]]), Val(N)))
        result += factor * workspace_get(block, LinearIndices(sizes)[I])
    end
    return result
end

@inline function difference_block_axis!(block, dim, idx, order, start, ::Type{T}, ::Val{d}, ::Val{sizes}) where {T, d, sizes}
    step = prod(sizes[1:(d - 1)])
    return for r in start:order
        scales = derivative_scale_row(dim, idx, r, T)
        for i in length(block):-1:1
            j = mod(div(i - 1, step), sizes[d]) + 1
            if j > r
                workspace_set!(block, (workspace_get(block, i) - workspace_get(block, i - step)) * scales[j], i)
            end
        end
    end
end

@inline function load_derivative_block!(block, A, idx, out_index, scales, raw, ::Type{T}, ::Val{d}, ::Val{sizes}) where {T, d, sizes}
    N = length(sizes)
    return for I in CartesianIndices(sizes)
        if I[d] > 1
            cp = ntuple(k -> idx[k] - sizes[k] + I[k], Val(N))
            prev = ntuple(k -> cp[k] - Int(k == d), Val(N))
            delta = control_delta(A.u[cp..., out_index...], A.u[prev..., out_index...], T)
            workspace_set!(block, raw ? delta : delta * scales[I[d]], LinearIndices(sizes)[I])
        else
            workspace_set!(block, zero(T), LinearIndices(sizes)[I])
        end
    end
end

@inline function raw_difference_block_axis!(block, ::Val{d}, ::Val{sizes}) where {d, sizes}
    step = prod(sizes[1:(d - 1)])
    for i in length(block):-1:1
        if mod(div(i - 1, step), sizes[d]) > 0
            workspace_set!(block, workspace_get(block, i) - workspace_get(block, i - step), i)
        end
    end
    return
end

@inline function scale_first_block_axis!(block, dim, idx, ::Type{T}, ::Val{d}, ::Val{sizes}) where {T, d, sizes}
    scales = derivative_scale_row(dim, idx, 1, T)
    step = prod(sizes[1:(d - 1)])
    for i in 1:length(block)
        j = mod(div(i - 1, step), sizes[d]) + 1
        if j > 1
            workspace_set!(block, workspace_get(block, i) * scales[j], i)
        end
    end
    return
end

# Large blocks stream first-difference coefficients instead of materializing
# the tensor product. Storage grows with the sum of axis degrees, not their product.
@generated function stream_derivative(A::NDInterpolation{N}, idx, orders, weights, out_index, ::Type{T}, ::Val{sizes}) where {N, T, sizes}
    branches = Expr[]
    for d in 1:N
        if sizeof(T) * sizes[d] <= 16384
            push!(
                branches, :(
                    if orders[$d] > 0
                        return stream_single_axis(A, idx, orders[$d], weights, out_index, T, Val($d), Val($sizes))
                    end
                )
            )
        end
    end
    return quote
        if count(>(0), orders) == 1
            $(branches...)
        end
        stream_mixed_derivative(A, idx, orders, weights, out_index, T, Val($sizes))
    end
end

@noinline function stream_single_axis(A, idx, order, weights, out_index, ::Type{T}, ::Val{d}, ::Val{sizes}) where {T, d, sizes}
    N = length(sizes)
    p = sizes[d] - 1
    block = isbitstype(T) ? StackWorkspace{sizes[d], T}() : Array{T}(undef, sizes[d])
    scales = derivative_scale_row(A.interp_dims[d], idx[d], 1, T)
    result = zero(T)
    for I in CartesianIndices(ntuple(k -> k == d ? (1:1) : (1:sizes[k]), Val(N)))
        workspace_set!(block, zero(T), 1)
        for j in 2:sizes[d]
            cp = ntuple(k -> idx[k] - sizes[k] + (k == d ? j : I[k]), Val(N))
            prev = ntuple(k -> cp[k] - Int(k == d), Val(N))
            delta = control_delta(A.u[cp..., out_index...], A.u[prev..., out_index...], T)
            workspace_set!(block, delta * scales[j], j)
        end
        difference_block_axis!(block, A.interp_dims[d], idx[d], order, 2, T, Val(1), Val((sizes[d],)))
        line = zero(T)
        for j in (order + 1):sizes[d]
            line += T(weights[d][j]) * workspace_get(block, j)
        end
        factor = prod(ntuple(k -> k == d ? one(T) : T(weights[k][I[k]]), Val(N)))
        result += factor * line
    end
    return result
end

@noinline function stream_mixed_derivative(A, idx, orders, weights, out_index, ::Type{T}, ::Val{sizes}) where {T, sizes}
    N = length(sizes)
    scales = map((dim, span) -> derivative_scale_row(dim, span, 1, T), A.interp_dims, idx)
    result = zero(T)
    for I in CartesianIndices(ntuple(d -> (orders[d] + 1):sizes[d], Val(N)))
        cp = ntuple(d -> idx[d] - sizes[d] + I[d], Val(N))
        factor = prod(ntuple(d -> T(weights[d][I[d]]), Val(N)))
        result += factor * streamed_coefficient(A, idx, cp, orders, orders, scales, out_index, T, sizes)
    end
    return result
end

# Bounded recursion for the rare large mixed/higher-order case: no basis
# contraction occurs until every finite difference in this coefficient is done.
@noinline function streamed_coefficient(A, idx, cp, orders, levels, scales, out_index, ::Type{T}, sizes)::T where {T}
    axis = findlast(>(1), levels)
    if axis === nothing
        raw = raw_control_difference(A, cp, orders, out_index, T, Val(length(cp)))
        factor = prod(
            ntuple(Val(length(cp))) do d
                iszero(orders[d]) ? one(T) : scales[d][cp[d] - idx[d] + sizes[d]]
            end
        )
        return raw * factor
    end
    lower = ntuple(d -> levels[d] - Int(d == axis), Val(length(cp)))
    prev = ntuple(d -> cp[d] - Int(d == axis), Val(length(cp)))
    right = streamed_coefficient(A, idx, cp, orders, lower, scales, out_index, T, sizes)
    left = streamed_coefficient(A, idx, prev, orders, lower, scales, out_index, T, sizes)
    q = sizes[axis] - levels[axis]
    knots = A.interp_dims[axis].knots_all
    K = derivative_work_type(eltype(knots))
    dt = K(knots[cp[axis] + q]) - K(knots[cp[axis]])
    return iszero(dt) ? zero(T) : (right - left) * (T(q) / dt)
end

@noinline function raw_control_difference(A, cp, orders, out_index, ::Type{T}, ::Val{d}) where {T, d}
    if iszero(orders[d])
        return raw_control_difference(A, cp, orders, out_index, T, Val(d - 1))
    end
    prev = ntuple(k -> cp[k] - Int(k == d), Val(length(cp)))
    right = raw_control_difference(A, cp, orders, out_index, T, Val(d - 1))
    left = raw_control_difference(A, prev, orders, out_index, T, Val(d - 1))
    return control_delta(right, left, T)
end
@inline raw_control_difference(A, cp, orders, out_index, ::Type{T}, ::Val{0}) where {T} = A.u[cp..., out_index...]

# Internal unchecked storage: every access is bounded by the local block
# loops above. Public pointer APIs keep the buffer independent of compiler internals.
mutable struct StackWorkspace{L, T}
    data::NTuple{L, T}
    StackWorkspace{L, T}() where {L, T} = new{L, T}()
end
Base.length(::StackWorkspace{L}) where {L} = L
@inline function workspace_get(block::StackWorkspace{L, T}, i) where {L, T}
    return GC.@preserve block unsafe_load(Ptr{T}(pointer_from_objref(block)), i)
end
@inline function workspace_set!(block::StackWorkspace{L, T}, value, i) where {L, T}
    GC.@preserve block unsafe_store!(Ptr{T}(pointer_from_objref(block)), convert(T, value), i)
    return nothing
end

@inline function workspace_get(block, i)
    return @inbounds block[i]
end
@inline function workspace_set!(block, value, i)
    @inbounds block[i] = value
    return nothing
end

@inline control_delta(a, b, ::Type{T}) where {T} = T(a) - T(b)
@inline control_delta(a::Integer, b::Integer, ::Type{T}) where {T} =
    T(widen(signed(typeof(a)))(a) - widen(signed(typeof(b)))(b))

# Construct only the row needed by this differencing pass.
@inline function derivative_scale_row(dim, idx, r, ::Type{T}) where {T}
    p = get_degree(dim)
    K = derivative_work_type(eltype(dim.knots_all))
    return ntuple(Val(p + 1)) do j
        if j <= r
            zero(T)
        else
            i = idx - p + j - 1
            dt = K(dim.knots_all[i + p - r + 1]) - K(dim.knots_all[i])
            iszero(dt) ? zero(T) : T(p - r + 1) / dt
        end
    end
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
