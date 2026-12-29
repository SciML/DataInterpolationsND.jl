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

# A typed default at the public entry keeps plain value calls independent of
# the derivative call graph. Other interpolation families keep their evaluator.
@inline function _interpolate_value!(out, A::NDInterpolation{N}, t, idx, multi_point_index) where {N}
    return _interpolate!(out, A, t, idx, ntuple(_ -> 0, Val(N)), multi_point_index)
end

@inline function _interpolate_value!(
        out, A::NDInterpolation{N, NO, ID, EmptyCache}, t, idx, multi_point_index
    ) where {N, NO, ID <: BSplineInterpolationDimension}
    out = make_zero!!(out)
    degrees = map(get_degree, A.interp_dims)
    weights = get_spline_weights_all(A, t, idx, ntuple(_ -> 0, Val(N)), multi_point_index)
    return contract_spline_value!(out, A, idx, degrees, weights)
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
                map(eltype, weights)...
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

    return contract_spline_value!(out, A, idx, degrees, basis_function_vals)
end

@inline function contract_spline_value!(out, A::NDInterpolation{N_in, N_out}, idx, degrees, basis_function_vals) where {N_in, N_out}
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
    # Basis weights determine the result type. Abstract knots may need a wider
    # concrete arithmetic type for the derivative workspace.
    result_type = promote_type(
        derivative_control_type(A, idx, degrees),
        map(eltype, weights)...
    )
    T0 = promote_type(
        result_type,
        map(dim -> knot_value_type(dim.knots_all), A.interp_dims)...
    )
    seed_type = iszero(N_out) ? typeof(out) : eltype(out)
    T0 = promote_type(T0, isconcretetype(seed_type) ? seed_type : Union{})
    T = derivative_work_type(T0)
    if any(map((order, weight) -> !iszero(order) && all(iszero, weight), derivative_orders, weights))
        return iszero(N_out) ? zero(promote_type(typeof(out), result_type)) : out
    end
    # Use a scalar accumulator for each output component. In particular, do not
    # round each local contribution back to Float16 or allocate an output array
    # inside a device kernel.
    if iszero(N_out)
        return convert(promote_type(typeof(out), result_type), derivative_component(A, idx, derivative_orders, degrees, weights, (), T))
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

@inline @generated function derivative_component(
        A::NDInterpolation{N, NO, ID, C, U, Dims}, idx, orders, degrees, weights, out_index, ::Type{T}
    ) where {N, NO, ID, C, U, Dims, T}
    sizes = ntuple(d -> Dims.parameters[d].parameters[end] + 1, N)
    # Three-axis Float32 stencils retain the block to avoid repeated rescaling
    # of the same inputs; the smaller mixed stencils benefit from fusion.
    return quote
        if ($N == 2 || ($N == 3 && T === Float64)) && T <: Union{Float32, Float64} && eltype(A.u) <: Union{Float32, Float64} && all(==(1), orders)
            first_derivative_component(A, idx, orders, weights, out_index, T, Val($sizes))
        else
            block_derivative(A, idx, orders, weights, out_index, T, Val($sizes))
        end
    end
end

# For first partials in up to three axes, fuse the bounded (at most eight
# controls) raw stencil with contraction instead of materializing a local block.
@inline function raw_first_coefficient(A, cp, orders, out_index, ::Type{T}, ::Val{d}) where {T, d}
    right = raw_first_coefficient(A, cp, orders, out_index, T, Val(d - 1))
    orders[d] == 0 && return right
    prev = ntuple(k -> cp[k] - Int(k == d), Val(length(cp)))
    left = raw_first_coefficient(A, prev, orders, out_index, T, Val(d - 1))
    return control_delta(right, left, T)
end

# Callers check the complete support, or traverse validated one-based controls.
@inline raw_first_coefficient(A, cp, orders, out_index, ::Type{T}, ::Val{0}) where {T} =
    T(@inbounds A.u[cp..., out_index...])

@generated function apply_first_scales(raw, scales, orders, I, ::Type{T}, ::Val{N}) where {T, N}
    phases = [
        :(
            if orders[$d] > 0
                raw = scaled_delta(raw, scales[$d][I[$d]], T)
            end
        ) for d in 1:N
    ]
    return quote
        $(Expr(:meta, :inline))
        $(phases...)
        raw
    end
end

@inline function first_derivative_component(A, idx, orders, weights, out_index, ::Type{T}, ::Val{sizes}) where {T, sizes}
    N = length(sizes)
    checkbounds(A.u, ntuple(d -> (idx[d] - sizes[d] + 1):idx[d], Val(N))..., out_index...)
    scales = map(A.interp_dims, idx, orders) do dim, span, r
        iszero(r) ? ntuple(_ -> zero(T), Val(get_degree(dim) + 1)) : derivative_scale_row(dim, span, 1, T)
    end
    result = zero(T)
    for I in CartesianIndices(ntuple(d -> (orders[d] + 1):sizes[d], Val(N)))
        cp = ntuple(d -> idx[d] - sizes[d] + I[d], Val(N))
        raw = raw_first_coefficient(A, cp, orders, out_index, T, Val(N))
        raw = apply_first_scales(raw, scales, orders, I, T, Val(N))
        factor = prod(ntuple(d -> T(weights[d][I[d]]), Val(N)))
        result += factor * raw
    end
    return result
end

# A compact local control block: difference every active axis before any basis
# contraction. Loops keep generated code linear in the number of axes.
@generated function block_derivative(A, idx, orders, weights, out_index, ::Type{T}, ::Val{sizes}, ::Val{limit} = Val(16384)) where {T, sizes, limit}
    N = length(sizes)
    if prod(sizes) * sizeof(T) > limit
        return :(stream_derivative(A, idx, orders, weights, out_index, T, Val($sizes), Val($limit)))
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
        if mixed && eltype(A.u) <: Integer
            return stream_derivative(A, idx, orders, weights, out_index, T, Val($sizes), Val($limit))
        end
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
                delta = workspace_delta(workspace_get(block, i), workspace_get(block, i - step))
                workspace_set!(block, scaled_delta(delta, scales[j], T), i)
            end
        end
    end
end

@inline function load_derivative_block!(block, A, idx, out_index, scales, raw, ::Type{T}, ::Val{d}, ::Val{sizes}) where {T, d, sizes}
    N = length(sizes)
    checkbounds(A.u, ntuple(k -> (idx[k] - sizes[k] + 1):idx[k], Val(N))..., out_index...)
    return @inbounds for I in CartesianIndices(sizes)
        if I[d] > 1
            cp = ntuple(k -> idx[k] - sizes[k] + I[k], Val(N))
            prev = ntuple(k -> cp[k] - Int(k == d), Val(N))
            delta = control_delta(A.u[cp..., out_index...], A.u[prev..., out_index...], T)
            workspace_set!(block, raw ? delta : scaled_delta(delta, scales[I[d]], T), LinearIndices(sizes)[I])
        else
            workspace_set!(block, zero(T), LinearIndices(sizes)[I])
        end
    end
end

@inline function raw_difference_block_axis!(block, ::Val{d}, ::Val{sizes}) where {d, sizes}
    step = prod(sizes[1:(d - 1)])
    for i in length(block):-1:1
        if mod(div(i - 1, step), sizes[d]) > 0
            workspace_set!(block, workspace_delta(workspace_get(block, i), workspace_get(block, i - step)), i)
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
            workspace_set!(block, scaled_delta(workspace_get(block, i), scales[j], T), i)
        end
    end
    return
end

# Large tensors are tiled over inactive axes, and over active axes when
# necessary. Each output tile includes the finite-difference halo, so work is
# polynomial in the orders and no coefficient is evaluated recursively.
@noinline function stream_derivative(A, idx, orders, weights, out_index, ::Type{T}, ::Val{sizes}, ::Val{limit} = Val(16384)) where {T, sizes, limit}
    N = length(sizes)
    R = raw_workspace_type(A, T)
    capacity = max(1, div(limit, sizeof(T) + (R === T ? 0 : sizeof(R))))
    halo = ntuple(d -> orders[d] + 1, Val(N))
    if prod(halo) > capacity
        return wide_halo_derivative(A, idx, orders, weights, out_index, T, Val(sizes))
    end
    extent = halo
    for d in 1:N
        if orders[d] > 0
            available = div(capacity, div(prod(extent), extent[d]))
            old_extent = extent
            extent = ntuple(k -> k == d ? min(sizes[d], available) : old_extent[k], Val(N))
        end
    end
    tile_extent = extent
    interior = ntuple(d -> tile_extent[d] - orders[d], Val(N))
    counts = ntuple(d -> cld(sizes[d] - orders[d], interior[d]), Val(N))
    block = isbitstype(T) ? StackWorkspace{capacity, T}() : Vector{T}(undef, capacity)
    raw = R === T ? block : (isbitstype(R) ? StackWorkspace{capacity, R}() : Vector{R}(undef, capacity))
    first_scales = map((dim, span) -> derivative_scale_row(dim, span, 1, T), A.interp_dims, idx)
    result = zero(T)
    for tile in CartesianIndices(counts)
        first = ntuple(d -> (tile[d] - 1) * interior[d] + 1, Val(N))
        shape = ntuple(d -> min(tile_extent[d], sizes[d] - first[d] + 1), Val(N))
        result += derivative_tile!(block, raw, A, idx, orders, weights, first_scales, out_index, T, R, sizes, first, shape)
    end
    return result
end

@inline raw_workspace_type(A, ::Type{T}) where {T} =
    eltype(A.u) <: Integer ? promote_type(Int128, widen(signed(eltype(A.u)))) : T

@generated function derivative_tile!(block, raw, A::NDInterpolation{N}, idx, orders, weights, first_scales, out_index, ::Type{T}, ::Type{R}, sizes, first, shape) where {T, R, N}
    phases = Expr[]
    for d in 1:N
        push!(phases, :(orders[$d] > 0 && tile_raw_axis!(raw, shape, Val($d))))
    end
    if R !== T
        push!(
            phases, quote
                for i in 1:prod(shape)
                    workspace_set!(block, T(workspace_get(raw, i)), i)
                end
            end
        )
    end
    for d in 1:N
        push!(phases, :(orders[$d] > 0 && tile_scale_axis!(block, first_scales[$d], shape, first[$d], R, Val($d))))
    end
    for d in 1:N
        push!(phases, :(tile_higher_axis!(block, A.interp_dims[$d], idx[$d], orders[$d], shape, first[$d], T, Val($d))))
    end
    return quote
        $(Expr(:meta, :inline))
        load_tile!(raw, A, idx, out_index, R, sizes, first, shape)
        $(phases...)
        contract_tile(block, orders, weights, T, first, shape)
    end
end

@inline function load_tile!(block, A, idx, out_index, ::Type{T}, sizes::NTuple{N}, first, shape) where {T, N}
    ranges = ntuple(d -> (idx[d] - sizes[d] + first[d]):(idx[d] - sizes[d] + first[d] + shape[d] - 1), Val(N))
    checkbounds(A.u, ranges..., out_index...)
    linear = LinearIndices(shape)
    return @inbounds for I in CartesianIndices(shape)
        cp = ntuple(d -> idx[d] - sizes[d] + first[d] + I[d] - 1, Val(N))
        workspace_set!(block, T(A.u[cp..., out_index...]), linear[I])
    end
end

struct RawDifferenceOp end
struct ScaleAxisOp{S, R}
    scales::S
    first::Int
end
struct HigherDifferenceOp{S}
    scales::S
    first::Int
end

@inline (::RawDifferenceOp)(block, i, prev, j) =
    workspace_set!(block, workspace_delta(workspace_get(block, i), workspace_get(block, prev)), i)
@inline (op::ScaleAxisOp{S, R})(block, i, prev, j) where {S, R} =
    workspace_set!(block, scaled_delta(workspace_get(block, i), op.scales[op.first + j - 1], R), i)
@inline (op::HigherDifferenceOp)(block, i, prev, j) =
    workspace_set!(block, scaled_delta(workspace_delta(workspace_get(block, i), workspace_get(block, prev)), op.scales[op.first + j - 1], typeof(workspace_get(block, i))), i)

# Runtime axis and one non-inlined body per operation type keep compilation
# independent of the axis position. Descending rows preserve each prior level.
@noinline function axis_pass!(op::F, block, shape::NTuple{N}, d, lo) where {F, N}
    stride = 1
    for k in 1:(d - 1)
        stride *= shape[k]
    end
    len = shape[d]
    outer = 1
    for k in (d + 1):N
        outer *= shape[k]
    end
    if stride == 1
        for o in 0:(outer - 1)
            base = o * len
            for j in len:-1:lo
                op(block, base + j, base + j - 1, j)
            end
        end
        return nothing
    end
    for o in 0:(outer - 1)
        base = o * stride * len
        for j in len:-1:lo
            off = base + (j - 1) * stride
            for k in 1:stride
                op(block, off + k, off + k - stride, j)
            end
        end
    end
    return nothing
end

@inline function tile_raw_axis!(block, shape, ::Val{d}) where {d}
    return axis_pass!(RawDifferenceOp(), block, shape, d, 2)
end

@inline function tile_scale_axis!(block, scales, shape, first, ::Type{R}, ::Val{d}) where {R, d}
    return axis_pass!(ScaleAxisOp{typeof(scales), R}(scales, first), block, shape, d, 2)
end

@inline function tile_higher_axis!(block, dim, idx, order, shape, first, ::Type{T}, ::Val{d}) where {T, d}
    for r in 2:order
        scales = derivative_scale_row(dim, idx, r, T)
        axis_pass!(HigherDifferenceOp(scales, first), block, shape, d, r + 1)
    end
    return nothing
end

@inline function contract_tile(block, orders, weights, ::Type{T}, first::NTuple{N}, shape) where {T, N}
    inactive = prod(ntuple(d -> iszero(orders[d]) ? T(weights[d][first[d]]) : one(T), Val(N)))
    result = zero(T)
    linear = LinearIndices(shape)
    for I in CartesianIndices(ntuple(d -> (orders[d] + 1):shape[d], Val(N)))
        factor = prod(ntuple(d -> iszero(orders[d]) ? one(T) : T(weights[d][first[d] + I[d] - 1]), Val(N)))
        result += factor * workspace_get(block, linear[I])
    end
    return inactive * result
end

# If even one output coefficient's halo exceeds the tile cap, evaluate
# separable difference lines. Recursion is over dimensions, never orders;
# every line is differenced by loops and needs only degree-sized storage.
@noinline function wide_halo_derivative(A, idx, orders, weights, out_index, ::Type{T}, ::Val{sizes}) where {T, sizes}
    N = length(sizes)
    result = zero(T)
    for I in CartesianIndices(ntuple(d -> (orders[d] + 1):sizes[d], Val(N)))
        cp = ntuple(d -> idx[d] - sizes[d] + I[d], Val(N))
        coefficient = difference_lines(A, idx, cp, orders, out_index, T, Val(sizes), Val(N))
        factor = prod(ntuple(d -> T(weights[d][I[d]]), Val(N)))
        result += factor * coefficient
    end
    return result
end

@noinline function difference_lines(A, idx, cp, orders, out_index, ::Type{T}, ::Val{sizes}, ::Val{d})::T where {T, sizes, d}
    order = orders[d]
    order <= 1 && return difference_lines(A, idx, cp, orders, out_index, T, Val(sizes), Val(d - 1))
    line = isbitstype(T) ? StackWorkspace{sizes[d], T}() : Vector{T}(undef, sizes[d])
    for j in 1:order
        point = ntuple(k -> k == d ? cp[k] - order + j : cp[k], Val(length(cp)))
        workspace_set!(line, difference_lines(A, idx, point, orders, out_index, T, Val(sizes), Val(d - 1)), j)
    end
    for r in 2:order
        scales = derivative_scale_row(A.interp_dims[d], idx[d], r, T)
        for j in order:-1:r
            delta = workspace_delta(workspace_get(line, j), workspace_get(line, j - 1))
            workspace_set!(line, scaled_delta(delta, scales[cp[d] - idx[d] + sizes[d] - order + j], T), j)
        end
    end
    return workspace_get(line, order)
end

@inline function difference_lines(A, idx, cp, orders, out_index, ::Type{T}, ::Val{sizes}, ::Val{0}) where {T, sizes}
    ranges = ntuple(d -> (cp[d] - Int(orders[d] > 0)):cp[d], Val(length(cp)))
    checkbounds(A.u, ranges..., out_index...)
    R = raw_workspace_type(A, T)
    raw = T(first_raw_coefficient(A, cp, orders, out_index, R, Val(length(cp))))
    return scale_raw_coefficient(raw, A, cp, orders, T, Val(sizes))
end

@generated function scale_raw_coefficient(raw, A::NDInterpolation{N}, cp, orders, ::Type{T}, ::Val{sizes}) where {N, T, sizes}
    phases = map(1:N) do d
        p = sizes[d] - 1
        quote
            if orders[$d] > 0
                knots = A.interp_dims[$d].knots_all
                K = derivative_work_type(knot_value_type(knots))
                dt = K(knots[cp[$d] + $p]) - K(knots[cp[$d]])
                scale = iszero(dt) ? zero(T) : T($p) / dt
                raw = scaled_delta(raw, scale, raw_workspace_type(A, T))
            end
        end
    end
    return quote
        $(Expr(:meta, :inline))
        $(phases...)
        T(raw)
    end
end

@noinline function first_raw_coefficient(A, cp, orders, out_index, ::Type{T}, ::Val{d}) where {T, d}
    orders[d] == 0 && return first_raw_coefficient(A, cp, orders, out_index, T, Val(d - 1))
    prev = ntuple(k -> cp[k] - Int(k == d), Val(length(cp)))
    right = first_raw_coefficient(A, cp, orders, out_index, T, Val(d - 1))
    left = first_raw_coefficient(A, prev, orders, out_index, T, Val(d - 1))
    return T <: Integer ? T(right) - T(left) : control_delta(right, left, T)
end
@inline first_raw_coefficient(A, cp, orders, out_index, ::Type{T}, ::Val{0}) where {T} = A.u[cp..., out_index...]

# Internal unchecked storage: every access is bounded by the local block
# loops above. Public pointer APIs keep the buffer independent of compiler internals.
mutable struct StackWorkspace{L, T}
    data::NTuple{L, T}
    StackWorkspace{L, T}() where {L, T} = new{L, T}()
end
@inline function axis_pass!(op::F, block::StackWorkspace{L, T}, shape::NTuple{N}, d, lo) where {F, L, T, N}
    return GC.@preserve block axis_pass!(op, Ptr{T}(pointer_from_objref(block)), shape, d, lo)
end

Base.length(::StackWorkspace{L}) where {L} = L
@inline function workspace_get(block::StackWorkspace{L, T}, i) where {L, T}
    return GC.@preserve block unsafe_load(Ptr{T}(pointer_from_objref(block)), i)
end
@inline function workspace_set!(block::StackWorkspace{L, T}, value, i) where {L, T}
    GC.@preserve block unsafe_store!(Ptr{T}(pointer_from_objref(block)), convert(T, value), i)
    return nothing
end

@inline workspace_get(p::Ptr{T}, i) where {T} = unsafe_load(p, i)
@inline function workspace_set!(p::Ptr{T}, value, i) where {T}
    unsafe_store!(p, convert(T, value), i)
    return nothing
end

@inline function workspace_get(block, i)
    return @inbounds block[i]
end
@inline function workspace_set!(block, value, i)
    @inbounds block[i] = value
    return nothing
end

# Halving before every Float32 difference avoids overflow without Float64
# arithmetic. Restore the factor only after knot scaling, including for mixed
# differences, so their cancellation still happens before any knot scales.
# Subnormal inputs may lose their lowest bit before knot scaling.
@inline half_delta(a) = a
@inline half_delta(a::Float32) = 0.5f0 * a
@inline half_delta(a::ComplexF32) = 0.5f0 * a
@inline unhalf_delta(a, ::Type) = a
@inline unhalf_delta(a, ::Type{Float32}) = a + a
@inline unhalf_delta(a, ::Type{ComplexF32}) = a + a
@inline workspace_delta(a, b) = half_delta(a) - half_delta(b)
@inline scaled_delta(a, scale, ::Type{T}) where {T} = unhalf_delta(a * scale, T)

@inline control_delta(a, b, ::Type{T}) where {T} = workspace_delta(T(a), T(b))
@inline control_delta(a::Integer, b::Integer, ::Type{T}) where {T} =
    half_delta(T(widen(signed(typeof(a)))(a) - widen(signed(typeof(b)))(b)))

# Construct only the row needed by this differencing pass.
@noinline function derivative_scale_row(dim, idx, r, ::Type{T}) where {T}
    p = get_degree(dim)
    K = derivative_work_type(knot_value_type(dim.knots_all))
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
