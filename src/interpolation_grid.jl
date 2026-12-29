# A Cartesian grid reuses each control coefficient many times. Difference the
# control tensor once, preserving raw mixed differences before knot scaling.
evaluate_derivative_grid!(backend, out, A, orders) = false

function evaluate_derivative_grid!(
        backend, out, A::NDInterpolation{N, NO, ID, EmptyCache}, orders
    ) where {N, NO, ID <: BSplineInterpolationDimension}
    N <= 3 || return false
    eltype(A.u) <: Union{Float32, Float64} || return false
    all(isconcretetype, map(dim -> eltype(dim.knots_all), A.interp_dims)) || return false
    all(isconcretetype, map(dim -> eltype(dim.t_eval), A.interp_dims)) || return false
    all(d -> d.extrapolation == ExtrapolationType.Extension, A.interp_dims) || return false
    all(r -> r <= 1, orders) && any(>(0), orders) || return false
    all(d -> orders[d] <= get_degree(A.interp_dims[d]), 1:N) || return false
    prod(size(out)[1:N]) >= length(A.u) || return false
    all(ax -> ax isa Base.OneTo, axes(A.u)) || return false
    Base.mightalias(out, A.u) && return false
    any(A.interp_dims) do dim
        Base.mightalias(out, dim.t) || Base.mightalias(out, dim.t_eval) ||
            Base.mightalias(out, dim.idx_eval) || Base.mightalias(out, dim.knots_all) ||
            Base.mightalias(out, dim.basis_function_eval)
    end && return false
    T = derivative_work_type(
        promote_type(
            eltype(A.u), eltype(out),
            map(d -> eltype(d.knots_all), A.interp_dims)...,
            map(d -> eltype(d.basis_function_eval), A.interp_dims)...,
            map(d -> eltype(d.t_eval), A.interp_dims)...
        )
    )
    T <: Union{Float32, Float64} || return false
    controls = similar(A.u, T)
    prepare_grid_controls!(backend, controls, A, orders)
    evaluate_grid_controls!(backend, out, controls, A, Val(orders))
    return true
end

function grid_control_point!(controls, A::NDInterpolation{N, NO}, orders, index) where {N, NO}
    T = eltype(controls)
    cp = ntuple(d -> index[d], Val(N))
    out_index = ntuple(d -> index[N + d], Val(NO))
    if any(d -> orders[d] > 0 && cp[d] == 1, 1:N)
        controls[index...] = zero(T)
    else
        sizes = map(d -> get_degree(d) + 1, A.interp_dims)
        R = raw_workspace_type(A, T)
        raw = raw_first_coefficient(A, cp, orders, out_index, R, Val(N))
        controls[index...] = scale_raw_coefficient(raw, A, cp, orders, T, Val(sizes))
    end
    return nothing
end

function prepare_grid_controls!(::CPUBackend, controls, A, orders)
    for I in CartesianIndices(controls)
        grid_control_point!(controls, A, orders, Tuple(I))
    end
    return controls
end

@inline function grid_control_component(controls, idx, weights, degrees, ::Val{O}, out_index) where {O}
    N = length(O)
    T = eltype(controls)
    result = zero(T)
    for I in CartesianIndices(ntuple(d -> 1:(degrees[d] + 1), Val(N)))
        factor = prod(ntuple(d -> T(weights[d][O[d] + I[d]]), Val(N)))
        cp = ntuple(d -> idx[d] + I[d] - degrees[d] - 1, Val(N))
        result += factor * controls[cp..., out_index...]
    end
    return result
end

function grid_cached_point!(out, controls, A::NDInterpolation{N, NO}, orders::Val{O}, k) where {N, NO, O}
    idx = ntuple(d -> A.interp_dims[d].idx_eval[k[d]], Val(N))
    degrees = ntuple(d -> get_degree(A.interp_dims[d]) - O[d], Val(N))
    weights = ntuple(d -> view(A.interp_dims[d].basis_function_eval, k[d], :, O[d] + 1), Val(N))
    if iszero(NO)
        out[k...] = grid_control_component(controls, idx, weights, degrees, orders, ())
    else
        for J in CartesianIndices(get_output_size(A))
            out[k..., Tuple(J)...] = grid_control_component(controls, idx, weights, degrees, orders, Tuple(J))
        end
    end
    return nothing
end

function evaluate_grid_controls!(::CPUBackend, out, controls, A::NDInterpolation{N}, orders) where {N}
    for I in CartesianIndices(size(out)[1:N])
        grid_cached_point!(out, controls, A, orders, Tuple(I))
    end
    return out
end
