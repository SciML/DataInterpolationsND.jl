batch_output_type(interp::NDInterpolation) = eltype(interp.u)

function batch_output_type(
        interp::NDInterpolation{N_in, N_out, <:LinearInterpolationDimension}
    ) where {N_in, N_out}
    query_types = map(dim -> eltype(dim.t_eval), interp.interp_dims)
    return output_type(interp, promote_type(map(T -> isconcretetype(T) ? T : Union{}, query_types)...))
end

function batch_output_type(
        interp::NDInterpolation{N_in, N_out, <:BSplineInterpolationDimension}
    ) where {N_in, N_out}
    T = promote_type(eltype(interp.u), map(dim -> eltype(dim.basis_function_eval), interp.interp_dims)...)
    if interp.cache isa NURBSWeights
        return promote_type(T, eltype(interp.cache.weights))
    end
    return T
end

"""
    function eval_unstructured(
        interp::NDInterpolation{N_in};
        derivative_orders::NTuple{N_in, <:Integer} = ntuple(_ -> 0, N_in)) where {N_in}

Evaluate the interpolation in the unstructured set of points defined by `t_eval`
in the interpolation dimensions out of place. That is, `t_eval` must have the same
length for each interpolation dimension and the interpolation is evaluated at the `zip` if these `t_eval`.

## Keyword arguments

  - `derivative_orders`: The partial derivative order for each interpolation dimension. Defaults to `0` for each.
"""
function eval_unstructured(interp::NDInterpolation; kwargs...)
    n_points = length(first(interp.interp_dims).t_eval)
    out = similar(interp.u, batch_output_type(interp), (n_points, get_output_size(interp)...))
    return eval_unstructured!(out, interp; kwargs...)
end

"""
    function eval_unstructured!(
        out::AbstractArray,
        interp::NDInterpolation{N_in};
        derivative_orders::NTuple{N_in, <:Integer} = ntuple(_ -> 0, N_in)) where {N_in}

Evaluate the interpolation in the unstructured set of points defined by `t_eval`
in the interpolation dimensions in place. That is, `t_eval` must have the same
length for each interpolation dimension and the interpolation is evaluated at the `zip` if these `t_eval`.

## Keyword arguments

  - `derivative_orders`: The partial derivative order for each interpolation dimension. Defaults to `0` for each.
"""
function eval_unstructured!(
        out::AbstractArray,
        interp::NDInterpolation{N_in};
        derivative_orders::NTuple{N_in, <:Integer} = ntuple(_ -> 0, N_in)
    ) where {N_in}
    validate_derivative_orders(derivative_orders, interp; multi_point = true)
    @assert all(i -> length(interp.interp_dims[i].t_eval) == size(out, 1), N_in) "The t_eval of all interpolation dimensions must have the same length as the first dimension of out."
    @assert size(out)[2:end] == get_output_size(interp) "The size of the last N_out dimensions of out must be the same as the output size of the interpolation."
    evaluate_batch!(execution_backend(out), out, interp, derivative_orders, Val(false))
    return out
end

"""
    function eval_grid(
        interp::NDInterpolation{N_in};
        derivative_orders::NTuple{N_in, <:Integer} = ntuple(_ -> 0, N_in)) where {N_in}

Evaluate the interpolation in the Cartesian product of the `t_eval` of the interpolation dimensions
out of place.

## Keyword arguments

  - `derivative_orders`: The partial derivative order for each interpolation dimension. Defaults to `0` for each.
"""
function eval_grid(interp::NDInterpolation{N_in}; kwargs...) where {N_in}
    grid_size = map(itp_dim -> length(itp_dim.t_eval), interp.interp_dims)
    out = similar(interp.u, batch_output_type(interp), (grid_size..., get_output_size(interp)...))
    return eval_grid!(out, interp; kwargs...)
end

"""
    function eval_grid!(
        out::AbstractArray,
        interp::NDInterpolation{N_in};
        derivative_orders::NTuple{N_in, <:Integer} = ntuple(_ -> 0, N_in)) where {N_in}

Evaluate the interpolation in the Cartesian product of the `t_eval` of the interpolation dimensions
in place.

## Keyword arguments

  - `derivative_orders`: The partial derivative order for each interpolation dimension. Defaults to `0` for each.
"""
function eval_grid!(
        out::AbstractArray,
        interp::NDInterpolation{N_in};
        derivative_orders::NTuple{N_in, <:Integer} = ntuple(_ -> 0, N_in)
    ) where {N_in}
    validate_derivative_orders(derivative_orders, interp; multi_point = true)
    @assert all(i -> size(out, i) == length(interp.interp_dims[i].t_eval), N_in) "For the first N_in dimensions of out the length must match the t_eval of the corresponding interpolation dimension."
    @assert size(out)[(N_in + 1):end] == get_output_size(interp) "The size of the last N_out dimensions of out must be the same as the output size of the interpolation."
    evaluate_batch!(execution_backend(out), out, interp, derivative_orders, Val(true))
    return out
end

function evaluate_point!(out, A, derivative_orders, ::Val{eval_grid}, k) where {eval_grid}
    N_in = length(A.interp_dims)
    N_out = ndims(A.u) - N_in

    if eval_grid
        t_eval = ntuple(i -> A.interp_dims[i].t_eval[k[i]], N_in)
        idx_eval = ntuple(i -> A.interp_dims[i].idx_eval[k[i]], N_in)
    else
        t_eval = ntuple(i -> A.interp_dims[i].t_eval[only(k)], N_in)
        idx_eval = ntuple(i -> A.interp_dims[i].idx_eval[only(k)], N_in)
    end

    # For unstructured evaluation (eval_grid=false), k is a 1-tuple containing
    # the linear index. Convert to scalar for proper method dispatch in BSpline code.
    multi_point_index = eval_grid ? k : only(k)

    return if iszero(N_out)
        out[k...] = _interpolate!(
            make_out(A, t_eval), A, t_eval, idx_eval, derivative_orders, multi_point_index
        )
    else
        _interpolate!(
            view(out, k..., ..),
            A, t_eval, idx_eval, derivative_orders, multi_point_index
        )
    end
end

function evaluate_batch!(
        ::CPUBackend, out, interp::NDInterpolation{N_in}, derivative_orders, mode::Val{grid}
    ) where {N_in, grid}
    dims = grid ? size(out)[1:N_in] : (size(out, 1),)
    for index in CartesianIndices(dims)
        evaluate_point!(out, interp, derivative_orders, mode, Tuple(index))
    end
    return out
end
