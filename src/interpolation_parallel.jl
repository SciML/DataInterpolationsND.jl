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
    out = similar(interp.u, (n_points, get_output_size(interp)...))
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
    Base.require_one_based_indexing(out)
    foreach(dim -> Base.require_one_based_indexing(dim.t_eval), interp.interp_dims)
    validate_derivative_orders(derivative_orders, interp; multi_point = true)
    @assert all(i -> length(interp.interp_dims[i].t_eval) == size(out, 1), 1:N_in) "The t_eval of all interpolation dimensions must have the same length as the first dimension of out."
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
    out = similar(interp.u, (grid_size..., get_output_size(interp)...))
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
    Base.require_one_based_indexing(out)
    foreach(dim -> Base.require_one_based_indexing(dim.t_eval), interp.interp_dims)
    validate_derivative_orders(derivative_orders, interp; multi_point = true)
    @assert all(i -> size(out, i) == length(interp.interp_dims[i].t_eval), 1:N_in) "For the first N_in dimensions of out the length must match the t_eval of the corresponding interpolation dimension."
    @assert size(out)[(N_in + 1):end] == get_output_size(interp) "The size of the last N_out dimensions of out must be the same as the output size of the interpolation."
    evaluate_batch!(execution_backend(out), out, interp, derivative_orders, Val(true))
    return out
end

@inline function evaluate_point!(out, A, derivative_orders, ::Val{eval_grid}, k) where {eval_grid}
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

# Scalar batches preserve the read-only input loads used by KA's @Const path.
# Vector outputs use views whose alias checks do not support Const wrappers.
struct CPUReadOnly end
adapt_structure(::CPUReadOnly, array::Array) = Base.Experimental.Const(array)
cpu_batch_input(interp::NDInterpolation) = interp
cpu_batch_input(interp::NDInterpolation{N_in, 0}) where {N_in} = adapt_structure(CPUReadOnly(), interp)

function evaluate_batch!(::CPUBackend, out, interp, derivative_orders, mode::Val)
    return evaluate_cpu_batch!(out, cpu_batch_input(interp), derivative_orders, mode)
end

# Only known storage with independent element writes may be threaded.
# Unknown wrappers (including wrappers around packed storage) stay serial.
independent_writes(::AbstractArray) = false
independent_writes(::Array) = true
independent_writes(a::SubArray) = independent_writes(parent(a)) &&
    all(index -> index isa Union{Int, AbstractUnitRange{Int}, Base.Slice}, parentindices(a))
independent_writes(a::Base.ReshapedArray) = independent_writes(parent(a))
independent_writes(a::PermutedDimsArray) = independent_writes(parent(a))

function evaluate_cpu_batch!(out, interp::NDInterpolation{N_in}, derivative_orders, mode::Val{grid}) where {N_in, grid}
    dims = grid ? size(out)[1:N_in] : (size(out, 1),)
    indices = CartesianIndices(dims)
    # Keep small batches serial; large batches write disjoint output points.
    if length(indices) >= 4096 && Threads.nthreads() > 1 && independent_writes(out)
        if last(dims) >= Threads.nthreads()
            # Keep the inner axes as OneTo ranges for efficient column traversal.
            Threads.@threads for outer in 1:last(dims)
                column = CartesianIndices((Base.front(dims)..., outer:outer))
                evaluate_cpu_points!(out, interp, derivative_orders, mode, column)
            end
        else
            evaluate_cpu_thin_batch!(out, interp, derivative_orders, mode, dims)
        end
    else
        evaluate_cpu_points!(out, interp, derivative_orders, mode, indices)
    end
    return out
end

@inline function evaluate_cpu_points!(out, interp, derivative_orders, mode, indices)
    for index in indices
        @inbounds evaluate_point!(out, interp, derivative_orders, mode, Tuple(index))
    end
    return nothing
end

# Long, skinny grids still need enough independent chunks to use the CPU pool.
function evaluate_cpu_thin_batch!(out, interp, derivative_orders, mode, dims)
    split_axis = length(dims) - argmax(reverse(dims)) + 1
    chunk_size = cld(dims[split_axis], Threads.nthreads())
    Threads.@threads for chunk in 1:Threads.nthreads()
        lo = (chunk - 1) * chunk_size + 1
        hi = min(chunk * chunk_size, dims[split_axis])
        ranges = ntuple(length(dims)) do i
            i == split_axis ? (lo:hi) : (1:dims[i])
        end
        evaluate_cpu_points!(out, interp, derivative_orders, mode, CartesianIndices(ranges))
    end
    return nothing
end
