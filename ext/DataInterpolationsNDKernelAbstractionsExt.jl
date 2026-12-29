module DataInterpolationsNDKernelAbstractionsExt

using DataInterpolationsND: DataInterpolationsND, NDInterpolation, NURBSWeights, CPUBackend, evaluate_point!,
    expand_knot_vector_point!, set_eval_idx_point!, set_basis_function_eval_point!
using KernelAbstractions: KernelAbstractions, @Const, @index, @kernel, get_backend,
    synchronize

function DataInterpolationsND.execution_backend(array::AbstractArray)
    storage = parent(array)
    storage === array || return DataInterpolationsND.execution_backend(storage)
    backend = get_backend(array)
    return backend isa KernelAbstractions.CPU ? CPUBackend() : backend
end

function aliases_interpolation(out, interp)
    Base.mightalias(out, interp.u) && return true
    for dim in interp.interp_dims, field in fieldnames(typeof(dim))
        value = getfield(dim, field)
        value isa AbstractArray && Base.mightalias(out, value) && return true
    end
    return interp.cache isa NURBSWeights && Base.mightalias(out, interp.cache.weights)
end

function DataInterpolationsND.evaluate_batch!(
        backend::CPUBackend, out::Array, interp::NDInterpolation{N_in}, derivative_orders, mode::Val{grid}, fold::Val
    ) where {N_in, grid}
    dims = grid ? size(out)[1:N_in] : (size(out, 1),)
    indices = CartesianIndices(dims)
    # Keep task scheduling in the extension so CPU-only trimmed executables
    # can use the serial loop even when run with multiple Julia threads.
    if Threads.nthreads() == 1 || length(indices) < 16_384 || aliases_interpolation(out, interp)
        return invoke(
            DataInterpolationsND.evaluate_batch!,
            Tuple{CPUBackend, AbstractArray, NDInterpolation, Any, Val, Val},
            backend, out, interp, derivative_orders, mode, fold
        )
    end
    Threads.@threads for index in indices
        evaluate_point!(out, interp, derivative_orders, mode, Tuple(index), fold)
    end
    return out
end

function DataInterpolationsND.evaluate_batch!(
        backend::KernelAbstractions.Backend, out, interp, derivative_orders, mode::Val{grid}, fold::Val
    ) where {grid}
    N_in = length(interp.interp_dims)
    dims = grid ? size(out)[1:N_in] : (size(out, 1),)
    eval_kernel(backend)(out, interp, derivative_orders, mode, fold; ndrange = dims)
    synchronize(backend)
    return out
end

function DataInterpolationsND.set_eval_idx!(backend::KernelAbstractions.Backend, interp_dim, fold::Val)
    if !isempty(interp_dim.t_eval)
        set_idx_kernel(backend)(interp_dim, fold; ndrange = length(interp_dim.t_eval))
    end
    synchronize(backend)
    return nothing
end

function DataInterpolationsND.expand_knot_vector!(backend::KernelAbstractions.Backend, knots_all, knot_values, multiplicities)
    expand_knot_vector_kernel(backend)(
        knots_all, knot_values, multiplicities; ndrange = length(knot_values)
    )
    synchronize(backend)
    return nothing
end

function DataInterpolationsND.set_basis_function_eval!(backend::KernelAbstractions.Backend, interp_dim, fold::Val)
    basis_function_eval_kernel(backend)(
        interp_dim, fold;
        ndrange = (length(interp_dim.t_eval), interp_dim.max_derivative_order_eval + 1)
    )
    synchronize(backend)
    return nothing
end

# Interpolation contains views used in broadcasting; KA CPU Const wrappers do not
# support the alias checks these views require.
@kernel function eval_kernel(out, interp, derivative_orders, grid, fold)
    k = @index(Global, NTuple)
    evaluate_point!(out, interp, derivative_orders, grid, k, fold)
end

@kernel function set_idx_kernel(interp_dim, fold)
    i = @index(Global, Linear)
    set_eval_idx_point!(interp_dim, i, fold)
end

@kernel function expand_knot_vector_kernel(knots_all, @Const(knot_values), @Const(multiplicities))
    i = @index(Global, Linear)
    expand_knot_vector_point!(knots_all, knot_values, multiplicities, i)
end

@kernel function basis_function_eval_kernel(interp_dim, fold)
    i, derivative_order_plus_1 = @index(Global, NTuple)
    set_basis_function_eval_point!(interp_dim, i, derivative_order_plus_1, fold)
end

end
