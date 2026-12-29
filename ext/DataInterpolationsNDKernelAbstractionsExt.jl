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
        backend::CPUBackend, out::Array, interp::NDInterpolation{N_in}, derivative_orders, mode::Val{grid}
    ) where {N_in, grid}
    dims = grid ? size(out)[1:N_in] : (size(out, 1),)
    indices = CartesianIndices(dims)
    # Keep task scheduling in the extension so CPU-only trimmed executables
    # can use the serial loop even when run with multiple Julia threads.
    if Threads.nthreads() == 1 || length(indices) < 16_384 || aliases_interpolation(out, interp)
        return invoke(
            DataInterpolationsND.evaluate_batch!,
            Tuple{CPUBackend, AbstractArray, NDInterpolation, Any, Val},
            backend, out, interp, derivative_orders, mode
        )
    end
    Threads.@threads for index in indices
        evaluate_point!(out, interp, derivative_orders, mode, Tuple(index))
    end
    return out
end

function DataInterpolationsND.evaluate_grid_controls!(
        backend::CPUBackend, out::Array, controls, A::NDInterpolation{N}, orders
    ) where {N}
    indices = CartesianIndices(size(out)[1:N])
    if Threads.nthreads() == 1 || length(indices) < 16_384 || aliases_interpolation(out, A)
        return invoke(
            DataInterpolationsND.evaluate_grid_controls!,
            Tuple{CPUBackend, AbstractArray, Any, NDInterpolation, Any},
            backend, out, controls, A, orders
        )
    end
    Threads.@threads for I in indices
        DataInterpolationsND.grid_cached_point!(out, controls, A, orders, Tuple(I))
    end
    return out
end

function DataInterpolationsND.evaluate_batch!(
        backend::KernelAbstractions.Backend, out, interp, derivative_orders, mode::Val{grid}
    ) where {grid}
    N_in = length(interp.interp_dims)
    dims = grid ? size(out)[1:N_in] : (size(out, 1),)
    eval_kernel(backend)(out, interp, derivative_orders, mode; ndrange = dims)
    synchronize(backend)
    return out
end

function DataInterpolationsND.set_eval_idx!(backend::KernelAbstractions.Backend, interp_dim)
    if !isempty(interp_dim.t_eval)
        set_idx_kernel(backend)(interp_dim; ndrange = length(interp_dim.t_eval))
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

function DataInterpolationsND.set_basis_function_eval!(backend::KernelAbstractions.Backend, interp_dim)
    basis_function_eval_kernel(backend)(
        interp_dim;
        ndrange = (length(interp_dim.t_eval), interp_dim.max_derivative_order_eval + 1)
    )
    synchronize(backend)
    return nothing
end

# Interpolation contains views used in broadcasting; KA CPU Const wrappers do not
# support the alias checks these views require.
@kernel function eval_kernel(out, interp, derivative_orders, grid)
    k = @index(Global, NTuple)
    evaluate_point!(out, interp, derivative_orders, grid, k)
end

@kernel function set_idx_kernel(interp_dim)
    i = @index(Global, Linear)
    set_eval_idx_point!(interp_dim, i)
end

@kernel function expand_knot_vector_kernel(knots_all, @Const(knot_values), @Const(multiplicities))
    i = @index(Global, Linear)
    expand_knot_vector_point!(knots_all, knot_values, multiplicities, i)
end

@kernel function basis_function_eval_kernel(interp_dim)
    i, derivative_order_plus_1 = @index(Global, NTuple)
    set_basis_function_eval_point!(interp_dim, i, derivative_order_plus_1)
end

function DataInterpolationsND.prepare_grid_controls!(backend::KernelAbstractions.Backend, controls, A, orders)
    grid_controls_kernel(backend)(controls, A, orders; ndrange = size(controls))
    synchronize(backend)
    return controls
end

function DataInterpolationsND.evaluate_grid_controls!(backend::KernelAbstractions.Backend, out, controls, A::NDInterpolation{N}, orders) where {N}
    grid_values_kernel(backend)(out, controls, A, orders; ndrange = size(out)[1:N])
    synchronize(backend)
    return out
end

@kernel function grid_controls_kernel(controls, A, orders)
    k = @index(Global, NTuple)
    DataInterpolationsND.grid_control_point!(controls, A, orders, k)
end

@kernel function grid_values_kernel(out, controls, A, orders)
    k = @index(Global, NTuple)
    DataInterpolationsND.grid_cached_point!(out, controls, A, orders, k)
end

end
