using SciMLTesting, DataInterpolationsND, Test

# ExplicitImports only sees an extension module once its triggers are loaded, so the
# weakdeps have to be brought in here for the extensions to be checked.
using ForwardDiff, KernelAbstractions, SymbolicUtils, Symbolics

@test Base.get_extension(DataInterpolationsND, :DataInterpolationsNDKernelAbstractionsExt) !== nothing

run_qa(
    DataInterpolationsND;
    ei_kwargs = (;
        all_qualified_accesses_are_public = (;
            ignore = (
                # SymbolicUtils: the hooks a callable must implement to participate in
                # symbolic terms are themselves not public -- `promote_symtype` and
                # `promote_shape` are the extension points, and `ShapeT` / `ShapeVecT`
                # are the shape types their signatures and return values are built from.
                :ShapeT, :ShapeVecT, :promote_shape, :promote_symtype,
                # Symbolics: `SymbolicT` is the unwrapped symbolic type the generated
                # interpolation call methods dispatch on; there is no public spelling.
                :SymbolicT,
                # DataInterpolationsND's own internal helpers, reached from its own
                # extension modules.
                :get_output_size, :search_value,
                # Private derivative rescaling shared with the ForwardDiff extension.
                :half_delta, :unhalf_delta,
                # Private grid launch hooks and per-point bodies shared with KA.
                :prepare_grid_controls!, :evaluate_grid_controls!,
                :grid_control_point!, :grid_cached_point!,
                :execution_backend, :evaluate_batch!, :expand_knot_vector!,
                :set_eval_idx!, :set_basis_function_eval!,
                # Use Julia's array alias analysis before scheduling concurrent writes.
                :mightalias,
                # ForwardDiff: Dual and its primal accessor are not marked public;
                # keep them allowed until ForwardDiff declares them public.
                :Dual, :value,
            ),
        ),
        all_explicit_imports_are_public = (;
            # Private backend dispatch and per-point routines shared with the
            # KernelAbstractions extension.
            ignore = (
                :CPUBackend, :evaluate_point!, :expand_knot_vector_point!,
                :set_eval_idx_point!, :set_basis_function_eval_point!,
            ),
        ),
    ),
)

# JET is run as a targeted analysis (report_call / report_opt on the public
# entry points) rather than via run_qa's JET.test_package path: typo-mode
# package analysis surfaces a JuliaSyntax parentheses warning on the
# `using EllipsisNotation: EllipsisNotation, (..)` import in src as a toplevel
# error, which is a tooling artifact, not a defect.
include("jet.jl")
