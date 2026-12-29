using AllocCheck

evaluate_scalar(interp, x) = interp(x)
evaluate_grid!(out, interp) = eval_grid!(out, interp)
evaluate_unstructured!(out, interp) = eval_unstructured!(out, interp)
evaluate_one!(out, interp) = DataInterpolationsND.evaluate_point!(out, interp, (0,), Val(false), (1,), Val(false))

@testset "Extrapolation hot paths" begin
    for mode in instances(ExtrapolationType.T)
        interp = NDInterpolation(
            [0.0, 1.0, 2.0],
            LinearInterpolationDimension([0.0, 0.5, 1.0]; extrapolation = mode)
        )
        @test @inferred(evaluate_scalar(interp, 0.25)) isa Float64
        JET.@test_opt target_modules = (DataInterpolationsND,) evaluate_scalar(interp, 0.25)
        @test isempty(AllocCheck.check_allocs(evaluate_scalar, (typeof(interp), Float64)))
    end
end

@testset "Non-folding batches" begin
    for dim in (
            ConstantInterpolationDimension([0.0, 0.5, 1.0]; t_eval = [0.25, 0.75]),
            LinearInterpolationDimension([0.0, 0.5, 1.0]; t_eval = [0.25, 0.75]),
            BSplineInterpolationDimension([0.0, 0.5, 1.0], 1; t_eval = [0.25, 0.75]),
        )
        interp = NDInterpolation([0.0, 1.0, 2.0], dim)
        out = zeros(2)
        for f in (evaluate_grid!, evaluate_unstructured!)
            @test @inferred(f(out, interp)) === out
            JET.@test_opt target_modules = (DataInterpolationsND,) f(out, interp)
        end
        @test isempty(AllocCheck.check_allocs(evaluate_one!, (typeof(out), typeof(interp))))
    end
end
