using AllocCheck

evaluate_scalar(interp, x) = interp(x)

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
