using Test, DataInterpolationsND, KernelAbstractions, Adapt
include("device_cases.jl")
@test Base.get_extension(DataInterpolationsND, :DataInterpolationsNDKernelAbstractionsExt) !== nothing
device_batch_cases(identity; backend = KernelAbstractions.CPU())

@testset "Large unstructured vector batch" begin
    q = repeat([-0.125, 0.25, 0.75, 1.125], 16384)
    dim = LinearInterpolationDimension([0.0, 1.0]; t_eval = q)
    u = [1.0 5.0; 3.0 15.0]
    itp = NDInterpolation(cat(u, 2u; dims = 3), (dim, dim))
    points = 1 .+ 6q .+ 8q .^ 2
    @test eval_unstructured(itp) ≈ hcat(points, 2points)
    @test eval_unstructured(itp; derivative_orders = (1, 1)) == repeat([8.0 16.0], length(q))
    # A long first axis must retain parallelism when the other axis has one query.
    other = LinearInterpolationDimension([0.0, 1.0]; t_eval = [0.5])
    thin = NDInterpolation(u, (dim, other))
    @test vec(eval_grid(thin)) ≈ 3 .+ 6q
    @test eval_grid(thin; derivative_orders = (1, 1)) == fill(8.0, length(q), 1)

end
