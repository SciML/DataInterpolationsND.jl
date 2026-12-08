using LinearAlgebra: I, mul!
using LinearMaps: LinearMap
using NDInterpolations

@testset "Unstructured 2D forward evaluation" begin
    u = [1.0 9.0; 5.0 13.0]
    dims = (
        LinearInterpolationDimension([0.0, 2.0]; t_eval = [1.0, 0.0, 2.0]),
        LinearInterpolationDimension([0.0, 4.0]; t_eval = [1.0, 4.0, 3.0])
    )
    interp = NDInterpolation(u, dims)
    @test eval_unstructured(interp) ≈ [5.0, 9.0, 11.0]
    @test LinearMap(interp, Val(:unstructured)) * vec(u) ≈ [5.0, 9.0, 11.0]
end

@testset "Unstructured 2D B-spline first derivative" begin
    f(x, y) = 1 + 2x + 3y + 4x * y
    x, y = [0.0, 2.0], [0.0, 4.0]
    x_eval, y_eval = [0.25, 1.0, 1.75], [3.0, 1.0, 2.0]
    derivative_orders = (1, 0)
    dims = (
        BSplineInterpolationDimension(x, 1; t_eval = x_eval, max_derivative_order_eval = 1),
        BSplineInterpolationDimension(y, 1; t_eval = y_eval)
    )
    u = f.(x, transpose(y))
    interp = NDInterpolation(u, dims)
    expected = 2 .+ 4 .* y_eval
    @test eval_unstructured(interp; derivative_orders) ≈ expected
    @test LinearMap(interp, Val(:unstructured); derivative_orders) * vec(u) ≈ expected
end

@testset "Point evaluation with a matrix payload" begin
    u = reshape(collect(1.0:8.0), 2, 2, 2)
    interp = NDInterpolation(u, LinearInterpolationDimension([0.0, 2.0]))
    @test size(interp(0.5)) == (2, 2)
    @test interp(0.5) ≈ [1.25 5.25; 3.25 7.25]
end

@testset "Grid adjoint with payload size $(payload_size), empty = $(empty_grid)" for payload_size in (
        (), (2, 2)),
    empty_grid in (false, true)

    x_eval = empty_grid ? Float64[] : [0.5, 1.5]
    x_weights = empty_grid ? zeros(0, 2) : [0.75 0.25; 0.25 0.75]
    y_weights = [0.75 0.25; 0.5 0.5; 0.25 0.75]
    dims = (
        LinearInterpolationDimension([0.0, 2.0]; t_eval = x_eval),
        LinearInterpolationDimension([0.0, 4.0]; t_eval = [1.0, 2.0, 3.0])
    )
    n_components = prod(payload_size; init = 1)
    u = reshape(collect(1.0:(4 * n_components)), 2, 2, payload_size...)
    interp = NDInterpolation(u, dims)
    map = LinearMap(interp, Val(:grid))

    weights = kron(y_weights, x_weights)
    reference = kron(Matrix{Float64}(I, n_components, n_components), weights)
    @test size(map) == size(reference)
    @test map * vec(u) ≈ reference * vec(u)

    rhs = collect(1.0:size(reference, 1))
    expected = transpose(reference) * rhs
    dest = fill(10.0, length(u))
    @test mul!(dest, map', rhs) ≈ expected
    @test mul!(dest, map', rhs) ≈ expected
    fill!(dest, NaN)
    @test mul!(dest, map', rhs) ≈ expected
end

@testset "Vanishing grid derivative with $(ndims(u) - 1) payload dimensions" for u in (
    [1.0, 2.0], reshape(collect(1.0:8.0), 2, 2, 2))
    dim = LinearInterpolationDimension([0.0, 2.0]; t_eval = [0.5, 1.5])
    interp = NDInterpolation(u, dim)
    map = LinearMap(interp, Val(:grid); derivative_orders = (2,))
    expected = zeros(length(u))
    rhs = ones(length(u))
    @test map * vec(u) == expected
    @test map' * rhs == expected
    @test mul!(fill(NaN, length(u)), map', rhs) == expected
end

@testset "Grid adjoint with integer RHS" begin
    dim = LinearInterpolationDimension([0.0, 2.0]; t_eval = [0.5, 1.5])
    interp = NDInterpolation(zeros(2), dim)
    map = LinearMap(interp, Val(:grid))
    rhs = [1, 2]
    expected = [1.25, 1.75]
    @test map' * rhs == expected
    @test mul!(zeros(2), map', rhs) == expected
end

@testset "Grid adjoint preserves large integer weights" begin
    t = Int64(2)^53 + 1
    dim = LinearInterpolationDimension(Int64[0, 1]; t_eval = [t])
    map_grid = LinearMap(NDInterpolation(zeros(Int64, 2), dim), Val(:grid))
    @test mul!(zeros(Int64, 2), map_grid', Int64[1]) == Int64[1 - t, t]
end

@testset "Grid adjoint with $(T) knots and Float64 data" for T in (Float16, Float32)
    dim = LinearInterpolationDimension(T[0, 3]; t_eval = T[1.5])
    map_grid = LinearMap(NDInterpolation([2.0, 4.0], dim), Val(:grid))
    rhs = [1.0]
    @test mul!(zeros(2), map_grid', rhs) == transpose(Matrix(map_grid)) * rhs
end

@testset "Grid adjoint with Float16 weights and integer knots" begin
    dims = ntuple(_ -> LinearInterpolationDimension([0, 256]; t_eval = Float16[128]), 2)
    u = ones(Float16, 2, 2)
    map_grid = LinearMap(NDInterpolation(u, dims), Val(:grid))
    reference = fill(Float16(0.25), 1, 4)
    rhs = ones(Float16, 1)

    @test Matrix{Float16}(map_grid) == reference
    @test map_grid * vec(u) == reference * vec(u) == Float16[1]
    @test map_grid' * rhs == transpose(reference) * rhs
end

@testset "Grid adjoint with a wider RHS type" begin
    dims = map((1.0f20, 1.0f-20, 1.0f-20)) do width
        LinearInterpolationDimension(Float32[0, width]; t_eval = [width / 2])
    end
    u = zeros(Float32, 2, 2, 2)
    interp = NDInterpolation(u, dims)
    map_grid = LinearMap(interp, Val(:grid))
    rhs = [8.0]
    expected = ones(Float32, size(u))

    @test mul!(zeros(Float32, length(u)), map_grid', rhs) ≈ vec(expected)
    eval_grid!(reshape(rhs, 1, 1, 1), interp; adjoint = true)
    @test u ≈ expected
end

@testset "Linear grid map on a subnormal Float32 interval" begin
    width = 1.0f-39
    dim = LinearInterpolationDimension(Float32[0, width]; t_eval = [width / 2])
    u = Float32[2, 4]
    interp = NDInterpolation(u, dim)
    map_grid = LinearMap(interp, Val(:grid))

    @test mul!(zeros(Float32, 2), map_grid', [2.0]) ≈ ones(Float32, 2)
    @test isapprox(mul!(zeros(2), map_grid', Float32[2]), ones(2); rtol = 2e-6)
    @test map_grid' * Float32[2] ≈ ones(Float32, 2)
    # The forward formula overflows when it forms the reciprocal in Float32.
    @test_broken map_grid * u ≈ Float32[3]
end

@testset "Unsupported grid adjoint preserves the destination" begin
    dim = ConstantInterpolationDimension([0.0, 1.0]; t_eval = [0.25])
    u = [2.0, 4.0]
    map_grid = LinearMap(NDInterpolation(u, dim), Val(:grid))
    dest = [3.0, 5.0]
    @test map_grid * u == [2.0]
    @test_throws ErrorException mul!(dest, map_grid', [1.0])
    @test dest == [3.0, 5.0]
end

@testset "Linear endpoints with nearby rational knots" begin
    knot = Int64(2)^53
    knots = Rational{Int64}[knot, knot + 1]
    dim = LinearInterpolationDimension(knots; t_eval = knots)
    u = [2.0, 4.0]
    interp = NDInterpolation(u, dim)
    @test interp(knots[1]) == 2.0
    @test interp(knots[2]) == 4.0
    @test eval_grid(interp) == u
end

@testset "Linear endpoints with large integer payloads" begin
    knots = [0, 1]
    dim = LinearInterpolationDimension(knots; t_eval = knots)
    u = Int64[9007199254740993, typemax(Int64)]
    interp = NDInterpolation(u, dim)
    @test interp(0) === u[1]
    @test interp(1) === u[2]
    @test eval_grid(interp) == u
end

@testset "Linear mixed derivative on disparate interval widths" begin
    x, y = 1.0e-310, 1.0e300
    dims = (
        LinearInterpolationDimension([0.0, x]; t_eval = [x / 2]),
        LinearInterpolationDimension([0.0, y]; t_eval = [y / 2])
    )
    interp = NDInterpolation([0.0 0.0; 0.0 1.0], dims)
    derivative_orders = (1, 1)
    @test interp(x / 2, y / 2; derivative_orders) ≈ 1.0e10
    @test eval_grid(interp; derivative_orders) ≈ fill(1.0e10, 1, 1)
    map_grid = LinearMap(interp, Val(:grid); derivative_orders)
    @test mul!(zeros(4), map_grid', [1.0]) ≈ 1.0e10 .* [1.0, -1.0, -1.0, 1.0]
end
