using Test, DataInterpolationsND, CUDA, Adapt, KernelAbstractions
# A GPU job without a working CUDA device must fail rather than silently skip.
CUDA.functional(true) || error("The GPU test group requires a functional CUDA device")
CUDA.allowscalar(false)
include("../device_cases.jl")
device_cases(CuArray)

using DataInterpolationsND
using DataInterpolationsND: get_n_basis_functions
using Adapt
using CUDA
using KernelAbstractions
using Random
using Test

evaluate(itp, derivative_orders, t...) = itp(t...; derivative_orders)

# Values plus partial derivatives of order 1, mixed order 2 (order 2 in 1D) and order 3
const DERIVATIVE_ORDERS = (
    ((0,), (1,), (2,), (3,)),
    ((0, 0), (1, 0), (1, 1), (2, 1)),
    ((0, 0, 0), (0, 1, 0), (1, 0, 1), (1, 1, 1)),
)


@testset "$(N_in)D cubic BSpline" for N_in in 1:3
    rng = Xoshiro(N_in)
    bounds = ((0.0, 1.0), (-2.0, 3.0), (1.0, 4.5))[1:N_in]
    dims = map(bounds) do (lo, hi)
        # Non-uniform knots on [lo, hi]
        t = sort!(lo .+ (hi - lo) .* rand(rng, 7))
        t[1], t[end] = lo, hi
        BSplineInterpolationDimension(t, 3)
    end
    itp = NDInterpolation(rand(rng, map(get_n_basis_functions, dims)...), dims)
    # Random points in range, every knot, and one out-of-range point
    ts = map(bounds, dims) do (lo, hi), dim
        vcat(lo .+ (hi - lo) .* rand(rng, 1000), dim.t, hi + (hi - lo) / 10)
    end

    itp_gpu = adapt(CuArray, itp)
    ts_gpu = map(CuArray, ts)
    for derivative_orders in DERIVATIVE_ORDERS[N_in]
        out_gpu = evaluate.(Ref(itp_gpu), Ref(derivative_orders), ts_gpu...)
        out_cpu = evaluate.(Ref(itp), Ref(derivative_orders), ts...)
        # The NVPTX back-end contracts multiply-add pairs into FMA instructions, which
        # the CPU does not, so the results can differ in the last bits.
        @test maximum(abs, Array(out_gpu) - out_cpu) ≤ 64 * eps(maximum(abs, out_cpu))
    end

    @testset "In-place B-spline batches" begin
        f(x, y) = 1.0 + 2.0x - 3.0y + 4.0x * y
        knots = [0.0, 1.0]
        xs = [0.0, 0.25, 0.75]
        ys = [1.0, 0.5, 0.25]
        knots_gpu = CuArray(knots)
        dims = (
            BSplineInterpolationDimension(
                knots_gpu, 1; t_eval = CuArray(xs), max_derivative_order_eval = 1
            ),
            BSplineInterpolationDimension(
                knots_gpu, 1; t_eval = CuArray(ys), max_derivative_order_eval = 1
            ),
        )
        coefficients = [f(x, y) for x in knots, y in knots]
        expected_grid = [f(x, y) for x in xs, y in ys]
        expected_points = f.(xs, ys)

        scalar_itp = NDInterpolation(CuArray(coefficients), dims)
        grid = similar(scalar_itp.u, size(expected_grid))
        points = similar(scalar_itp.u, size(expected_points))
        @test Array(eval_grid!(grid, scalar_itp)) == expected_grid
        @test Array(eval_unstructured!(points, scalar_itp)) == expected_points
        @test all(==(4.0), Array(eval_grid!(grid, scalar_itp; derivative_orders = (1, 1))))
        @test all(
            ==(4.0), Array(eval_unstructured!(points, scalar_itp; derivative_orders = (1, 1)))
        )

        vector_itp = NDInterpolation(CuArray(cat(coefficients, 2 .* coefficients .- 1; dims = 3)), dims)
        vector_grid = similar(vector_itp.u, length(xs), length(ys), 2)
        vector_points = similar(vector_itp.u, length(xs), 2)
        @test Array(eval_grid!(vector_grid, vector_itp)) ==
            cat(expected_grid, 2 .* expected_grid .- 1; dims = 3)
        @test Array(eval_unstructured!(vector_points, vector_itp)) ==
            hcat(expected_points, 2 .* expected_points .- 1)
        @test Array(eval_grid!(vector_grid, vector_itp; derivative_orders = (1, 1))) ==
            cat(fill(4.0, size(expected_grid)), fill(8.0, size(expected_grid)); dims = 3)
        @test Array(eval_unstructured!(vector_points, vector_itp; derivative_orders = (1, 1))) ==
            hcat(fill(4.0, length(xs)), fill(8.0, length(xs)))
    end

    @testset "In-place weighted spline batches" begin
        t_eval = [0.0, 0.25, 0.75, 1.0]
        dim = BSplineInterpolationDimension([0.0, 1.0], 1; t_eval)
        itp = NDInterpolation([2.0, 6.0], dim; cache = NURBSWeights([1.0, 3.0]))
        itp_gpu = adapt(CuArray, itp)
        @test itp_gpu.cache.weights isa CuArray

        out = similar(itp_gpu.u, length(t_eval))
        expected = @. (2.0 + 16.0 * t_eval) / (1.0 + 2.0 * t_eval)
        @test Array(eval_grid!(out, itp_gpu)) ≈ expected
        @test Array(eval_unstructured!(out, itp_gpu)) ≈ expected
    end
end
