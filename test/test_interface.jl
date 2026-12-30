using DataInterpolationsND
using Adapt
using ForwardDiff
using Test

struct CopyVectorAdapter end

Adapt.adapt_storage(::Type{CopyVectorAdapter}, values::Vector) = copy(values)

@testset "Adapt integration" begin
    interp_dim = LinearInterpolationDimension([0.0, 1.0])
    interp = NDInterpolation([0.0, 1.0], interp_dim)
    adapted = Adapt.adapt(CopyVectorAdapter, interp)

    @test adapted isa NDInterpolation
    @test adapted.u == interp.u
    @test adapted.u !== interp.u
    @test adapted.interp_dims[1].t == interp.interp_dims[1].t
    @test adapted.interp_dims[1].t !== interp.interp_dims[1].t
end

# Interface tests to verify the package properly adheres to Julia's standard interfaces
# and SciML's array/number interfaces. Uses BigFloat to test numeric type genericity.

@testset "BigFloat Support" begin
    @testset "LinearInterpolationDimension" begin
        t = BigFloat[1.0, 2.0, 3.0, 4.0]
        t_eval = BigFloat[1.5, 2.5]

        itp_dim = LinearInterpolationDimension(t)
        @test eltype(itp_dim.t) == BigFloat

        itp_dim_eval = LinearInterpolationDimension(t; t_eval = t_eval)
        @test eltype(itp_dim_eval.t_eval) == BigFloat
    end

    @testset "ConstantInterpolationDimension" begin
        t = BigFloat[1.0, 2.0, 3.0, 4.0]
        t_eval = BigFloat[1.5, 2.5]

        itp_dim = ConstantInterpolationDimension(t)
        @test eltype(itp_dim.t) == BigFloat

        itp_dim_eval = ConstantInterpolationDimension(t; t_eval = t_eval)
        @test eltype(itp_dim_eval.t_eval) == BigFloat
    end

    @testset "BSplineInterpolationDimension" begin
        t = BigFloat[1.0, 2.0, 3.0, 4.0, 5.0]
        t_eval = BigFloat[1.5, 2.5, 3.5, 4.5]

        itp_dim = BSplineInterpolationDimension(t, 2)
        @test eltype(itp_dim.t) == BigFloat
        @test eltype(itp_dim.knots_all) == BigFloat

        itp_dim_eval = BSplineInterpolationDimension(
            t, 2; t_eval = t_eval, max_derivative_order_eval = 1
        )
        @test eltype(itp_dim_eval.t_eval) == BigFloat
        @test eltype(itp_dim_eval.basis_function_eval) <: BigFloat
    end

    @testset "NDInterpolation with Linear" begin
        t1 = BigFloat[1.0, 2.0, 3.0, 4.0]
        t2 = BigFloat[1.0, 2.0, 3.0, 4.0]
        u = rand(BigFloat, 4, 4)

        itp_dims = (
            LinearInterpolationDimension(t1),
            LinearInterpolationDimension(t2),
        )
        itp = NDInterpolation(u, itp_dims)

        # Single point evaluation
        result = itp((BigFloat(1.5), BigFloat(2.5)))
        @test result isa BigFloat

        # Evaluation with Float64 points (type promotion)
        result_promoted = itp((1.5, 2.5))
        @test result_promoted isa BigFloat
    end

    @testset "NDInterpolation with Constant" begin
        t1 = BigFloat[1.0, 2.0, 3.0, 4.0]
        t2 = BigFloat[1.0, 2.0, 3.0, 4.0]
        u = rand(BigFloat, 4, 4)

        itp_dims = (
            ConstantInterpolationDimension(t1),
            ConstantInterpolationDimension(t2),
        )
        itp = NDInterpolation(u, itp_dims)

        result = itp((BigFloat(1.5), BigFloat(2.5)))
        @test result isa BigFloat
    end

    @testset "NDInterpolation with BSpline" begin
        t = BigFloat[1.0, 2.0, 3.0, 4.0, 5.0]
        itp_dim = BSplineInterpolationDimension(t, 2)
        n_basis = DataInterpolationsND.get_n_basis_functions(itp_dim)
        u = rand(BigFloat, n_basis, n_basis)

        itp_dims = (
            BSplineInterpolationDimension(t, 2),
            BSplineInterpolationDimension(t, 2),
        )
        itp = NDInterpolation(u, itp_dims)

        result = itp((BigFloat(2.5), BigFloat(3.5)))
        @test result isa BigFloat
    end

    @testset "NURBS with BigFloat" begin
        t = BigFloat[0.0, 1.0, 2.0, 3.0]
        itp_dim = BSplineInterpolationDimension(t, 1)
        n_basis = DataInterpolationsND.get_n_basis_functions(itp_dim)
        u = rand(BigFloat, n_basis)
        weights = ones(BigFloat, n_basis)
        cache = NURBSWeights(weights)

        itp = NDInterpolation(u, itp_dim; cache)
        result = itp((BigFloat(0.5),))
        @test result isa BigFloat
    end

    @testset "Multi-point evaluation with BigFloat" begin
        t1 = BigFloat[1.0, 2.0, 3.0, 4.0]
        t2 = BigFloat[1.0, 2.0, 3.0, 4.0]
        t1_eval = BigFloat[1.5, 2.5]
        t2_eval = BigFloat[1.5, 2.5]
        u = rand(BigFloat, 4, 4)

        itp_dims = (
            LinearInterpolationDimension(t1; t_eval = t1_eval),
            LinearInterpolationDimension(t2; t_eval = t2_eval),
        )
        itp = NDInterpolation(u, itp_dims)

        result = eval_grid(itp)
        @test eltype(result) == BigFloat
        @test size(result) == (2, 2)
    end

    @testset "Multi-output with BigFloat" begin
        t1 = BigFloat[1.0, 2.0, 3.0, 4.0]
        t2 = BigFloat[1.0, 2.0, 3.0, 4.0]
        u = rand(BigFloat, 4, 4, 3)  # 3D output

        itp_dims = (
            LinearInterpolationDimension(t1),
            LinearInterpolationDimension(t2),
        )
        itp = NDInterpolation(u, itp_dims)

        result = itp((BigFloat(1.5), BigFloat(2.5)))
        @test eltype(result) == BigFloat
        @test size(result) == (3,)
    end
end

@testset "Float32 Support" begin
    @testset "NDInterpolation with Linear" begin
        t1 = Float32[1.0, 2.0, 3.0, 4.0]
        t2 = Float32[1.0, 2.0, 3.0, 4.0]
        u = rand(Float32, 4, 4)

        itp_dims = (
            LinearInterpolationDimension(t1),
            LinearInterpolationDimension(t2),
        )
        itp = NDInterpolation(u, itp_dims)

        # Single point evaluation with Float32
        result = itp((Float32(1.5), Float32(2.5)))
        @test result isa Float32

        # Evaluation with Float64 points (type promotion)
        result_promoted = itp((1.5, 2.5))
        @test result_promoted isa Float64
    end

    @testset "Multi-point evaluation with Float32" begin
        t1 = Float32[1.0, 2.0, 3.0, 4.0]
        t2 = Float32[1.0, 2.0, 3.0, 4.0]
        t1_eval = Float32[1.5, 2.5]
        t2_eval = Float32[1.5, 2.5]
        u = rand(Float32, 4, 4)

        itp_dims = (
            LinearInterpolationDimension(t1; t_eval = t1_eval),
            LinearInterpolationDimension(t2; t_eval = t2_eval),
        )
        itp = NDInterpolation(u, itp_dims)

        result = eval_grid(itp)
        @test eltype(result) == Float32
    end
end

@testset "Type Promotion" begin
    @testset "Mixed precision t and u" begin
        t1 = Float32[1.0, 2.0, 3.0, 4.0]
        t2 = Float32[1.0, 2.0, 3.0, 4.0]
        u = rand(Float64, 4, 4)  # Float64 u with Float32 t

        itp_dims = (
            LinearInterpolationDimension(t1),
            LinearInterpolationDimension(t2),
        )
        itp = NDInterpolation(u, itp_dims)

        result = itp((Float32(1.5), Float32(2.5)))
        @test result isa Float64  # Promoted to Float64 due to u
    end
end

@testset "Batch output type promotion" begin
    @testset "$evaluate" for evaluate in (eval_grid, eval_unstructured)
        @testset "Linear with Float32 coordinates" begin
            dim = LinearInterpolationDimension(Float32[0, 2]; t_eval = Float32[1])
            scalar_itp = NDInterpolation([0, 1], dim)
            vector_itp = NDInterpolation([0 1; 1 2], dim)
            scalar_result = @inferred evaluate(scalar_itp)
            @test scalar_result isa Vector{Float32}
            @test scalar_result == Float32[0.5]
            result = @inferred evaluate(vector_itp)
            @test result isa Matrix{Float32}
            @test result == Float32[0.5 1.5]
        end

        @testset "Linear with integer coordinates" begin
            dim = LinearInterpolationDimension([0, 4]; t_eval = [1])
            itp = NDInterpolation([0, 2], dim)
            @test evaluate(itp) == [0.5]
            @test evaluate(itp; derivative_orders = (1,)) == [0.5]
        end

        @testset "B-spline with integer coordinates" begin
            dim = BSplineInterpolationDimension([0, 4], 1; t_eval = [1])
            itp = NDInterpolation([0, 2], dim)
            @test evaluate(itp) == [0.5]
        end

        @testset "NURBS with wider weights" begin
            dim = BSplineInterpolationDimension(Float32[0, 2], 1; t_eval = Float32[1])
            itp = NDInterpolation([0 1; 2 3], dim; cache = NURBSWeights([1.0, 3.0]))
            result = @inferred evaluate(itp)
            @test result isa Matrix{Float64}
            @test result == [1.5 2.5]
        end

        @testset "Constant interpolation" begin
            dim = ConstantInterpolationDimension([0, 2]; t_eval = Float32[1])
            itp = NDInterpolation([1, 2], dim)
            result = @inferred evaluate(itp)
            @test result isa Vector{Int}
            @test result == [1]
        end
    end
end

@testset "Linear exact integer and abstract coordinates" begin
    n = Int64(1_700_000_000_000_000_001)
    itp = NDInterpolation([n, n + 1], LinearInterpolationDimension([0, 1]; t_eval = [0]))
    @test itp(0) == n
    @test itp(0; derivative_orders = (1,)) == 1
    for evaluate in (eval_grid, eval_unstructured)
        @test evaluate(itp) == [n]
        @test evaluate(itp; derivative_orders = (1,)) == [1]
    end
    out = zeros(Int64, 1)
    @test eval_grid!(out, itp) == [n]
    singleton = NDInterpolation([n], LinearInterpolationDimension([0]; t_eval = [0]))
    @test singleton(0) == n
    @test eval_grid(singleton) == [n]
    union_knots = NDInterpolation([0, 2], LinearInterpolationDimension(Union{Int32, Int64}[0, 4]))
    @test union_knots(1) == 0.5

    for knots in (Real[0.0, 4.0], Float64[0.0, 4.0])
        for points in ([1.0], Real[1.0])
            affine = NDInterpolation([0.0, 2.0], LinearInterpolationDimension(knots; t_eval = points))
            @test affine(1.0) == 0.5
            @test ForwardDiff.derivative(affine, 1.0) == 0.5
            for evaluate in (eval_grid, eval_unstructured)
                result = evaluate(affine)
                @test result == [0.5]
                @test eltype(result) === Float64
            end
        end
    end
end

@testset "Linear interpolation numeric edge cases" begin
    A = Int32(100_003)
    S = Int32(100_000)
    itp32 = NDInterpolation(
        Int32[A, A + S], LinearInterpolationDimension(Int32[0, S]; t_eval = Int32[1])
    )
    @test itp32(Int32(1)) == 100_004
    @test eval_grid(itp32) == [100_004]
    @test eval_unstructured(itp32) == [100_004]

    dim = LinearInterpolationDimension([0.0, 65536.0]; t_eval = [32768.0])
    itp16 = NDInterpolation(Float16[0 0; 1 2], dim)
    @test itp16(zeros(Float16, 2), 32768.0) == Float16[0.5, 1.0]
    @test eval_grid!(zeros(Float16, 1, 2), itp16) == Float16[0.5 1.0]
    @test eval_unstructured!(zeros(Float16, 1, 2), itp16) == Float16[0.5 1.0]

    rational_dim = LinearInterpolationDimension([0 // 1, 1 // 2]; t_eval = [1 // 4])
    rational_itp = NDInterpolation([0 0; 2 4], rational_dim)
    @test rational_itp(zeros(Int, 2), 1 // 4) == [1, 2]
    @test eval_grid!(zeros(Int, 1, 2), rational_itp) == [1 2]
    @test eval_unstructured!(zeros(Int, 1, 2), rational_itp) == [1 2]

    n = big(1_700_000_000_000_000_001)
    big_itp = NDInterpolation([n, n + 1], LinearInterpolationDimension([0, 11]; t_eval = [1]))
    @test big_itp(1) == n + 1 // 11
    @test eval_grid(big_itp) == [n + 1 // 11]
    @test eval_unstructured(big_itp) == [n + 1 // 11]
end

@testset "eval_unstructured Multi-Dimensional BSpline" begin
    # Test eval_unstructured for multi-dimensional BSpline interpolation
    # This is a regression test for proper multi_point_index handling
    @testset "BSpline 2D eval_unstructured" begin
        t1 = [-3.14, 1.0, 3.0, 7.6, 12.8]
        t2 = [-2.71, 1.41, 12.76, 50.2, 120.0]
        t1_eval = t1[1:(end - 1)] + diff(t1) / 2
        t2_eval = t2[1:(end - 1)] + diff(t2) / 2

        u_bspline = fill(2.0, 6, 7)
        itp_bspline = NDInterpolation(
            u_bspline,
            (
                BSplineInterpolationDimension(
                    t1, 2; t_eval = t1_eval,
                    max_derivative_order_eval = 1
                ),
                BSplineInterpolationDimension(
                    t2, 3; t_eval = t2_eval,
                    max_derivative_order_eval = 1
                ),
            )
        )

        result = eval_unstructured(itp_bspline)
        @test size(result) == (4,)
        # For constant data, result should be approximately constant
        @test all(x -> isapprox(x, 2.0; atol = 1.0e-10), result)

        # Test with derivatives
        result_deriv = eval_unstructured(itp_bspline; derivative_orders = (1, 0))
        @test size(result_deriv) == (4,)
    end

    @testset "BSpline eval_unstructured with BigFloat" begin
        t = BigFloat[1.0, 2.0, 3.0, 4.0, 5.0]
        t_eval = BigFloat[1.5, 2.5, 3.5, 4.5]
        itp_dim = BSplineInterpolationDimension(t, 2; t_eval = t_eval)
        n_basis = DataInterpolationsND.get_n_basis_functions(itp_dim)
        u = fill(BigFloat(3.0), n_basis, n_basis)

        itp_dims = (
            BSplineInterpolationDimension(t, 2; t_eval = t_eval),
            BSplineInterpolationDimension(t, 2; t_eval = t_eval),
        )
        itp = NDInterpolation(u, itp_dims)

        result = eval_unstructured(itp)
        @test eltype(result) == BigFloat
        @test size(result) == (4,)
        @test all(x -> isapprox(x, BigFloat(3.0); atol = BigFloat(1.0e-10)), result)
    end

    @testset "NURBS eval_unstructured" begin
        t_nurbs = collect(0:(π / 2):(2π))
        t_eval_nurbs = collect(range(0, 2π, length = 100))
        multiplicities = [3, 2, 2, 2, 3]
        u_nurbs = Float64[1 0; 1 1; 0 1; -1 1; -1 0; -1 -1; 0 -1; 1 -1; 1 0]
        weights = ones(9)
        weights[2:2:end] ./= sqrt(2)
        itp_nurbs = NDInterpolation(
            u_nurbs,
            (
                BSplineInterpolationDimension(
                    t_nurbs, 2;
                    multiplicities = multiplicities, t_eval = t_eval_nurbs
                ),
            );
            cache = NURBSWeights(weights)
        )

        result = eval_unstructured(itp_nurbs)
        @test size(result) == (100, 2)
        # Points should be on unit circle
        @test all(row -> isapprox(row[1]^2 + row[2]^2, 1.0; atol = 1.0e-10), eachrow(result))
    end
end
