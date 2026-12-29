# The same public setup and evaluation cases run on KA CPU and CUDA. The expected
# values are analytic, rather than copies of another interpolation evaluation.
function device_cases(to)
    @testset "Device spline setup and derivatives" begin
        knots = [0.0, 1.0]
        q = [0.125, 0.375, 0.75]
        # x^3 * y^2 in the tensor Bernstein basis.
        u = zeros(4, 3)
        u[4, 3] = 1
        dims = (
            BSplineInterpolationDimension(to(knots), 3; t_eval = to(q), max_derivative_order_eval = 4),
            BSplineInterpolationDimension(to(knots), 2; t_eval = to(q), max_derivative_order_eval = 3),
        )
        @test Array(dims[1].knots_all) == [0, 0, 0, 0, 1, 1, 1, 1]
        @test Array(dims[1].idx_eval) == fill(4, 3)
        @test vec(sum(Array(dims[1].basis_function_eval)[:, :, 1]; dims = 2)) ≈ ones(3)
        for vector_output in (false, true)
            data = vector_output ? cat(u, 2u; dims = 3) : u
            itp = NDInterpolation(to(data), dims)
            for orders in ((0, 0), (1, 0), (3, 0), (0, 2), (1, 1), (3, 2), (4, 0), (0, 3))
                a, b = orders
                f(x, y) = a > 3 || b > 2 ? 0.0 :
                    factorial(3) / factorial(3 - a) * x^(3 - a) *
                    factorial(2) / factorial(2 - b) * y^(2 - b)
                grid = [f(x, y) for x in q, y in q]
                points = [f(x, y) for (x, y) in zip(q, q)]
                expected_grid = vector_output ? cat(grid, 2grid; dims = 3) : grid
                expected_points = vector_output ? hcat(points, 2points) : points
                out = to(zeros(size(expected_grid)))
                @test eval_grid!(out, itp; derivative_orders = orders) === out
                @test Array(out) ≈ expected_grid
                out = to(zeros(size(expected_points)))
                @test eval_unstructured!(out, itp; derivative_orders = orders) === out
                @test Array(out) ≈ expected_points
            end
        end
    end
    @testset "Half precision derivative batches" begin
        for (knots, degree, data, q, expected) in (
                (
                    Float16[0, 1 / 128], 2, Float16[0, 512, 0],
                    Float16[1 / 256, 63 / 16384, 1 / 64], Float16[0, 2048, 0],
                ),
                (
                    Float16[-65504, 65504], 1, Float16[-1, 1],
                    Float16[0], Float16[2 / 131008],
                ),
                (
                    Float16[0, 1024], 1, Float16[49152, -49152],
                    Float16[512, 2048], Float16[-96, 0],
                ),
            )
            d = BSplineInterpolationDimension(
                to(knots), degree; t_eval = to(q),
                max_derivative_order_eval = 1, extrapolation = ExtrapolationType.Constant
            )
            for vector_output in (false, true)
                u = vector_output ? hcat(data, data) : data
                result = vector_output ? hcat(expected, expected) : expected
                a = NDInterpolation(to(u), d)
                @test Array(eval_grid(a; derivative_orders = (1,))) == result
                @test Array(eval_unstructured(a; derivative_orders = (1,))) == result
            end
        end
    end
    @testset "Large Float32 derivative batches" begin
        for (degrees, orders, h) in (
                ((1,), (1,), 1.0f38),
                ((2,), (2,), 1.0f19),
                ((1, 1), (1, 1), 1.0f19),
            )
            dims = map(degrees) do p
                BSplineInterpolationDimension(
                    to(Float32[0, h]), p; t_eval = to(Float32[0.5]),
                    max_derivative_order_eval = p
                )
            end
            data = [3.0f38 * (-1)^sum(Tuple(I) .- 1) for I in CartesianIndices(degrees .+ 1)]
            expected = Float32(
                BigFloat(data[begin]) * prod(
                    factorial(big(p)) * (-2 / BigFloat(h))^p for p in degrees
                )
            )
            for u in (data, reshape(data, size(data)..., 1))
                a = NDInterpolation(to(u), dims)
                for result in (eval_grid(a; derivative_orders = orders), eval_unstructured(a; derivative_orders = orders))
                    value = only(Array(result))
                    @test value isa Float32
                    @test isfinite(value)
                    @test value ≈ expected rtol = 4eps(Float32)
                end
            end
        end
    end
    @testset "Cached Float32 derivative grids" begin
        d = BSplineInterpolationDimension(to(Float32[0, 1]), 3; t_eval = to(fill(0.5f0, 8)), max_derivative_order_eval = 1)
        u = Float32[i * j for i in 0:3, j in 0:3]
        for vector in (false, true)
            data = vector ? cat(u, 2u; dims = 3) : u
            a = NDInterpolation(to(data), (d, d))
            expected = vector ? cat(fill(9.0f0, 8, 8), fill(18.0f0, 8, 8); dims = 3) : fill(9.0f0, 8, 8)
            @test Array(eval_grid(a; derivative_orders = (1, 1))) == expected
        end
    end
    @testset "Tiled mixed derivatives" begin
        dims = ntuple(
            _ -> BSplineInterpolationDimension(
                to([0.0, 1.0]), 3;
                t_eval = to([0.5]), max_derivative_order_eval = 1
            ), 6
        )
        u = zeros(ntuple(_ -> 4, 6)); u[end] = 1
        a = NDInterpolation(to(u), dims)
        expected = 9 * 0.5^16
        @test only(Array(eval_grid(a; derivative_orders = (1, 1, 0, 0, 0, 0)))) == expected
        @test only(Array(eval_unstructured(a; derivative_orders = (1, 1, 0, 0, 0, 0)))) == expected
    end
    return @testset "Device bilinear and vector batches" begin
        t = [0.0, 1.0]
        q = [0.25, 0.5, 0.75]
        f(x, y) = 1 + 2x + 4y + 8x * y
        u = [f(x, y) for x in t, y in t]
        for constructor in (LinearInterpolationDimension, t -> BSplineInterpolationDimension(t, 1; t_eval = to(q), max_derivative_order_eval = 1))
            dims = constructor === LinearInterpolationDimension ?
                ntuple(_ -> constructor(to(t); t_eval = to(q)), 2) :
                ntuple(_ -> constructor(to(t)), 2)
            for data in (u, cat(u, 2u; dims = 3))
                itp = NDInterpolation(to(data), dims)
                grid = [f(x, y) for x in q, y in q]
                points = f.(q, q)
                @test Array(eval_grid(itp)) ≈ (ndims(data) == 2 ? grid : cat(grid, 2grid; dims = 3))
                @test Array(eval_unstructured(itp)) ≈ (ndims(data) == 2 ? points : hcat(points, 2points))
                mixed = Array(eval_grid(itp; derivative_orders = (1, 1)))
                @test mixed ≈ (ndims(data) == 2 ? fill(8.0, 3, 3) : cat(fill(8.0, 3, 3), fill(16.0, 3, 3); dims = 3))
            end
        end
    end
end
