# Shared analytic cases for the optional backend. Only modes supported on main
# are used; CPU also exercises the KA hooks explicitly via the backend argument.
function device_batch_cases(to; backend = nothing)
    @testset "Bilinear setup and batches" begin
        t = [0.0, 1.0]
        q = [0.125, 0.5, 0.875]
        f(x, y) = 1 + 2x + 4y + 8x * y
        u = [f(x, y) for x in t, y in t]
        for spline in (false, true)
            dims = ntuple(2) do _
                spline ? BSplineInterpolationDimension(to(t), 1; t_eval = to(q), max_derivative_order_eval = 1) :
                    LinearInterpolationDimension(to(t); t_eval = to(q))
            end
            if backend !== nothing
                for dim in dims
                    if spline
                        dim.knots_all .= NaN
                        DataInterpolationsND.expand_knot_vector!(backend, dim.knots_all, dim.t, dim.multiplicities)
                    end
                    dim.idx_eval .= 0
                    DataInterpolationsND.set_eval_idx!(backend, dim)
                    if spline
                        dim.basis_function_eval .= NaN
                        DataInterpolationsND.set_basis_function_eval!(backend, dim)
                    end
                end
            end
            for dim in dims
                @test Array(dim.idx_eval) == fill(spline ? 2 : 1, 3)
                if spline
                    @test Array(dim.knots_all) == [0, 0, 1, 1]
                    @test Array(dim.basis_function_eval)[:, :, 1] == hcat(1 .- q, q)
                    @test Array(dim.basis_function_eval)[:, :, 2] == repeat([-1.0 1.0], 3)
                end
            end
            for vector_output in (false, true)
                data = vector_output ? cat(u, 2u; dims = 3) : u
                itp = NDInterpolation(to(data), dims)
                for orders in ((0, 0), (1, 0), (1, 1))
                    g(x, y) = orders == (0, 0) ? f(x, y) : orders == (1, 0) ? 2 + 8y : 8.0
                    grid = [g(x, y) for x in q, y in q]
                    points = g.(q, q)
                    expected_grid = vector_output ? cat(grid, 2grid; dims = 3) : grid
                    expected_points = vector_output ? hcat(points, 2points) : points
                    out = to(zeros(size(expected_grid)))
                    @test eval_grid!(out, itp; derivative_orders = orders) === out
                    @test Array(out) == expected_grid
                    out = to(zeros(size(expected_points)))
                    @test eval_unstructured!(out, itp; derivative_orders = orders) === out
                    @test Array(out) == expected_points
                    if backend !== nothing
                        for (mode, expected) in ((Val(true), expected_grid), (Val(false), expected_points))
                            result = fill(NaN, size(expected))
                            @test DataInterpolationsND.evaluate_batch!(backend, result, itp, orders, mode) === result
                            @test result == expected
                        end
                    end
                end
            end
        end
    end
    return @testset "Adapted weighted scalar and vector batches" begin
        q = [0.125, 0.5, 0.875]
        dim = BSplineInterpolationDimension([0.0, 1.0], 1; t_eval = q)
        weights = [1.0, 2.0]
        for data in ([0.0, 1.0], [0.0 0.0; 1.0 2.0])
            host = NDInterpolation(data, dim; cache = NURBSWeights(weights))
            itp = Adapt.adapt(to, host)
            @test itp.cache.weights isa typeof(to(weights))
            expected = 2q ./ (1 .+ q)
            values = ndims(data) == 1 ? expected : hcat(expected, 2expected)
            @test Array(eval_grid(itp)) ≈ values
            @test Array(eval_unstructured(itp)) ≈ values
            if backend !== nothing
                for mode in (Val(true), Val(false))
                    result = fill(NaN, size(values))
                    DataInterpolationsND.evaluate_batch!(backend, result, itp, (0,), mode)
                    @test result ≈ values
                end
            end
        end
    end
end
