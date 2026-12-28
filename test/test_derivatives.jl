using DataInterpolationsND
using ForwardDiff
using Random

@testset "Abstract B-spline knot storage" begin
    for K in (Real, Number), T in (Float64, BigFloat)
        h = T === BigFloat ? one(T) + T(2)^-80 : one(T)
        q = T(0.5)
        dim = BSplineInterpolationDimension(
            K[zero(T), h], 1; t_eval = [q], max_derivative_order_eval = 2
        )
        for data in (T[0, 1], reshape(T[0, 1], 2, 1))
            a = NDInterpolation(data, dim)
            for order in (1, 2)
                expected = order == 1 ? inv(h) : zero(T)
                for value in (
                        only(a(q; derivative_orders = (order,))),
                        only(eval_grid(a; derivative_orders = (order,))),
                        only(eval_unstructured(a; derivative_orders = (order,))),
                    )
                    @test value isa T
                    @test value ≈ expected rtol = 4eps(T) atol = zero(T)
                end
            end
        end
    end
end

@testset "Abstract BigFloat knots with machine precision results" begin
    for K in (Real, Number), Q in (Float32, Float64)
        h = big(1) + big(2)^-80
        d = BSplineInterpolationDimension(
            K[big(0), h], 1; t_eval = Q[0.5], max_derivative_order_eval = 2
        )
        a = NDInterpolation([0.0, 1.0], d)
        for order in (1, 2)
            expected = order == 1 ? 1.0 : 0.0
            @test a(Q(0.5); derivative_orders = (order,)) === expected
            @test only(eval_grid(a; derivative_orders = (order,))) === expected
            @test only(eval_unstructured(a; derivative_orders = (order,))) === expected
        end
    end
end

@testset "Abstract knots in streamed derivatives" begin
    for K in (Real, Number), T in (Float64, BigFloat)
        h = T === BigFloat ? one(T) + T(2)^-80 : one(T)
        q = ntuple(_ -> T(0.5), 6)
        dim = BSplineInterpolationDimension(
            K[zero(T), h], 3; t_eval = [q[1]], max_derivative_order_eval = 1
        )
        # The 4^6 local block exceeds the workspace cap. These Bernstein
        # coefficients represent 3x_6/h, independently of the other axes.
        u = [T(I[6] - 1) for I in CartesianIndices(ntuple(_ -> 4, 6))]
        a = NDInterpolation(u, ntuple(_ -> dim, 6))
        orders = (0, 0, 0, 0, 0, 1)
        for value in (
                a(q; derivative_orders = orders),
                only(eval_grid(a; derivative_orders = orders)),
                only(eval_unstructured(a; derivative_orders = orders)),
            )
            @test value isa T
            @test value ≈ 3 / h rtol = 1024eps(T)
        end
    end
end

function test_deriv_10(itp, t)
    return @test itp(t; derivative_orders = (1, 0)) ≈
        ForwardDiff.derivative(t₁ -> itp(t₁, t[2]), t[1])
end

function test_deriv_01(itp, t)
    return @test itp(t; derivative_orders = (0, 1)) ≈
        ForwardDiff.derivative(t₂ -> itp(t[1], t₂), t[2])
end

function test_deriv_11(itp, t)
    return @test itp(t; derivative_orders = (1, 1)) ≈
        ForwardDiff.derivative(
        t₂ -> ForwardDiff.derivative(
            t₁ -> itp(t₁, t₂), t[1]
        ),
        t[2]
    )
end

function test_derivatives(itp::NDInterpolation{2})
    t1 = itp.interp_dims[1].t
    t2 = itp.interp_dims[2].t

    # Derivatives in data points
    for t in Iterators.product(t1, t2)
        test_deriv_10(itp, t)
        test_deriv_01(itp, t)
        test_deriv_11(itp, t)
    end

    # Derivatives between data points
    for t in Iterators.product(
            t1[1:(end - 1)] + diff(t1) / 2, t2[1:(end - 1)] + diff(t2) / 2
        )
        test_deriv_10(itp, t)
        test_deriv_01(itp, t)
        test_deriv_11(itp, t)
    end
    return
end

@testset "Linear Interpolation" begin
    Random.seed!(1)
    t1 = [1.0, 2.0, 3.5, 4.0, 10.0]
    t2 = [-1.5, 0.0, 2.5, 7.8, 12.9]
    u = rand(5, 5)
    itp_dims = (
        LinearInterpolationDimension(t1),
        LinearInterpolationDimension(t2),
    )
    itp = NDInterpolation(u, itp_dims)
    test_derivatives(itp)

    for t in Iterators.product(t1, t2)
        idx = DataInterpolationsND.get_idx(itp.interp_dims, t)
        @test idx ==
            DataInterpolationsND.get_idx(itp.interp_dims, (ForwardDiff.Dual(t[1], 1.0), t[2]))
        @test idx ==
            DataInterpolationsND.get_idx(itp.interp_dims, (t[1], ForwardDiff.Dual(t[2], 1.0)))
        @test idx == DataInterpolationsND.get_idx(
            itp.interp_dims, (ForwardDiff.Dual(t[1], -1.0), t[2])
        )
    end
end

@testset "BSpline interpolation" begin
    Random.seed!(1)
    t1 = [1.0, 2.0, 3.5, 4.0, 10.0]
    t2 = [-1.5, 0.0, 2.5, 7.8, 12.9]
    u = rand(6, 6)
    itp_dims = (
        BSplineInterpolationDimension(t1, 2),
        BSplineInterpolationDimension(t2, 2),
    )
    itp = NDInterpolation(u, itp_dims)
    test_derivatives(itp)

    u = rand(9, 9)
    itp_dims = (
        BSplineInterpolationDimension(t1, 5),
        BSplineInterpolationDimension(t2, 5),
    )
    itp = NDInterpolation(u, itp_dims)
    test_derivatives(itp)
end

@testset "BSpline higher order and mixed derivatives" begin
    # Repeated interior knots in the first dimension, extrapolation in the second
    t1 = [0.0, 0.7, 1.1, 2.0, 2.4, 3.5]
    multiplicities = [4, 1, 2, 3, 1, 4]
    t2 = [-1.0, 0.0, 0.3, 1.5, 2.0]
    t1_eval = [0.35, 0.9, 1.3, 2.2, 3.1]
    t2_eval = [-1.4, -0.6, 0.1, 1.7, 2.3]
    Random.seed!(2)
    u = rand(sum(multiplicities) - 4, length(t2) + 1, 2)
    nested_derivative(f, k) = iszero(k) ? f : nested_derivative(x -> ForwardDiff.derivative(f, x), k - 1)

    for extrapolation in (ExtrapolationType.Extension, ExtrapolationType.Linear)
        dims = (
            BSplineInterpolationDimension(
                t1, 3; multiplicities, t_eval = t1_eval, max_derivative_order_eval = 4
            ),
            BSplineInterpolationDimension(
                t2, 2; t_eval = t2_eval, max_derivative_order_eval = 2, extrapolation
            ),
        )
        itp = NDInterpolation(u[:, :, 1], dims)
        itp_vec = NDInterpolation(u, dims)
        for orders in ((3, 0), (4, 0), (0, 2), (1, 1), (2, 1))
            vals = [itp(a, b; derivative_orders = orders) for a in t1_eval, b in t2_eval]
            refs = [
                nested_derivative(s -> nested_derivative(r -> itp(r, s), orders[1])(a), orders[2])(b)
                    for a in t1_eval, b in t2_eval
            ]
            @test vals ≈ refs rtol = 1.0e-10
            @test eval_grid(itp; derivative_orders = orders) ≈ vals
            @test eval_unstructured(itp; derivative_orders = orders) ≈ [vals[i, i] for i in 1:5]
            @test eval_grid(itp_vec; derivative_orders = orders)[:, :, 1] ≈ vals
        end
    end

    # The basis function vectors used for plotting give the basis function derivatives
    dim = BSplineInterpolationDimension(
        t1, 3; multiplicities, t_eval = t1_eval, max_derivative_order_eval = 2
    )
    for i in 1:size(u, 1)
        itp = NDInterpolation([j == i ? 1.0 : 0.0 for j in 1:size(u, 1)], dim)
        @test DataInterpolationsND.BasisFunctionVector(dim, i, 2) ≈
            [itp(x; derivative_orders = (2,)) for x in t1_eval] atol = 1.0e-12
    end
end

@testset "BSpline derivative accuracy" begin
    # Derivatives are evaluated by differencing the control points (de Boor), so the rounding
    # error is relative to the size of the derivative rather than to |u| / hᵏ, which would be
    # hundreds to thousands of times eps * scale here because of the offset in the data.
    function max_scaled_error(derivative_orders::NTuple{N}; n = 12) where {N}
        ts = ntuple(d -> [i + 0.3 * sin(2.7 * i + d) for i in 0.0:(n - 1)] ./ n, N)
        u = [100 + prod(d -> sin(2 + 3d * I[d] / (n + 2)), 1:N) for I in CartesianIndices(ntuple(_ -> n + 2, N))]
        itp = NDInterpolation(u, map(t -> BSplineInterpolationDimension(t, 3), ts))
        itp_big = NDInterpolation(big.(u), map(t -> BSplineInterpolationDimension(big.(t), 3), ts))
        xs = Iterators.product(ntuple(d -> range(ts[d][1], ts[d][end]; length = 7)[2:(end - 1)] .+ 0.01, N)...)
        errs = [itp(x; derivative_orders) - itp_big(big.(x); derivative_orders) for x in xs]
        scale = maximum(x -> abs(itp_big(big.(x); derivative_orders)), xs)
        return Float64(maximum(abs, errs) / (eps() * scale))
    end

    for derivative_orders in ((2,), (3,), (1, 1), (0, 3), (1, 1, 1))
        @test max_scaled_error(derivative_orders) < 50
    end
end

@testset "BSpline derivatives of integer and Float32 control points" begin
    # The control points are differenced in the output type, so they must not wrap around or overflow
    t = [0.0, 0.3, 0.5, 0.8, 1.0]
    dims = (BSplineInterpolationDimension(t, 3), BSplineInterpolationDimension(t, 2))
    u_uint8 = UInt8[(i + j) % 2 == 0 ? 255 : 3 * i + j for i in 1:7, j in 1:6]
    u_float32 = Float32[(-1)^(i + j) * 3.0f38 for i in 1:7, j in 1:6]
    for u in (u_uint8, u_float32)
        itp = NDInterpolation(u, dims)
        itp_ref = NDInterpolation(Float64.(u), dims)
        for orders in ((1, 0), (2, 1), (3, 2))
            @test itp(0.4, 0.6; derivative_orders = orders) ≈
                itp_ref(0.4, 0.6; derivative_orders = orders)
        end
    end
end

@testset "Promoted differences and high order" begin
    for u in (UInt8[10, 0], Int8[100, -100], UInt64[10, 0], Float32[3.0e38, -3.0e38])
        knots = eltype(u) == Float32 ? [0.0, 1.0e38] : [0.0, 1.0]
        dim = BSplineInterpolationDimension(knots, 1; t_eval = [knots[2] / 2], max_derivative_order_eval = 1)
        itp = NDInterpolation(u, dim)
        expected = (Float64(u[2]) - Float64(u[1])) / knots[2]
        @test itp(knots[2] / 2; derivative_orders = (1,)) ≈ expected
        out = zeros(1)
        @test only(eval_grid!(out, itp; derivative_orders = (1,))) ≈ expected
    end
    # x^20 has only its last Bernstein coefficient nonzero. This exercises
    # differencing beyond the small orders used by the numerical accuracy tests.
    itp = NDInterpolation([zeros(20); 1.0], BSplineInterpolationDimension([0.0, 1.0], 20))
    @test itp(0.5; derivative_orders = (20,)) ≈ Float64(factorial(big(20)))
end

@testset "Derivative arithmetic and storage types" begin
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
            knots, degree; t_eval = q,
            max_derivative_order_eval = 1, extrapolation = ExtrapolationType.Constant
        )
        a = NDInterpolation(data, d)
        for (x, y) in zip(q, expected)
            @test a(x; derivative_orders = (1,)) === y
        end
        @test eval_grid(a; derivative_orders = (1,)) == expected
        @test eval_unstructured(a; derivative_orders = (1,)) == expected
    end
    d = BSplineInterpolationDimension(
        [0.0, 1.0], 2;
        t_eval = [0.5], max_derivative_order_eval = 1
    )
    for data in (Any[1, 2, 3], Real[1, 2.0, 3])
        a = NDInterpolation(reshape(data, 3, 1), d)
        out = zeros(1)
        a(out, 0.5; derivative_orders = (1,))
        @test out == [2.0]
        @test eval_grid!(zeros(1, 1), a; derivative_orders = (1,)) == fill(2.0, 1, 1)
        @test eval_unstructured!(zeros(1, 1), a; derivative_orders = (1,)) == fill(2.0, 1, 1)
    end
    a = NDInterpolation([0.0, 1.0], BSplineInterpolationDimension([0.0, 1.0], 1))
    @test a(0.5; derivative_orders = (big(2)^64,)) == 0
end

@testset "4D cubic tensor partial" begin
    q = [0.2, 0.5, 0.8]
    dims = ntuple(
        _ -> BSplineInterpolationDimension(
            [0.0, 1.0], 3;
            t_eval = q, max_derivative_order_eval = 1
        ), 4
    )
    # Bernstein coefficients of x^3 y^3 z^3 w^3.
    u = zeros(4, 4, 4, 4)
    u[4, 4, 4, 4] = 1
    a = NDInterpolation(u, dims)
    f(x, y, z, w) = 3x^2 * y^3 * z^3 * w^3
    @test a((0.2, 0.4, 0.6, 0.8); derivative_orders = (1, 0, 0, 0)) ≈ f(0.2, 0.4, 0.6, 0.8)
    @test eval_grid(a; derivative_orders = (1, 0, 0, 0)) ≈
        [f(x, y, z, w) for x in q, y in q, z in q, w in q]
    @test eval_unstructured(a; derivative_orders = (1, 0, 0, 0)) ≈ f.(q, q, q, q)
    g(x, y, z, w) = 3x^3 * y^3 * z^3 * w^2
    @test a((0.2, 0.4, 0.6, 0.8); derivative_orders = (0, 0, 0, 1)) ≈ g(0.2, 0.4, 0.6, 0.8)
    @test eval_grid(a; derivative_orders = (0, 0, 0, 1)) ≈
        [g(x, y, z, w) for x in q, y in q, z in q, w in q]
    @test eval_unstructured(a; derivative_orders = (0, 0, 0, 1)) ≈ g.(q, q, q, q)

end

@testset "Scalar derivative result promotion" begin
    for data in ([0, 1, 5], Real[0, 1, 5], Number[0, 1, 5])
        d = BSplineInterpolationDimension(
            [0.0, 2.0], 2;
            t_eval = [1.0], max_derivative_order_eval = 1
        )
        a = NDInterpolation(data, d)
        @test a(1; derivative_orders = (1,)) === 2.5
        @test a(1.0; derivative_orders = (1,)) === 2.5
        @test a(1; derivative_orders = (3,)) === 0.0
        @test a(1.0; derivative_orders = (3,)) === 0.0
        @test a(0, (1,); derivative_orders = (1,)) === 2.5
        @test only(eval_grid!(zeros(1), a; derivative_orders = (1,))) === 2.5
        @test only(eval_unstructured!(zeros(1), a; derivative_orders = (1,))) === 2.5
        v = NDInterpolation(reshape(data, 3, 1), d)
        @test only(v(zeros(1), 1; derivative_orders = (1,))) === 2.5
        @test only(eval_grid!(zeros(1, 1), v; derivative_orders = (1,))) === 2.5
        @test only(eval_unstructured!(zeros(1, 1), v; derivative_orders = (1,))) === 2.5
    end
    for T in (Float16, Complex{Float16})
        a = NDInterpolation(
            T[0, 512, 0],
            BSplineInterpolationDimension(Float16[0, 1 / 128], 2)
        )
        @test a(Float16(63 / 16384); derivative_orders = (1,)) === T(2048)
        @test a(Float16(63 / 16384); derivative_orders = (3,)) === zero(T)
    end
end

@testset "Derivative accumulation precision" begin
    x = BSplineInterpolationDimension(
        Float32[0, 1], 1;
        t_eval = Float32[0.5], max_derivative_order_eval = 1
    )
    y = BSplineInterpolationDimension(Float32[0, 1], 2; t_eval = Float32[0.5])
    u = Float32[0 0 0; 1 2.0^-26 -1]
    scalar = NDInterpolation(u, (x, y))
    a = NDInterpolation(reshape(u, 2, 3, 1), (x, y))
    @test scalar(0.0, (0.5f0, 0.5f0); derivative_orders = (1, 0)) === 2.0^-27
    @test only(a(zeros(1), 0.5f0, 0.5f0; derivative_orders = (1, 0))) === 2.0^-27
    @test only(eval_grid!(zeros(1, 1, 1), a; derivative_orders = (1, 0))) === 2.0^-27
    @test only(eval_unstructured!(zeros(1, 1), a; derivative_orders = (1, 0))) === 2.0^-27
end

@testset "Mixed partial cancellation" begin
    u = Float32[0 0; 1048576 1048577; 0 2]
    for transpose_axes in (false, true)
        q = transpose_axes ? (0.375f0, 0.09f0) : (0.09f0, 0.375f0)
        p = transpose_axes ? (1, 2) : (2, 1)
        dims = ntuple(
            d -> BSplineInterpolationDimension(
                Float32[0, 1], p[d];
                t_eval = [q[d]], max_derivative_order_eval = 1
            ), 2
        )
        a = NDInterpolation(transpose_axes ? permutedims(u) : u, dims)
        @test a(q; derivative_orders = (1, 1)) === 2.0f0
        @test only(eval_grid(a; derivative_orders = (1, 1))) === 2.0f0
        @test only(eval_unstructured(a; derivative_orders = (1, 1))) === 2.0f0
    end
end

@testset "Abstract complex and arbitrary precision controls" begin
    d = BSplineInterpolationDimension(
        [0.0, 1.0], 1; t_eval = [0.5],
        max_derivative_order_eval = 1, extrapolation = ExtrapolationType.Constant
    )
    a = NDInterpolation(Number[0, 1 + im], d)
    @test a(0.5; derivative_orders = (1,)) === 1.0 + 1.0im
    @test a(0.5; derivative_orders = (2,)) === 0.0 + 0.0im
    @test a(2.0; derivative_orders = (1,)) === 0.0 + 0.0im
    @test only(eval_grid!(zeros(ComplexF64, 1), a; derivative_orders = (1,))) === 1.0 + 1.0im
    @test only(eval_unstructured!(zeros(ComplexF64, 1), a; derivative_orders = (1,))) === 1.0 + 1.0im
    v = big(1) + big(2.0)^-80
    b = NDInterpolation(Number[big(0), v], d)
    @test b(0.5; derivative_orders = (1,)) == v
    @test only(eval_grid!(zeros(BigFloat, 1), b; derivative_orders = (1,))) == v
    @test only(eval_unstructured!(zeros(BigFloat, 1), b; derivative_orders = (1,))) == v
end

@testset "Integer control differences before conversion" begin
    d = BSplineInterpolationDimension(Float32[0, 0.5], 1)
    for (u, slope) in (
            (Int32[16777216, 16777217], 2.0f0),
            (UInt32[16777217, 16777216], -2.0f0),
        )
        @test NDInterpolation(u, d)(0.25f0; derivative_orders = (1,)) === slope
    end
end

@testset "Checked control indexing with default bounds" begin
    # Pkg.test forces bounds checks; also exercise the production/default mode.
    script = joinpath(@__DIR__, "checked_controls.jl")
    project = dirname(Base.active_project())
    output = IOBuffer()
    process = run(pipeline(ignorestatus(`$(Base.julia_cmd()) --check-bounds=auto --project=$project $script`); stdout = output, stderr = output))
    if !success(process)
        print(String(take!(output)))
    end
    @test success(process)
end

@testset "Raw mixed differences before knot scaling" begin
    for T in (Float32, Float64), swapped in (false, true)
        h, k = T(3), inv(T(3))
        a = T === Float32 ? T(1.5625) : T(1.5)
        u = T[0 0; a nextfloat(a)]
        spans = swapped ? (k, h) : (h, k)
        q = spans ./ 2
        dims = map(spans, q) do w, x
            BSplineInterpolationDimension(
                T[0, w], 1; t_eval = [x],
                max_derivative_order_eval = 1
            )
        end
        itp = NDInterpolation(swapped ? permutedims(u) : u, dims)
        expected = T((BigFloat(nextfloat(a)) - BigFloat(a)) / (BigFloat(h) * BigFloat(k)))
        for result in (
                itp(q; derivative_orders = (1, 1)),
                only(eval_grid(itp; derivative_orders = (1, 1))),
                only(eval_unstructured(itp; derivative_orders = (1, 1))),
            )
            @test abs(result - expected) <= eps(expected)
        end
    end
end

@testset "Scalar batch output precision" begin
    x = BSplineInterpolationDimension(
        Float32[0, 1], 1;
        t_eval = Float32[0.5], max_derivative_order_eval = 1
    )
    y = BSplineInterpolationDimension(Float32[0, 1], 2; t_eval = Float32[0.5])
    a = NDInterpolation(Float32[0 0 0; 1 2.0^-26 -1], (x, y))
    @test only(eval_grid!(zeros(1, 1), a; derivative_orders = (1, 0))) === 2.0^-27
    @test only(eval_unstructured!(zeros(1), a; derivative_orders = (1, 0))) === 2.0^-27
end

@testset "Integer raw mixed differences stay widened" begin
    dims = ntuple(_ -> BSplineInterpolationDimension(Float32[0, 1], 1), 2)
    for (u, expected) in (
            (Int64[0 0; 2^60 2^60 + 1], 1.0f0),
            (UInt64[0 0; 2^60 + 1 2^60], -1.0f0),
        )
        @test NDInterpolation(u, dims)(0.5f0, 0.5f0; derivative_orders = (1, 1)) === expected
    end
end

@testset "Small integer controls across many raw difference axes" begin
    n = 9
    dims = ntuple(_ -> BSplineInterpolationDimension([0.0, 1.0], 1), n)
    u = [
        isodd(sum(Tuple(I))) ? Int8(127) : Int8(-128)
            for I in CartesianIndices(ntuple(_ -> 2, n))
    ]
    a = NDInterpolation(u, dims)
    @test a(ntuple(_ -> 0.5, n); derivative_orders = ntuple(_ -> 1, n)) === -65280.0
end

function capped_derivative(a, x, orders, limit, ::Type{T} = Float64) where {T}
    idx = DataInterpolationsND.get_idx(a.interp_dims, x)
    weights = DataInterpolationsND.get_spline_weights_all(a, x, idx, orders, nothing)
    sizes = map(d -> DataInterpolationsND.get_degree(d) + 1, a.interp_dims)
    return DataInterpolationsND.block_derivative(
        a, idx, orders, weights, (), T, Val(sizes), limit
    )
end

function capped_allocations(a, x, orders, limit, ::Type{T} = Float64) where {T}
    return @allocated capped_derivative(a, x, orders, limit, T)
end

@testset "Float32 differences without wider arithmetic" begin
    for (degrees, orders, spans) in (
            ((1,), (1,), (1.0f38,)),
            ((2,), (2,), (1.0f19,)),
            ((1, 1), (1, 1), (1.0f19, 1.0f19)),
            ((2, 1), (2, 1), (1.0f13, 1.0f13)),
            ((3, 3, 3), (1, 1, 1), (1.0f13, 1.0f13, 1.0f13)),
        )
        q = spans ./ 4
        dims = map(degrees, spans, q) do p, h, x
            BSplineInterpolationDimension(
                Float32[0, h], p; t_eval = [x], max_derivative_order_eval = p
            )
        end
        u = [
            3.0f38 * (-1)^sum(Tuple(I) .- 1)
                for I in CartesianIndices(degrees .+ 1)
        ]
        # Alternating Bernstein coefficients represent a product of (1 - 2x/h)^p.
        expected = BigFloat(u[begin]) * prod(eachindex(degrees)) do d
            p, r = degrees[d], orders[d]
            h, x = BigFloat(spans[d]), BigFloat(q[d])
            prod(BigFloat(p - j) for j in 0:(r - 1)) * (-2 / h)^r * (1 - 2x / h)^(p - r)
        end
        for data in (u, reshape(u, size(u)..., 1))
            a = NDInterpolation(data, dims)
            for value in (
                    only(a(q; derivative_orders = orders)),
                    only(eval_grid(a; derivative_orders = orders)),
                    only(eval_unstructured(a; derivative_orders = orders)),
                )
                @test value isa Float32
                @test isfinite(value)
                @test value ≈ expected rtol = 16eps(Float32)
            end
        end
        a = NDInterpolation(u, dims)
        # Force the tiled and wide-halo paths with the same single precision workspace.
        for cap in (Val(64), Val(8))
            value = capped_derivative(a, q, orders, cap, Float32)
            @test value isa Float32
            @test isfinite(value)
            @test value ≈ expected rtol = 16eps(Float32)
            @test capped_allocations(a, q, orders, cap, Float32) == 0
        end
    end
    # The review's query is intentionally independent of the enormous knot span.
    dim = BSplineInterpolationDimension(
        Float32[0, 1.0e38], 1; t_eval = [0.5f0], max_derivative_order_eval = 1
    )
    a = NDInterpolation(Float32[3.0e38, -3.0e38], dim)
    expected = (BigFloat(a.u[2]) - BigFloat(a.u[1])) / BigFloat(dim.t[2])
    for value in (
            a(0.5f0; derivative_orders = (1,)),
            only(eval_grid(a; derivative_orders = (1,))),
            only(eval_unstructured(a; derivative_orders = (1,))),
        )
        @test isfinite(value)
        @test value ≈ expected rtol = 4eps(Float32)
    end
    # Scaling follows the same arithmetic for dual values and their tangents.
    dual = NDInterpolation(ForwardDiff.Dual.(a.u, a.u), dim)
    value = dual(0.5f0; derivative_orders = (1,))
    @test ForwardDiff.value(value) ≈ expected rtol = 4eps(Float32)
    @test only(ForwardDiff.partials(value)) ≈ expected rtol = 4eps(Float32)
    value = a(ForwardDiff.Dual(0.5f0, 1.0f0); derivative_orders = (1,))
    @test ForwardDiff.value(value) ≈ expected rtol = 4eps(Float32)
    @test iszero(only(ForwardDiff.partials(value)))

    # Halving can round a subnormal input. Bound the loss in minimum subnormal units.
    tiny = nextfloat(0.0f0)
    dim = BSplineInterpolationDimension(Float32[0, 1], 1; t_eval = [0.5f0], max_derivative_order_eval = 1)
    for u in (Float32[0, tiny], Float32[tiny, 2tiny], Float32[-tiny, tiny])
        a = NDInterpolation(u, dim)
        expected = BigFloat(u[2]) - BigFloat(u[1])
        for value in (
                a(0.5f0; derivative_orders = (1,)),
                only(eval_grid(a; derivative_orders = (1,))),
                only(eval_unstructured(a; derivative_orders = (1,))),
            )
            @test abs(value - expected) <= 2BigFloat(tiny)
        end
    end
end

@testset "Random controls across tile boundaries and wide halos" begin
    rng = Xoshiro(73)
    knots = [0.0, 0.2, 0.7, 1.0]
    for (degrees, orders, bytes) in (
            ((3, 3, 2), (1, 2, 0), 64),
            ((4, 5, 3), (2, 2, 0), 128),
            ((3, 3, 2), (2, 2, 1), 64),
        )
        dims = map(p -> BSplineInterpolationDimension(knots, p), degrees)
        bigdims = map(p -> BSplineInterpolationDimension(BigFloat.(knots), p), degrees)
        shape = map(DataInterpolationsND.get_n_basis_functions, dims)
        u = randn(rng, shape...)
        a = NDInterpolation(u, dims)
        reference = NDInterpolation(BigFloat.(u), bigdims)
        for _ in 1:4
            x = Tuple(0.1 .+ 0.8 .* rand(rng, 3))
            expected = reference(BigFloat.(x); derivative_orders = orders)
            @test a(x; derivative_orders = orders) ≈ expected rtol = 2.0e-10
            @test capped_derivative(a, x, orders, Val(bytes)) ≈ expected rtol = 2.0e-10
            @test capped_allocations(a, x, orders, Val(bytes)) == 0
        end
    end
end
