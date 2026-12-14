using DataInterpolationsND: AbstractInterpolationDimension, EmptyCache
using DataInterpolationsND
using Random

function test_globally_constant(
        ID::Type{<:AbstractInterpolationDimension}; args1 = (), args2 = (), kwargs1 = (),
        kwargs2 = (), cache = EmptyCache(), test_derivatives = true
    )
    t1 = [-3.14, 1.0, 3.0, 7.6, 12.8]
    t2 = [-2.71, 1.41, 12.76, 50.2, 120.0]

    u = if ID == BSplineInterpolationDimension
        fill(2.0, 4 + args1[1], 4 + args2[1])
    else
        fill(2.0, 5, 5)
    end

    # Evaluation in data points
    itp_dims = (
        ID(t1, args1...; t_eval = t1, kwargs1...),
        ID(t2, args2...; t_eval = t2, kwargs2...),
    )

    itp = NDInterpolation(u, itp_dims; cache)
    @test all(x -> isapprox(x, 2.0; atol = 1.0e-10), eval_grid(itp))
    if test_derivatives
        @test all(
            x -> isapprox(x, 0.0; atol = 1.0e-10), eval_grid(itp, derivative_orders = (1, 0))
        )
        @test all(
            x -> isapprox(x, 0.0; atol = 1.0e-10), eval_grid(itp, derivative_orders = (0, 1))
        )
    end

    # Evaluation between data points
    itp_dims = (
        ID(t1, args1...; t_eval = t1[1:(end - 1)] + diff(t1) / 2, kwargs1...),
        ID(t2, args2...; t_eval = t2[1:(end - 1)] + diff(t2) / 2, kwargs2...),
    )
    itp = NDInterpolation(u, itp_dims)
    @test all(x -> isapprox(x, 2.0; atol = 1.0e-10), eval_grid(itp))
    return if test_derivatives
        @test all(
            x -> isapprox(x, 0.0; atol = 1.0e-10), eval_grid(itp, derivative_orders = (1, 0))
        )
        @test all(
            x -> isapprox(x, 0.0; atol = 1.0e-10), eval_grid(itp, derivative_orders = (0, 1))
        )
    end
end

function test_analytic(itp::NDInterpolation{N_in}, f) where {N_in}
    # Evaluation in data points
    ts = ntuple(dim_in -> itp.interp_dims[dim_in].t, N_in)
    for t in Iterators.product(ts...)
        @test itp(t) ≈ f(t...)
    end

    # Evaluation between data points
    ts_ = ntuple(dim_in -> ts[dim_in][1:(end - 1)] + diff(ts[dim_in]) / 2, N_in)
    for t in Iterators.product(ts_...)
        @test itp(t) ≈ f(t...)
    end
    return
end

@testset "Linear Interpolation" begin
    test_globally_constant(LinearInterpolationDimension)

    f(t1, t2) = 3.0 + 2.3t1 - 4.7t2

    Random.seed!(1)
    t1 = cumsum(rand(10))
    t2 = cumsum(rand(10))

    itp_dims = (
        LinearInterpolationDimension(t1),
        LinearInterpolationDimension(t2),
    )
    u = f.(t1, t2')
    itp = NDInterpolation(u, itp_dims)
    test_analytic(itp, f)
end

@testset "2D in-place grid allocations" begin
    affine(x, y) = 1.0 + 2.0x - 3.0y
    t = [0.0, 1.0]
    u = [affine(x, y) for x in t, y in t]
    allocation_budget = max(16_384, 2_048 * Threads.nthreads())
    for n in (256, 512)
        xs = range(0.125, 0.875; length = n)
        ys = range(0.25, 0.75; length = n)
        dims = (
            LinearInterpolationDimension(t; t_eval = xs),
            LinearInterpolationDimension(t; t_eval = ys),
        )
        itp = NDInterpolation(u, dims)
        out = Matrix{Float64}(undef, n, n)

        eval_grid!(out, itp)
        @test out ≈ [affine(x, y) for x in xs, y in ys]
        @test (@allocated eval_grid!(out, itp)) ≤ allocation_budget
    end
end

@testset "BSpline Interpolation" begin
    test_globally_constant(
        BSplineInterpolationDimension, args1 = (2,), args2 = (3,),
        kwargs1 = (:max_derivative_order_eval => 1,),
        kwargs2 = (:max_derivative_order_eval => 1,)
    )

    f(t1, t2, t3) = t1^2 + t2^2 + t3^2

    u = zeros(3, 3, 3)
    u[2, 2, 2] = -3
    for I in Iterators.product((1, 3), (1, 3), (1, 3))
        u[I...] = 3
    end

    itp_dim = BSplineInterpolationDimension([-1.0, 1.0], 2)
    itp = NDInterpolation(u, (itp_dim, itp_dim, itp_dim))
    test_analytic(itp, f)
end

@testset "NURBS Interpolation" begin
    Random.seed!(10)

    test_globally_constant(
        BSplineInterpolationDimension; args1 = (3,), args2 = (1,),
        kwargs1 = (:max_derivative_order_eval => 1,),
        kwargs2 = (:max_derivative_order_eval => 1,),
        cache = NURBSWeights(rand(7, 5)),
        test_derivatives = false
    )

    ## Circle representation
    # Knots
    t = collect(0:(π / 2):(2π))

    t_eval = collect(range(0, 2π, length = 100))

    # Multiplicities
    multiplicities = [3, 2, 2, 2, 3]

    # Control points
    u = Float64[
        1 0;
        1 1;
        0 1;
        -1 1;
        -1 0;
        -1 -1;
        0 -1;
        1 -1;
        1 0
    ]

    # Weights
    weights = ones(9)
    weights[2:2:end] ./= sqrt(2)
    cache = NURBSWeights(weights)

    itp_dim = BSplineInterpolationDimension(t, 2; multiplicities, t_eval)
    itp = NDInterpolation(u, itp_dim; cache)

    out = eval_grid(itp)
    points_on_circle = eachrow(out)
    @test allunique(points_on_circle[2:end])
    @test all(point -> point[1]^2 + point[2]^2 ≈ 1, points_on_circle)
end

# Scalar BSpline evaluation must not allocate: this is what makes it usable inside GPU kernels
evaluate(itp, derivative_orders, t) = itp(t; derivative_orders)
allocations(itp, derivative_orders, t) = @allocated evaluate(itp, derivative_orders, t)

@testset "BSpline evaluation does not allocate" begin
    Random.seed!(3)
    t = [0.0, 0.1, 0.35, 0.5, 0.8, 1.0]
    # Uniform and mixed degree
    for degrees in ((3, 3), (1, 2, 3))
        N_in = length(degrees)
        dims = map(degree -> BSplineInterpolationDimension(t, degree), degrees)
        itp = NDInterpolation(rand(map(DataInterpolationsND.get_n_basis_functions, dims)...), dims)
        x = ntuple(_ -> 0.42, N_in)
        for derivative_orders in (ntuple(_ -> 0, N_in), ntuple(i -> i - 1, N_in))
            evaluate(itp, derivative_orders, x)
            @test allocations(itp, derivative_orders, x) == 0
        end
    end
end


@testset "Large cubic derivative workspaces do not allocate" begin
    for n in (3, 4, 6)
        dims = ntuple(_ -> BSplineInterpolationDimension([0.0, 1.0], 3), n)
        a = NDInterpolation(reshape(sin.(1:(4^n)), ntuple(_ -> 4, n)), dims)
        x = ntuple(_ -> 0.42, n)
        for orders in (
                ntuple(d -> Int(d == 1), n),
                ntuple(d -> Int(d == n), n), ntuple(d -> Int(d <= 2), n),
            )
            evaluate(a, orders, x)
            @test allocations(a, orders, x) == 0
        end
    end
end

@testset "Large grids stream bounded derivative storage" begin
    for (n, p) in ((6, 7), (9, 3))
        dims = ntuple(_ -> BSplineInterpolationDimension([0.0, 1.0], p), n)
        u = zeros(ntuple(_ -> p + 1, n))
        u[end] = 1
        a = NDInterpolation(u, dims)
        x = ntuple(_ -> 0.5, n)
        for order in (1, 2)
            orders = ntuple(d -> d == n ? order : 0, n)
            expected = (order == 1 ? p : p * (p - 1)) * 0.5^(n * p - order)
            @test evaluate(a, orders, x) ≈ expected
            @test allocations(a, orders, x) == 0
        end
    end
    # Large mixed case exercises the same streaming fallback.
    dims = ntuple(_ -> BSplineInterpolationDimension([0.0, 1.0], 3), 7)
    u = zeros(ntuple(_ -> 4, 7)); u[end] = 1
    a = NDInterpolation(u, dims)
    x = ntuple(_ -> 0.5, 7)
    orders = (1, 0, 0, 0, 0, 0, 1)
    @test evaluate(a, orders, x) ≈ 9 * 0.5^19
    @test allocations(a, orders, x) == 0
end

@testset "Mixed derivative tiling accuracy and allocations" begin
    cases = (
        (Float64, (7, 7, 7, 7, 7, 7), (1, 1, 0, 0, 0, 0)),
        (Float64, (7, 7, 7, 7, 7, 7), (2, 2, 0, 0, 0, 0)),
        (Float64, ntuple(_ -> 3, 9), (1, 1, 0, 0, 0, 0, 0, 0, 0)),
        (Float64, (15, 15, 15), (8, 8, 0)),
        (Float64, (32, 63), (3, 3)),
        (Float32, (63, 64), (3, 3)),
    )
    for (T, degrees, orders) in cases
        n = length(degrees)
        dims = map(p -> BSplineInterpolationDimension(T[0, 1], p), degrees)
        u = zeros(T, map(p -> p + 1, degrees)); u[end] = 1
        a = NDInterpolation(u, dims)
        x = ntuple(_ -> T(0.5), n)
        expected = prod(
            BigFloat(factorial(big(p)) / factorial(big(p - r))) *
                big(0.5)^(p - r) for (p, r) in zip(degrees, orders)
        )
        @test evaluate(a, orders, x) ≈ T(expected) rtol = 64eps(T)
        @test allocations(a, orders, x) == 0
    end
end

@testset "Halos larger than a tile use polynomial difference lines" begin
    n = 6
    dims = ntuple(_ -> BSplineInterpolationDimension([0.0, 1.0], 3), n)
    u = zeros(ntuple(_ -> 4, n)); u[end] = 1
    a = NDInterpolation(u, dims)
    orders = ntuple(_ -> 3, n)
    x = ntuple(_ -> 0.5, n)
    @test evaluate(a, orders, x) == 6.0^n
    @test allocations(a, orders, x) == 0
end

evaluate_value(itp, t) = itp(t)
value_allocations(itp, t) = @allocated evaluate_value(itp, t)

@testset "Value-only point entry on large interpolants" begin
    for degrees in (
            (7, 7, 7, 7, 7, 7), ntuple(_ -> 3, 9),
            (15, 15, 15), (32, 63), ntuple(_ -> 3, 6),
        )
        n = length(degrees)
        dims = map(p -> BSplineInterpolationDimension([0.0, 1.0], p), degrees)
        u = zeros(map(p -> p + 1, degrees)); u[end] = 1
        a = NDInterpolation(u, dims)
        x = ntuple(_ -> 0.5, n)
        orders = ntuple(_ -> 0, n)
        expected = 0.5^sum(degrees)
        @test evaluate_value(a, x) === expected
        @test value_allocations(a, x) == 0
        @test a(x; derivative_orders = orders) === expected
        vector = NDInterpolation(cat(u, 2u; dims = n + 1), dims)
        buffer = zeros(2)
        @test vector(buffer, x) === buffer
        @test buffer == [expected, 2expected]
    end
end
