using Adapt: @adapt_structure
using GPUArraysCore: allowscalar
using JLArrays: JLArray
using NDInterpolations: AbstractInterpolationDimension, EmptyCache
using NDInterpolations
using Random

struct OffsetPayloadArray{T, N, A <: AbstractArray{T, N}} <: AbstractArray{T, N}
    data::A
    offsets::NTuple{N, Int}
end

@adapt_structure OffsetPayloadArray

Base.parent(a::OffsetPayloadArray) = a.data
Base.size(a::OffsetPayloadArray) = size(parent(a))
function Base.axes(a::OffsetPayloadArray)
    map(axes(parent(a)), a.offsets) do axis, offset
        Base.IdentityUnitRange((first(axis) + offset):(last(axis) + offset))
    end
end
function Base.similar(a::OffsetPayloadArray, ::Type{T}, dims::Dims) where {T}
    similar(parent(a), T, dims)
end

@inline function Base.getindex(a::OffsetPayloadArray{T, N}, I::Vararg{Int, N}) where {T, N}
    @boundscheck checkbounds(a, I...)
    return @inbounds parent(a)[map(-, I, a.offsets)...]
end

@inline function Base.setindex!(
        a::OffsetPayloadArray{T, N}, value, I::Vararg{Int, N}
) where {T, N}
    @boundscheck checkbounds(a, I...)
    @inbounds parent(a)[map(-, I, a.offsets)...] = value
    return a
end

function test_globally_constant(
        ID::Type{<:AbstractInterpolationDimension}; args1 = (), args2 = (), kwargs1 = (),
        kwargs2 = (), cache = EmptyCache(), test_derivatives = true)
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
        ID(t2, args2...; t_eval = t2, kwargs2...)
    )

    itp = NDInterpolation(u, itp_dims; cache)
    @test all(x -> isapprox(x, 2.0; atol = 1e-10), eval_grid(itp))
    if test_derivatives
        @test all(
            x -> isapprox(x, 0.0; atol = 1e-10), eval_grid(itp, derivative_orders = (1, 0)))
        @test all(
            x -> isapprox(x, 0.0; atol = 1e-10), eval_grid(itp, derivative_orders = (0, 1)))
    end

    # Evaluation between data points
    itp_dims = (
        ID(t1, args1...; t_eval = t1[1:(end - 1)] + diff(t1) / 2, kwargs1...),
        ID(t2, args2...; t_eval = t2[1:(end - 1)] + diff(t2) / 2, kwargs2...)
    )
    itp = NDInterpolation(u, itp_dims)
    @test all(x -> isapprox(x, 2.0; atol = 1e-10), eval_grid(itp))
    if test_derivatives
        @test all(
            x -> isapprox(x, 0.0; atol = 1e-10), eval_grid(itp, derivative_orders = (1, 0)))
        @test all(
            x -> isapprox(x, 0.0; atol = 1e-10), eval_grid(itp, derivative_orders = (0, 1)))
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
end

@testset "Linear Interpolation" begin
    test_globally_constant(LinearInterpolationDimension)

    f(t1, t2) = 3.0 + 2.3t1 - 4.7t2

    Random.seed!(1)
    t1 = cumsum(rand(10))
    t2 = cumsum(rand(10))

    itp_dims = (
        LinearInterpolationDimension(t1),
        LinearInterpolationDimension(t2)
    )
    u = f.(t1, t2')
    itp = NDInterpolation(u, itp_dims)
    test_analytic(itp, f)
end

@testset "Constant interpolation with a matrix payload" begin
    u = reshape(collect(1.0:12.0), 3, 2, 2)
    interp = NDInterpolation(u, ConstantInterpolationDimension([0.0, 1.0, 2.0]))
    @test interp(0.25) == [1.0 7.0; 4.0 10.0]

    dest = fill(42.0, 2, 2)
    @test interp(dest, 0.25; derivative_orders = (1,)) == zeros(2, 2)
    @test all(isnan, interp(1.0; derivative_orders = (1,)))
end

@testset "Constant payload axis $dim offset on source = $offset_source" for dim in 1:2,
    offset_source in (false, true)

    payload_size = ntuple(i -> i == dim ? 1 : 2, 2)
    offsets = ntuple(i -> i == dim ? -1 : 0, 2)
    u = reshape(collect(1.0:6.0), 3, payload_size...)
    axis = ConstantInterpolationDimension([0.0, 1.0, 2.0]; t_eval = [0.25, 2.0])
    interp = NDInterpolation(
        offset_source ? OffsetPayloadArray(u, (0, offsets...)) : u, axis)
    point = zeros(payload_size)
    values = zeros(2, payload_size...)
    point_out = offset_source ? point : OffsetPayloadArray(point, offsets)
    values_out = offset_source ? values : OffsetPayloadArray(values, (0, offsets...))
    expected_point = reshape([1.0, 4.0], payload_size)
    expected_values = reshape([1.0 4.0; 3.0 6.0], size(values))

    @test parent(interp(point_out, 0.25)) == expected_point
    @test parent(eval_grid!(values_out, interp)) == expected_values
    fill!(values, NaN)
    @test parent(eval_unstructured!(values_out, interp)) == expected_values

    if offset_source
        @test interp(0.25) == expected_point
        @test eval_grid(interp) == expected_values
        @test eval_unstructured(interp) == expected_values
    end
end

@testset "Constant point evaluation into a device array" begin
    allowscalar(false)
    dim = ConstantInterpolationDimension([0.0, 1.0, 2.0])
    interp = NDInterpolation(reshape([1.0, 2.0, 3.0], 3, 1), dim)
    dest = JLArray([NaN])
    @test Array(interp(dest, 0.25)) == [1.0]

    u = OffsetPayloadArray(Float32[1 2; -0.0 4.5; 3 6], (0, -1))
    interp = NDInterpolation(u, dim)
    dest = JLArray(zeros(2))
    @test isequal(Array(interp(dest, 1.5)), [-0.0, 4.5])

    interp = NDInterpolation(zeros(Float32, 3, 0), dim)
    dest = JLArray(Float32[])
    @test interp(dest, 0.25) === dest
end

@testset "Grid adjoint with different payload axes" begin
    dim = LinearInterpolationDimension([0.0, 1.0]; t_eval = [0.25])
    rhs = OffsetPayloadArray(Float32[8 -4], (0, -1))
    @testset "Destination starts at $first_component" for first_component in (1, 2)
        storage = fill(10.0, 2, first_component + 1)
        cols = first_component:(first_component + 1)
        dest = first_component == 1 ? storage :
               view(storage, :, Base.IdentityUnitRange(cols))
        interp = NDInterpolation(dest, dim)
        eval_grid!(rhs, interp; adjoint = true)
        expected = fill(10.0, size(storage))
        expected[:, cols] = [16.0 7.0; 12.0 9.0]
        @test storage == expected
    end

    empty_dim = LinearInterpolationDimension([0.0, 1.0]; t_eval = Float64[])
    dest = [-0.0 2.0; 0.0 3.0]
    interp = NDInterpolation(dest, empty_dim)
    eval_grid!(OffsetPayloadArray(zeros(Float32, 0, 2), (0, -1)), interp; adjoint = true)
    @test isequal(dest, [-0.0 2.0; 0.0 3.0])
end

@testset "Unstructured point count in dimension $dim" for dim in 1:3
    dims = ntuple(3) do i
        t_eval = i == dim ? [0.25, 0.75] : [0.25]
        LinearInterpolationDimension([0.0, 1.0]; t_eval)
    end
    interp = NDInterpolation(ones(2, 2, 2), dims)
    @test_throws AssertionError eval_unstructured!(zeros(1), interp)
end

@testset "Grid destination size in dimension $dim" for dim in 1:2
    axis = LinearInterpolationDimension([0.0, 1.0]; t_eval = [0.25])
    interp = NDInterpolation(ones(2, 2), (axis, axis))
    size_out = ntuple(i -> i == dim ? 0 : 1, 2)
    @test_throws AssertionError eval_grid!(zeros(size_out), interp)
end

@testset "Grid and unstructured evaluation with $ID" for ID in (
    ConstantInterpolationDimension, LinearInterpolationDimension,
    BSplineInterpolationDimension)
    knots = [0.0, 1.0]
    args = ID === BSplineInterpolationDimension ? (1,) : ()
    dims = (
        ID(knots, args...; t_eval = [0.25, 1.0]),
        ID(knots, args...; t_eval = [1.0, 0.5])
    )
    u = [1.0 5.0; 3.0 7.0]
    expected_grid = ID === ConstantInterpolationDimension ? [5.0 1.0; 7.0 3.0] :
                    [5.5 3.5; 7.0 5.0]
    expected_points = [expected_grid[1, 1], expected_grid[2, 2]]
    interp = NDInterpolation(u, dims)
    @test eval_grid(interp) ≈ expected_grid
    @test eval_unstructured(interp) ≈ expected_points

    offsets = reshape(collect(0.0:10.0:50.0), 1, 1, 2, 3)
    interp = NDInterpolation(u .+ offsets, dims)
    @test eval_grid(interp) ≈ expected_grid .+ offsets
    @test eval_unstructured(interp) ≈
          reshape(expected_points, 2, 1, 1) .+ reshape(offsets, 1, 2, 3)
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
    u = Float64[1 0;
                1 1;
                0 1;
                -1 1;
                -1 0;
                -1 -1;
                0 -1;
                1 -1;
                1 0]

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
