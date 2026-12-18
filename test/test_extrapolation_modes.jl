using DataInterpolationsND
using DataInterpolationsND: ExtrapolationError
import DataInterpolations
using ForwardDiff
using Test

const ET = ExtrapolationType

cubic_2d(mode) = NDInterpolation(
    [sin(i) + cos(j) + 0.1i * j for i in 1:5, j in 1:5],
    ntuple(_ -> BSplineInterpolationDimension([0.0, 0.5, 1.0], 3; extrapolation = mode), 2)
)

@testset "None throws outside the grid" begin
    t = [0.0, 0.2, 0.5, 0.7, 0.9, 1.1]
    u = [1.5, -5.3, 0.5, 3.3, 3.6, 1.0]
    di = DataInterpolations.LinearInterpolation(u, t)
    interp = NDInterpolation(u, LinearInterpolationDimension(t; extrapolation = ET.None))
    @test interp.([0.0, 0.35, 1.1]) ≈ di.([0.0, 0.35, 1.1])
    @test_throws ExtrapolationError(1, true) interp(-0.1)
    @test_throws ExtrapolationError(1, false) interp(1.2; derivative_orders = (1,))
    # Multi point evaluation checks when evaluating, not when constructing
    interp = NDInterpolation(
        u, LinearInterpolationDimension(t; extrapolation = ET.None, t_eval = [0.5, 1.5])
    )
    @test_throws ExtrapolationError(1, false) eval_grid(interp)
end

@testset "Periodic and Reflective match DataInterpolations in 1D" begin
    t = [0.0, 0.2, 0.5, 0.7, 0.9, 1.1]
    u = [1.5, -5.3, 0.5, 3.3, 3.6, 1.0]
    # Several periods away on both sides, avoiding knots after folding
    ts = [-2.35, -0.4, 1.63, 3.33]
    for (mode, di_mode) in (
            (ET.Periodic, DataInterpolations.ExtrapolationType.Periodic),
            (ET.Reflective, DataInterpolations.ExtrapolationType.Reflective),
        )
        di = DataInterpolations.LinearInterpolation(u, t; extrapolation = di_mode)
        interp = NDInterpolation(u, LinearInterpolationDimension(t; extrapolation = mode, t_eval = ts))
        derivs = DataInterpolations.derivative.(Ref(di), ts)
        @test interp.(ts) ≈ di.(ts)
        @test eval_grid(interp) ≈ di.(ts)
        @test [interp(x; derivative_orders = (1,)) for x in ts] ≈ derivs
        @test eval_grid(interp; derivative_orders = (1,)) ≈ derivs
    end
end

@testset "2D Linear extrapolation in a corner" begin
    # Both axes out of range: the tensor product picks up the mixed partial term
    interp = cubic_2d(ET.Linear)
    x_b = (1.0, 1.0)
    ∂(orders) = interp(x_b; derivative_orders = orders)
    for Δ in ((0.5, 0.25), (3.0, 0.1))
        @test interp((x_b .+ Δ)...) ≈
            ∂((0, 0)) + ∂((1, 0)) * Δ[1] + ∂((0, 1)) * Δ[2] + ∂((1, 1)) * Δ[1] * Δ[2]
    end
end

@testset "Derivative continuity at the boundary" begin
    interp = cubic_2d(ET.Linear)
    ε = 1.0e-9
    for other in (0.3, 2.0), orders in ((1, 0), (0, 1))
        @test interp(1.0 - ε, other; derivative_orders = orders) ≈
            interp(1.0 + ε, other; derivative_orders = orders) atol = 1.0e-4
    end
    # Outside a Linear axis the slope is the boundary slope and higher derivatives vanish
    @test interp(5.0, 0.3; derivative_orders = (1, 0)) ≈ interp(1.0, 0.3; derivative_orders = (1, 0))
    @test interp(5.0, 0.3; derivative_orders = (2, 0)) == 0
end

@testset "Default extrapolation is unchanged" begin
    # Reference values computed with the default extrapolation before `None`, `Periodic`
    # and `Reflective` were added
    x = [0.0, 0.4, 1.0, 1.5]
    y = [-1.0, 0.0, 2.0]
    u = [sin(3a) + cos(2b) + a * b for a in x, b in y]
    u_bspline = [sin(i) + cos(2j) + 0.3i * j for i in 1:5, j in 1:4]
    pts = [(-0.7, -1.6), (0.7, 2.9), (2.2, -1.6)]
    reference = (
        (
            (LinearInterpolationDimension(x), LinearInterpolationDimension(y)), u, ET.Linear,
            [-1.776903338918074, 1.1687962967613097, -7.329475232155476],
            [0.7300977149180659, 1.581801536821068, -3.837300251449927],
        ),
        (
            (ConstantInterpolationDimension(x), ConstantInterpolationDimension(y)), u, ET.Constant,
            [-0.4161468365471424, 1.0783954651036145, -2.893676954212239], zeros(3),
        ),
        (
            (BSplineInterpolationDimension(x, 2), BSplineInterpolationDimension(y, 2)), u_bspline, ET.Extension,
            [0.17589843696628493, 3.0019646126046506, -2.1437708073234982],
            [2.268234543424896, 1.2605521236270993, -0.58594816414654],
        ),
    )
    for (dims, U, mode, vals, d10) in reference
        @test all(dim -> dim.extrapolation == mode, dims)
        interp = NDInterpolation(U, dims)
        @test [interp(p...) for p in pts] ≈ vals rtol = 1.0e-12
        @test [interp(p...; derivative_orders = (1, 0)) for p in pts] ≈ d10 rtol = 1.0e-12
    end
end

@testset "Heterogeneous input tuples in 3D" begin
    # `make_out` dispatches on Julia 1.10 for three or more dimensions when the inputs
    # have different types
    t = [0.0, 0.5, 1.0]
    interp = NDInterpolation(
        [i + 2j + 3k + i * j * k for i in 1:3, j in 1:3, k in 1:3],
        ntuple(_ -> LinearInterpolationDimension(t), 3)
    )
    @test interp(0.3, 1, 0.7f0) ≈ interp(0.3, 1.0, 0.7)
end

@testset "Unsigned grid below the grid" begin
    interp = NDInterpolation(
        [10.0, 20.0], LinearInterpolationDimension(UInt[1, 2]; extrapolation = ET.Constant)
    )
    @test interp(-1) == 10.0
end

# Values of the interpolation through the scalar, grid and unstructured interfaces
function all_interfaces(interp, ts; derivative_orders = (0,))
    return (
        [interp(x; derivative_orders) for x in ts],
        eval_grid(interp; derivative_orders), eval_unstructured(interp; derivative_orders),
    )
end

@testset "Integer grids keep exact coordinates" begin
    # Adjacent integers above 2^53 are not distinct in Float64 (64-bit integers also on
    # 32-bit platforms, where `2^53` would wrap around in `Int`)
    t = UInt64(2)^53 .+ UInt64[0, 1]
    interp = NDInterpolation([10.0, 20.0], ConstantInterpolationDimension(t; t_eval = [t[2]]))
    @test all(==([20.0]), all_interfaces(interp, [t[2]]))
    # Negative and far out queries fold without unsigned wrap around
    ts = Int64[-1, 7, Int64(2)^53 + 1]
    for (mode, expected) in ((ET.Periodic, [1.0, 1.0, 3.0]), (ET.Reflective, [3.0, 3.0, 1.0]))
        dim = LinearInterpolationDimension(UInt[2, 6]; extrapolation = mode, t_eval = ts)
        @test all(==(expected), all_interfaces(NDInterpolation([0.0, 4.0], dim), ts))
    end
    # Negative queries without folding do not wrap around either
    for mode in (ET.Linear, ET.Extension)
        dim = LinearInterpolationDimension(UInt[1, 2]; extrapolation = mode, t_eval = [-1])
        @test all(==([-10.0]), all_interfaces(NDInterpolation([10.0, 20.0], dim), [-1]))
    end
    # Unsigned queries on a signed grid
    dim = LinearInterpolationDimension([5, 10]; t_eval = UInt[0])
    @test all(==([-1.0]), all_interfaces(NDInterpolation([0.0, 1.0], dim), UInt[0]))
end

@testset "Integer grid spans do not overflow" begin
    # Twice the span exceeds `typemax(T)`. The query has the grid type: `6k` alone would
    # promote an Int32 `k` to Int64 on 64-bit platforms, but not on 32-bit ones.
    for T in (Int32, Int64), (mode, expected) in ((ET.Periodic, 0.2), (ET.Reflective, 0.8))
        k = typemax(T) ÷ T(9)
        ts = T[6k]
        dim = LinearInterpolationDimension(T[0, 5k]; extrapolation = mode, t_eval = ts)
        @test all(v -> v ≈ [expected], all_interfaces(NDInterpolation([0.0, 1.0], dim), ts))
    end
    for (mode, expected) in ((ET.Periodic, 1 / 3), (ET.Reflective, 2 / 3))
        dim = LinearInterpolationDimension(Int8[-60, 60]; extrapolation = mode, t_eval = Int8[100])
        @test all(v -> v ≈ [expected], all_interfaces(NDInterpolation([0.0, 1.0], dim), Int8[100]))
    end
end

@testset "Differences with queries on integer grids do not overflow" begin
    # Exact value of the linear interpolation with values `u` on the grid `t`
    exact(u, t, x) = Float64(u[1] + (u[2] - u[1]) * (big(x) - big(t[1])) / (big(t[2]) - big(t[1])))
    for (t, x) in (
                (Int8[0, 100], Int8(-100)), (Int8[-100, 20], Int8(127)), ([0, 10], typemin(Int64)),
                ([-10, 0], typemax(Int64)), ([0, 10], typemax(Int64)), (Int32[-2^30, 0], typemax(Int32)),
            ), mode in (ET.Linear, ET.Extension)
        interp = NDInterpolation([1.0, 3.0], LinearInterpolationDimension(t; extrapolation = mode, t_eval = [x]))
        @test all(v -> v ≈ [exact([1.0, 3.0], t, x)], all_interfaces(interp, [x]))
    end
    @test NDInterpolation([1.0, 3.0], LinearInterpolationDimension(Int8[0, 100]))(Int8(-100)) == -1.0
    # B-spline basis functions (`Extension`) and spline `Linear` extrapolation with integer
    # knots match the same knots in floating point
    for (t, x) in ((Int8[0, 50, 100], Int8(-100)), ([0, 5, 10], typemin(Int64)), ([-10, 5, 10], typemax(Int64))),
            degree in (1, 2), mode in (ET.Extension, ET.Linear)
        u = Float64.(1:(length(t) + degree - 1))
        spline(t) = NDInterpolation(u, BSplineInterpolationDimension(t, degree; extrapolation = mode))
        @test spline(t)(x) ≈ spline(Float64.(t))(Float64(x))
        @test spline(t)(x; derivative_orders = (1,)) ≈ spline(Float64.(t))(Float64(x); derivative_orders = (1,))
    end
end

@testset "Mixed grid and query types fold like the grid type" begin
    fold = DataInterpolationsND.fold_extrapolation
    # The period of a rational grid is rounded once for a floating point query
    @test fold(LinearInterpolationDimension([1 // 10, 3 // 10]; extrapolation = ET.Periodic), -0.1) == (0.1, true)
    # A Float32 grid with a Float64 query folds with the Float32 period
    folded, keep_sign = fold(LinearInterpolationDimension(Float32[0.1, 0.3]; extrapolation = ET.Periodic), -0.1)
    @test folded isa Float64 && keep_sign && isapprox(folded, 0.1f0; rtol = 4 * eps(Float32))
    # The period of an integer grid with a floating point query cannot overflow
    for T in (Int32, Int64, UInt32, UInt64), (mode, expected) in ((ET.Periodic, 0.2), (ET.Reflective, 0.8))
        k = T(typemax(signed(T)) ÷ 9)
        x = Float64(6k)
        interp = NDInterpolation([0.0, 1.0], LinearInterpolationDimension(T[0, 5k]; extrapolation = mode, t_eval = [x]))
        @test all(v -> v ≈ [expected], all_interfaces(interp, [x]))
    end
end

@testset "Exact folding of fixed width integers" begin
    # The unsigned wrap around arithmetic matches exact BigInt folding, including the
    # mirroring sign at points that fold onto the grid ends and spans close to `2^nbits`
    fold_value = DataInterpolationsND.fold_value
    agrees(x, a, b, periodic) = fold_value(x, a, b, periodic) == fold_value(big(x), big(a), big(b), periodic)
    for periodic in (true, false)
        @test all(
            agrees(x, a, b, periodic) for a in Int8(-128):Int8(9):Int8(126)
                for b in (a + Int8(1)):Int8(5):Int8(127) for x in typemin(Int8):typemax(Int8) if !(a <= x <= b)
        )
        for T in (Int64, Int128), (a, b) in ((typemin(T) + T(3), typemax(T) - T(5)), (T(-7), T(2)^(8sizeof(T) - 2)))
            queries = (typemin(T), typemin(T) + T(1), a - T(1), b + T(1), typemax(T) - T(1), typemax(T))
            @test all(agrees(x, a, b, periodic) for x in queries if !(a <= x <= b))
        end
    end
end

@testset "Folding is type stable" begin
    fold = DataInterpolationsND.fold_extrapolation
    for (t, x) in (
                (UInt[1, 2], -1), (UInt[1, 2], 1), ([1, 2], Int32(5)), ([1, 2], UInt(5)),
                ([1 // 1, 2 // 1], 5), ([1.0, 2.0], 5.0f0), ([1.0f0, 2.0f0], 5),
                (Int128[1, 2], 5), (Int128[1, 2], 1.5), (UInt128[1, 2], -1),
                ([1.0, 2.0], UInt128(5)), (Bool[false, true], 3), (Bool[false, true], 0.5),
            ), mode in (ET.Linear, ET.Periodic, ET.Reflective)
        dim = LinearInterpolationDimension(t; extrapolation = mode)
        @test @inferred(fold(dim, x)) isa Tuple{Number, Bool}
        @test @inferred(NDInterpolation([1.0, 3.0], dim)(x)) isa Float64
    end
    # Coordinates are only widened where differences could wrap around. `Int` and `UInt`
    # are 32 bits wide on 32-bit platforms, so the fixed width cases name their widths.
    for (t, x, T) in (
                ([1, 2], 5, Int), ([1, 2], Int32(5), Int), (UInt[1, 2], 5, signed(widen(UInt))),
                (Int64[1, 2], Int32(5), Int64), (UInt32[1, 2], Int32(5), Int64), (UInt64[1, 2], 5, Int128),
                (Int128[1, 2], 5, Int128), (UInt128[1, 2], 5, Int128), ([1.0, 2.0], UInt128(5), Float64),
                (Bool[false, true], 3, Int), (Int8[1, 2], Int8(5), Int8),
            ), mode in (ET.Linear, ET.Periodic, ET.Reflective)
        @test fold(LinearInterpolationDimension(t; extrapolation = mode), x)[1] isa T
    end
end

@testset "128-bit and Bool grids" begin
    for (t, x, expected) in (
            (Int128[1, 2], 1.5, 2.0), (Int128[1, 2], Int128(5), 9.0), (UInt128[1, 2], 5, 9.0),
            (UInt128[1, 2], -1, -3.0), ([1.0, 2.0], UInt128(5), 9.0), (Bool[false, true], 0.5, 2.0),
        )
        dim = LinearInterpolationDimension(t; t_eval = [x])
        @test all(==([expected]), all_interfaces(NDInterpolation([1.0, 3.0], dim), [x]))
    end
    for (mode, expected) in ((ET.Periodic, 1.0), (ET.Reflective, 3.0))
        dim = LinearInterpolationDimension(Bool[false, true]; extrapolation = mode, t_eval = [3])
        @test all(==([expected]), all_interfaces(NDInterpolation([1.0, 3.0], dim), [3]))
    end
end

# Folded point and derivative sign from 512 bit arithmetic on the exact inputs
function reference_fold(x, t0, t1, mode)
    return setprecision(BigFloat, 512) do
        x, t0, t1 = big(x), big(t0), big(t1)
        period = t1 - t0
        mode == ET.Periodic && return t0 + mod(x - t0, period), 1
        r = mod(x - t0, 2period)
        return r <= period ? (t0 + r, 1) : (t1 - (r - period), -1)
    end
end

@testset "Phase with a nonzero grid origin ($T)" for T in (Float64, Float32)
    queries = T == Float64 ? [1.0e15, -1.0e15, 3.0e13 + 0.375, 7.3e9] :
        Float32[1.0f7, -3.0f7, 123456.75f0, 1.0f5 + 0.5f0]
    for t in (T[0.0625, 0.5625], T[-2.75, 1.25], T[3.0, 3.5]), mode in (ET.Periodic, ET.Reflective)
        period = t[2] - t[1]
        interp = NDInterpolation(T[0, 1], LinearInterpolationDimension(t; extrapolation = mode, t_eval = queries))
        folded = [reference_fold(x, t..., mode) for x in queries]
        values = [T((x - t[1]) / period) for (x, _) in folded]
        slopes = [T(sign / period) for (_, sign) in folded]
        tol = 8 * eps(T) * max(1, maximum(abs, t)) / period
        @test all(v -> isapprox(v, values; atol = tol), all_interfaces(interp, queries))
        @test all(d -> isapprox(d, slopes), all_interfaces(interp, queries; derivative_orders = (1,)))
        @test [ForwardDiff.derivative(interp, x) for x in queries] ≈ slopes
    end
    # The reviewed case: the origin must not be rounded away before folding
    t = T[0.0625, 0.5625]
    for (mode, expected) in ((ET.Periodic, 0.875), (ET.Reflective, 0.125))
        interp = NDInterpolation(T[0, 1], LinearInterpolationDimension(t; extrapolation = mode, t_eval = [T(1.0e15)]))
        @test all(==(T[expected]), all_interfaces(interp, [T(1.0e15)]))
    end
end

@testset "Phase with an inexact period" begin
    # `1.0 - 0.1` rounds, and the rounding error of the period accumulates over the
    # `x / period` periods between the query and the grid. The folded point is then only
    # accurate on the scale of the float spacing at the query, `eps(x)`. The query folds
    # to the middle of the grid: near the ends a periodic phase error of this size can
    # jump between the ends of the grid.
    t = [0.1, 1.0]
    x = 1.0e15 + 0.5
    for mode in (ET.Periodic, ET.Reflective)
        interp = NDInterpolation([0.0, 1.0], LinearInterpolationDimension(t; extrapolation = mode, t_eval = [x]))
        folded, _ = reference_fold(x, t..., mode)
        expected = Float64((folded - t[1]) / (t[2] - t[1]))
        @test all(v -> isapprox(v, [expected]; atol = eps(x) / (t[2] - t[1])), all_interfaces(interp, [x]))
    end
end

@testset "Period of mixed grid and query types" begin
    fold = DataInterpolationsND.fold_extrapolation
    # Float32 grid with Float64 queries: the period is the exact span of the Float32 grid
    # points, so the fold is exact up to the rounding of the result
    t = Float32[0.1, 0.3]
    for mode in (ET.Periodic, ET.Reflective), x in (-1.0e6, 1.0e7 + 0.3)
        folded, keep_sign = fold(LinearInterpolationDimension(t; extrapolation = mode), x)
        reference, sign = reference_fold(x, t..., mode)
        @test isapprox(folded, reference; atol = 4 * eps(x)) && keep_sign == (sign == 1)
    end
    # Rational grids whose span or twice the span overflows the rational type. The queries
    # scale with the grid by a power of two, so they are exact for both widths.
    for T in (Int32, Int64)
        top = T(2)^(8sizeof(T) - 2)
        scale = Float64(top) / 2.0^62
        for (t, mode) in ((Rational{T}[0, top], ET.Reflective), (Rational{T}[1 // 3, 1 // 1, top // 1], ET.Periodic))
            dim = LinearInterpolationDimension(t; extrapolation = mode)
            period = Float64(big(t[end]) - big(t[1]))
            for x in (-1.0, -1.5e18 * scale, 7.0e18 * scale)
                folded, _ = fold(dim, x)
                reference, _ = reference_fold(x, t[1], t[end], mode)
                # Within the float spacing of the period, modulo the period for queries
                # that fold onto the grid ends
                error = abs(folded - reference)
                @test min(error, abs(error - period)) <= 4 * eps(period)
            end
        end
    end
    @test fold(LinearInterpolationDimension([1 // 10, 3 // 10]; extrapolation = ET.Periodic), -0.1) == (0.1, true)
end

@testset "Integer values and integer coordinates" begin
    # Integer arithmetic of the same width wraps around as before
    interp = NDInterpolation([0, 1], LinearInterpolationDimension([0, 1]; t_eval = [typemin(Int)]))
    @test all(==([typemin(Int)]), all_interfaces(interp, [typemin(Int)]))
    # Narrow coordinates with wider integer values are exact. The values are Int64 so that
    # they are wider than the Int32 coordinates also where `Int` is Int32.
    for (t, x, expected) in ((Int8[0, 1], Int8(-128), -127), (Int32[0, 1], typemin(Int32), -2147483647))
        interp = NDInterpolation(Int64[1, 2], LinearInterpolationDimension(t; t_eval = [x]))
        @test all(==([expected]), all_interfaces(interp, [x]))
    end
    # Differences of fixed width coordinates in an integer type: exact if they fit, wrapped
    # around in that type otherwise, and exact for BigInt
    difference = DataInterpolationsND.coordinate_difference
    for F in (Bool, Int8, UInt8, Int16, Int64, BigInt)
        expected(a, b) = F == BigInt ? big(a) - big(b) : (big(a) - big(b)) % F
        @test all(
            difference(F, a, b) == expected(a, b) && difference(F, a, b) isa F
                for a in typemin(Int8):typemax(Int8) for b in typemin(Int8):typemax(Int8)
        )
    end
    for T in (Int32, Int64)
        @test difference(BigInt, typemax(T), typemin(T)) == big(2)^(8sizeof(T)) - 1
        @test difference(Int128, typemin(T), typemax(T)) == -(Int128(2)^(8sizeof(T)) - 1)
    end
    # Bool wraps modulo 2, also where the difference overflows the coordinate type
    @test difference(Bool, 2, 1) === true
    @test difference(Bool, typemin(Int), typemax(Int)) === true
    @test difference(Bool, typemax(UInt), UInt(0)) === true
    # Bool values on an Int grid queried at a Bool
    for (u, expected) in (([false, true], 0), ([true, false], 1))
        interp = NDInterpolation(u, LinearInterpolationDimension([1, 2]; t_eval = [true]))
        @test all(==([expected]), all_interfaces(interp, [true]))
    end
    # BigInt queries on an Int8 grid whose span does not fit in Int8
    fold = DataInterpolationsND.fold_extrapolation
    fold_value = DataInterpolationsND.fold_value
    for mode in (ET.Periodic, ET.Reflective), x in (big.((-1000, -301, 150, 300))..., big(10)^30)
        dim = LinearInterpolationDimension(Int8[-100, 0, 100]; extrapolation = mode)
        @test fold(dim, x) == fold_value(x, big(-100), big(100), mode == ET.Periodic)
    end
end

@testset "Knot differences of B-splines with integer knots" begin
    # `t[i + p] - t[i]` spans several intervals of a valid Int8 grid and exceeds `typemax(Int8)`
    t = Int8[-100, 0, 100]
    for degree in (2, 3), x in Int8[-128, -50, 30, 127]
        u = Float64.(1:(length(t) + degree - 1))
        spline(t) = NDInterpolation(u, BSplineInterpolationDimension(t, degree; t_eval = [x], max_derivative_order_eval = 1))
        for orders in ((0,), (1,))
            expected = spline(Float64.(t))(Float64(x); derivative_orders = orders)
            @test all(v -> v ≈ [expected], all_interfaces(spline(t), [x]; derivative_orders = orders))
        end
    end
end

@testset "ForwardDiff through extrapolation" begin
    t = [0.0, 0.2, 0.5, 0.7, 0.9, 1.1]
    u = [1.5, -5.3, 0.5, 3.3, 3.6, 1.0]
    for mode in (ET.Linear, ET.Periodic, ET.Reflective), x in (-0.4, 1.63)
        interp = NDInterpolation(u, LinearInterpolationDimension(t; extrapolation = mode))
        @test ForwardDiff.derivative(interp, x) ≈ interp(x; derivative_orders = (1,))
    end
    interp = NDInterpolation(u, LinearInterpolationDimension(t; extrapolation = ET.None))
    @test_throws ExtrapolationError ForwardDiff.derivative(interp, 1.2)
end

@testset "Vector valued output" begin
    t = [0.0, 0.3, 0.7, 1.0]
    u = [sin(i) + cos(j) for i in 1:4, j in 1:4]
    for mode in (ET.Linear, ET.Reflective)
        dims = (
            LinearInterpolationDimension(t; extrapolation = mode, t_eval = [-0.45, 1.4]),
            LinearInterpolationDimension(t; t_eval = [0.2, 1.9]),
        )
        scalar = NDInterpolation(u, dims)
        vector = NDInterpolation(cat(u, 2u; dims = 3), dims)
        @test vector(-0.45, 1.9) ≈ [1, 2] .* scalar(-0.45, 1.9)
        @test vector(-0.45, 1.9; derivative_orders = (1, 0)) ≈
            [1, 2] .* scalar(-0.45, 1.9; derivative_orders = (1, 0))
        @test eval_grid(vector; derivative_orders = (1, 0))[:, :, 2] ≈
            2 .* eval_grid(scalar; derivative_orders = (1, 0))
    end
end

@testset "eval_unstructured outside the grid" begin
    t = [0.0, 0.3, 0.7, 1.0]
    u = [sin(i) + cos(j) for i in 1:4, j in 1:4]
    xs = [-0.45, 0.4, 2.15]
    ys = [1.6, -0.8, 0.1]
    for modes in ((ET.Linear, ET.Linear), (ET.Periodic, ET.Reflective))
        dims = (
            LinearInterpolationDimension(t; extrapolation = modes[1], t_eval = xs),
            LinearInterpolationDimension(t; extrapolation = modes[2], t_eval = ys),
        )
        interp = NDInterpolation(u, dims)
        for orders in ((0, 0), (1, 1))
            @test eval_unstructured(interp; derivative_orders = orders) ≈
                [interp(xs[i], ys[i]; derivative_orders = orders) for i in 1:3]
        end
    end
end

@testset "Periodic and reflective splines" begin
    t = [0.0, 0.5, 1.1]
    interp = NDInterpolation(
        [sin(i) + cos(j) + 0.1i * j for i in 1:5, j in 1:5],
        (
            BSplineInterpolationDimension(t, 3; extrapolation = ET.Periodic),
            BSplineInterpolationDimension(t, 3; extrapolation = ET.Reflective),
        )
    )
    x = (0.3, 0.2)
    @test interp(x[1] + 2.2, x[2]) ≈ interp(x...)
    @test interp(x[1] - 1.1, x[2]; derivative_orders = (1, 1)) ≈
        interp(x...; derivative_orders = (1, 1))
    # Mirrored copy along the reflective axis: odd derivatives change sign
    @test interp(x[1], 2.2 - x[2]; derivative_orders = (0, 1)) ≈
        -interp(x...; derivative_orders = (0, 1))
    @test interp(x[1], 2.2 - x[2]; derivative_orders = (0, 2)) ≈
        interp(x...; derivative_orders = (0, 2))
    # Far out queries keep their phase
    @test interp(1.0e16, x[2]) ≈ interp(mod(1.0e16, 1.1), x[2])
end

@testset "Folded splines with precomputed basis functions" begin
    t = [0.0, 0.5, 1.1]
    xs = [-0.35, 0.3, 2.45]
    ys = [1.7, -0.25, 0.2]
    u = [sin(i) + cos(j) + 0.1i * j for i in 1:5, j in 1:4]
    dims = (
        BSplineInterpolationDimension(t, 3; extrapolation = ET.Periodic, t_eval = xs, max_derivative_order_eval = 2),
        BSplineInterpolationDimension(t, 2; extrapolation = ET.Reflective, t_eval = ys, max_derivative_order_eval = 2),
    )
    interp = NDInterpolation(u, dims)
    vector = NDInterpolation(cat(u, 2u; dims = 3), dims)
    for orders in ((0, 0), (1, 0), (0, 1), (1, 2))
        @test eval_grid(interp; derivative_orders = orders) ≈
            [interp(x, y; derivative_orders = orders) for x in xs, y in ys]
        expected = [interp(xs[i], ys[i]; derivative_orders = orders) for i in 1:3]
        @test eval_unstructured(interp; derivative_orders = orders) ≈ expected
        @test eval_unstructured(vector; derivative_orders = orders) ≈ [expected 2expected]
    end
end

@testset "Allocation free" begin
    t = [0.0, 0.3, 0.7, 1.0]
    alloc(interp, x, orders) = @allocated interp(x; derivative_orders = orders)
    for mode in instances(ExtrapolationType.T)
        interp = NDInterpolation(
            [sin(i) + cos(j) for i in 1:4, j in 1:4],
            (LinearInterpolationDimension(t; extrapolation = mode), LinearInterpolationDimension(t))
        )
        x = mode == ET.None ? (0.5, -3.0) : (-1.3, 5.2)
        for orders in ((0, 0), (1, 1))
            alloc(interp, x, orders)
            @test alloc(interp, x, orders) == 0
        end
    end
    # Dimensions of different types (spline degrees)
    interp = NDInterpolation(
        [sin(i) + cos(j) for i in 1:5, j in 1:4],
        (
            BSplineInterpolationDimension(t, 2; extrapolation = ET.Periodic),
            BSplineInterpolationDimension(t, 1; extrapolation = ET.Reflective),
        )
    )
    for orders in ((0, 0), (1, 1))
        alloc(interp, (-1.3, 5.2), orders)
        @test alloc(interp, (-1.3, 5.2), orders) == 0
    end
    # Integer grids and queries, which are widened when folding or unsigned
    for mode in (ET.Linear, ET.Periodic, ET.Reflective),
            grid in ([0, 3, 7, 10], UInt[0, 3, 7, 10], Int128[0, 3, 7, 10], UInt128[0, 3, 7, 10])
        interp = NDInterpolation(
            [sin(i) + cos(j) for i in 1:4, j in 1:4],
            ntuple(_ -> LinearInterpolationDimension(grid; extrapolation = mode), 2)
        )
        for orders in ((0, 0), (1, 1))
            alloc(interp, (-13, 52), orders)
            @test alloc(interp, (-13, 52), orders) == 0
        end
        interp = NDInterpolation(
            [sin(i) + cos(j) for i in 1:2, j in 1:2],
            ntuple(_ -> LinearInterpolationDimension(Bool[false, true]; extrapolation = mode), 2)
        )
        alloc(interp, (-13, 2), (0, 0))
        @test alloc(interp, (-13, 2), (0, 0)) == 0
    end
end
