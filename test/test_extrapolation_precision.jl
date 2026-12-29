using DataInterpolationsND, ForwardDiff, Random, Test
const ET = ExtrapolationType

@testset "Float16 integer phases" begin
    for mode in (ET.Periodic, ET.Reflective), x in (-3619, 65535, typemax(Int64))
        t = Float16[0, 3.62]
        p = Rational{BigInt}(last(t))
        r = mod(big(x), mode == ET.Periodic ? p : 2p)
        expected_sign = mode == ET.Periodic || r <= p
        expected = expected_sign ? r : 2p - r
        dim = LinearInterpolationDimension(t; extrapolation = mode)
        folded, keep_sign = DataInterpolationsND.fold_extrapolation(dim, x)
        @test folded == Float16(expected)
        @test keep_sign == expected_sign
    end
end

# Exact arithmetic on the represented inputs, independent of the folding implementation.
function exact_linear(t, u, x, mode, derivative)
    t, u, x = Rational{BigInt}.(t), Rational{BigInt}.(u), Rational{BigInt}(x)
    lo, hi = first(t), last(t)
    outside = x < lo || x > hi
    mode == ET.None && outside && return nothing
    sign = 1
    if outside && mode in (ET.Periodic, ET.Reflective)
        p = hi - lo
        r = mod(x - lo, mode == ET.Periodic ? p : 2p)
        sign = mode == ET.Reflective && r > p ? -1 : 1
        x = sign == 1 ? lo + r : hi - (r - p)
    elseif outside && mode == ET.Constant
        derivative == 1 && return 0.0
        x = clamp(x, lo, hi)
    end
    i = clamp(searchsortedfirst(t, x) - 1, 1, length(t) - 1)
    slope = (u[i + 1] - u[i]) / (t[i + 1] - t[i])
    return Float64(derivative == 1 ? sign * slope : u[i] + (x - t[i]) * slope)
end

@testset "Mixed query ordering" begin
    for mode in instances(ET.T), queries in ([16777217, 16777218, 16777219, 16777220], UInt[16777217, 16777218, 16777219, 16777220])
        itp = NDInterpolation([10.0, 20.0], ConstantInterpolationDimension(Float32[16777216, 16777220]; extrapolation = mode, t_eval = queries))
        @test itp.(queries) == [10, 10, 10, 20]
        @test eval_grid(itp) == [10, 10, 10, 20]
        @test eval_unstructured(itp) == [10, 10, 10, 20]
        expected = [0.0, 0.0, 0.0, NaN]
        @test isequal([itp(x; derivative_orders = (1,)) for x in queries], expected)
        @test isequal(eval_grid(itp; derivative_orders = (1,)), expected)
        @test isequal(eval_unstructured(itp; derivative_orders = (1,)), expected)
    end
end

@testset "Folding near either edge" begin
    for T in (Float32, Float64), Q in (Float32, Float64), mode in (ET.Periodic, ET.Reflective)
        delta = T(1.0e-8)
        for t in (T[0, delta, 0.5, 1], T[-1, -0.5, -delta, 0])
            queries = Q[first(t) - Q(delta) / 2, last(t) + Q(delta) / 2]
            itp = NDInterpolation([0.0, 1.0, -2.0, 4.0], LinearInterpolationDimension(t; extrapolation = mode, t_eval = queries))
            for d in (0, 1)
                expected = [exact_linear(t, itp.u, x, mode, d) for x in queries]
                @test [itp(x; derivative_orders = (d,)) for x in queries] ≈ expected rtol = 8eps(T) atol = 8eps(T)
                @test eval_grid(itp; derivative_orders = (d,)) ≈ expected rtol = 8eps(T) atol = 8eps(T)
                @test eval_unstructured(itp; derivative_orders = (d,)) ≈ expected rtol = 8eps(T) atol = 8eps(T)
                d == 1 && @test [ForwardDiff.derivative(itp, x) for x in queries] ≈ expected rtol = 8eps(T) atol = 8eps(T)
            end
        end
    end
end

@testset "None checks every batch point before writing" begin
    for xs in ([NaN, 2.0], [2.0, NaN], [NaN, -1.0], [-1.0, NaN], [2.0, NaN, -1.0])
        itp = NDInterpolation([0.0, 1.0], LinearInterpolationDimension([0.0, 1.0]; extrapolation = ET.None, t_eval = xs))
        error = DataInterpolationsND.ExtrapolationError(1, any(<(0), xs))
        for evaluate in (eval_grid, eval_unstructured)
            @test_throws error evaluate(itp)
        end
        for evaluate! in (eval_grid!, eval_unstructured!)
            out = fill(123.0, length(xs))
            @test_throws error evaluate!(out, itp)
            @test out == fill(123.0, length(xs))
        end
    end
end

@testset "Random exact-reference mixed folding" begin
    rng = Xoshiro(12345)
    for T in (Float32, Float64, Int, UInt), Q in (Float32, Float64, Int, UInt), mode in instances(ET.T), trial in 1:12
        # Dyadic spans isolate folding error from rounding an inexact period.
        t = T <: Integer ? T[2, 3, 5, 10] : T[0.125, 0.25, 0.625, 1.125]
        queries = Q <: Integer ? Q.(rand(rng, Q <: Unsigned ? (0:200) : (-200:200), 7)) :
            Q.(rand(rng, -1600:1600, 7) ./ 8)
        u = randn(rng, 4)
        itp = NDInterpolation(u, LinearInterpolationDimension(t; extrapolation = mode, t_eval = queries))
        for d in (0, 1)
            expected = [exact_linear(t, u, x, mode, d) for x in queries]
            for (x, value) in zip(queries, expected)
                if isnothing(value)
                    @test_throws DataInterpolationsND.ExtrapolationError itp(x; derivative_orders = (d,))
                else
                    @test itp(x; derivative_orders = (d,)) ≈ value rtol = 2.0e-6 atol = 2.0e-6
                end
            end
            for evaluate in (eval_grid, eval_unstructured)
                if any(isnothing, expected)
                    @test_throws DataInterpolationsND.ExtrapolationError evaluate(itp; derivative_orders = (d,))
                else
                    @test evaluate(itp; derivative_orders = (d,)) ≈ expected rtol = 2.0e-6 atol = 2.0e-6
                end
            end
        end
    end
end

@testset "Large integer queries retain their phase" begin
    for T in (Float32, Float64), Q in (Int64, UInt64), mode in (ET.Periodic, ET.Reflective)
        t = T[0, 0.125, 0.5, 1.25]
        xs = Q[2^53 + 1, 2^53 + 3, typemax(Int64)]
        itp = NDInterpolation([0.0, 1.0, -2.0, 4.0], LinearInterpolationDimension(t; extrapolation = mode, t_eval = xs))
        for d in (0, 1)
            expected = [exact_linear(t, itp.u, x, mode, d) for x in xs]
            @test [itp(x; derivative_orders = (d,)) for x in xs] ≈ expected rtol = 8eps(T) atol = 8eps(T)
            @test eval_grid(itp; derivative_orders = (d,)) ≈ expected rtol = 8eps(T) atol = 8eps(T)
            @test eval_unstructured(itp; derivative_orders = (d,)) ≈ expected rtol = 8eps(T) atol = 8eps(T)
        end
    end
end
