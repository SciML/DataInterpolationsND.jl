using DataInterpolationsND
using Symbolics
import SymbolicUtils as SU
using SymbolicUtils: unwrap
using Test

t1 = cumsum(rand(5))
t2 = cumsum(rand(7))

interpolation_dimensions = (
    LinearInterpolationDimension(t1),
    LinearInterpolationDimension(t2),
)

u = rand(5, 7, 2)

interp = NDInterpolation(u, interpolation_dimensions)
@variables x y

@testset "Basics" begin
    ex = interp(x, y)
    @test ex isa Symbolics.Arr
    @test size(ex) == (2,)
    @test SU.symtype(unwrap(ex)) == Vector{Real}

    res = eval(
        quote
            let x = 0.4, y = 0.8
                $(SU.Code.toexpr(ex))
            end
        end
    )
    @test res ≈ interp(0.4, 0.8)

    ex = interp(unwrap(x), unwrap(y))
    @test SU.symtype(ex) == Vector{Real}
end

@testset "Differentiation" begin
    ex = interp(x, y)
    der = Symbolics.derivative(ex[1], x)
    @test size(der) == ()
    @test SU.symtype(unwrap(der)) == Real
    res = eval(
        quote
            let x = 0.4, y = 0.8
                $(SU.Code.toexpr(der))
            end
        end
    )
    @test res ≈ interp(0.4, 0.8; derivative_orders = (1, 0))[1]

    der = Symbolics.derivative(ex[1], y)
    @test size(der) == ()
    @test SU.symtype(unwrap(der)) == Real
    res = eval(
        quote
            let x = 0.4, y = 0.8
                $(SU.Code.toexpr(der))
            end
        end
    )
    @test res ≈ interp(0.4, 0.8; derivative_orders = (0, 1))[1]
end

# Scalar output (N_out == 0), e.g. a 2D table of scalars as used with
# ModelingToolkit callable parameters (issue #69)
u_scalar = rand(5, 7)
interp_scalar = NDInterpolation(u_scalar, interpolation_dimensions)

@testset "Scalar output basics" begin
    ex = interp_scalar(x, y)
    @test ex isa Num
    @test SU.symtype(unwrap(ex)) == Real
    @test !SU.is_array_shape(SU.shape(unwrap(ex)))

    res = eval(
        quote
            let x = 0.4, y = 0.8
                $(SU.Code.toexpr(unwrap(ex)))
            end
        end
    )
    @test res ≈ interp_scalar(0.4, 0.8)
end

@testset "Scalar output differentiation" begin
    ex = interp_scalar(x, y)

    for (var, orders) in ((x, (1, 0)), (y, (0, 1)))
        der = expand_derivatives(Differential(var)(ex))
        @test SU.symtype(unwrap(der)) == Real
        # the derivative must be fully expanded, with no `Differential` left over
        @test !Symbolics.hasderiv(unwrap(der))
        res = eval(
            quote
                let x = 0.4, y = 0.8
                    $(SU.Code.toexpr(unwrap(der)))
                end
            end
        )
        @test res ≈ interp_scalar(0.4, 0.8; derivative_orders = orders)
    end

    # chain rule through both arguments
    @variables s
    ex_s = interp_scalar(2.0 * s, s)
    der = expand_derivatives(Differential(s)(ex_s))
    res = eval(
        quote
            let s = 0.4
                $(SU.Code.toexpr(unwrap(der)))
            end
        end
    )
    @test res ≈ 2.0 * interp_scalar(0.8, 0.4; derivative_orders = (1, 0)) +
        interp_scalar(0.8, 0.4; derivative_orders = (0, 1))

    # second derivatives differentiate the `DifferentiatedNDInterpolation`
    der2 = expand_derivatives(Differential(y)(Differential(x)(ex)))
    res = eval(
        quote
            let x = 0.4, y = 0.8
                $(SU.Code.toexpr(unwrap(der2)))
            end
        end
    )
    @test res ≈ interp_scalar(0.4, 0.8; derivative_orders = (1, 1))
end

# Symbolic functions of type `NDInterpolation`
@testset "Symbolic interpolation differentiation" begin
    @variables s (p::NDInterpolation)(..)
    p_sym = unwrap(p)
    ex = p(x, y)

    for (var, orders) in ((x, (1, 0)), (y, (0, 1)))
        der = expand_derivatives(Differential(var)(ex))
        @test SU.symtype(unwrap(der)) == Real
        @test !Symbolics.hasderiv(unwrap(der))
        @test isequal(SU.scalarize(unwrap(der)), unwrap(der))
        f = build_function(der, p_sym, x, y; expression = Val{false})
        @test f(interp_scalar, 0.4, 0.8) ≈ interp_scalar(0.4, 0.8; derivative_orders = orders)
    end

    der = expand_derivatives(Differential(s)(p(2.0 * s, s)))
    f = build_function(der, p_sym, s; expression = Val{false})
    @test f(interp_scalar, 0.4) ≈ 2.0 * interp_scalar(0.8, 0.4; derivative_orders = (1, 0)) +
        interp_scalar(0.8, 0.4; derivative_orders = (0, 1))

    der2 = expand_derivatives(Differential(y)(Differential(x)(ex)))
    @test !Symbolics.hasderiv(unwrap(der2))
    f = build_function(der2, p_sym, x, y; expression = Val{false})
    @test f(interp_scalar, 0.4, 0.8) ≈ interp_scalar(0.4, 0.8; derivative_orders = (1, 1))

    der = expand_derivatives(Differential(x)(ex))
    res = substitute(der, Dict(p => interp_scalar, x => 0.4, y => 0.8); fold = Val(true))
    @test Symbolics.value(res) ≈ interp_scalar(0.4, 0.8; derivative_orders = (1, 0))
end

@testset "Symbolic array-output interpolation differentiation" begin
    @variables (q::NDInterpolation)(..)[1:2]
    q_sym = unwrap(q)
    der = Symbolics.derivative(q(x, y)[2], y)
    @test SU.symtype(unwrap(der)) == Real
    @test !Symbolics.hasderiv(unwrap(der))
    f = build_function(der, q_sym, x, y; expression = Val{false})
    @test f(interp, 0.4, 0.8) ≈ interp(0.4, 0.8; derivative_orders = (0, 1))[2]

    # the partial derivative keeps its array shape when the interpolation is substituted
    partial = SU.arguments(unwrap(substitute(der, Dict(q => interp))))[1]
    @test SU.symtype(partial) == Vector{Real}
    @test size(partial) == (2,)
end

@testset "Repeated array component differentiation after substitution" begin
    @variables (q::NDInterpolation)(..)[1:2, 1:2]
    xs = [0.0, 1.0]
    ys = [0.0, 1.0]
    polynomial(a, b) = 2 + 7a - 4b + 5a * b
    data = zeros(2, 2, 2, 2)
    data[:, :, 2, 2] .= polynomial.(xs, ys')
    mat = NDInterpolation(data, (LinearInterpolationDimension(xs), LinearInterpolationDimension(ys)))

    dx = Symbolics.derivative(q(x, y)[2, 2], x)
    concrete_dx = substitute(dx, Dict(q => mat))
    a, b = 0.4, 0.8
    point = Dict(x => a, y => b)
    @test Symbolics.value(substitute(concrete_dx, point; fold = Val(true))) ≈ 7 + 5b

    dxy = Symbolics.derivative(concrete_dx, y)
    @test Symbolics.value(substitute(dxy, point; fold = Val(true))) ≈ 5
    f = build_function(dxy, x, y; expression = Val{false})
    @test f(a, b) ≈ 5
end

@testset "Symbolic array component binding orders" begin
    grid = [0.0, 1.0]
    polynomial(a, b) = 3 + 7a - 4b - 10a * b
    data = zeros(2, 2, 2)
    data[:, :, 2] .= polynomial.(grid, grid')
    dims = (LinearInterpolationDimension(grid), LinearInterpolationDimension(grid))
    table = NDInterpolation(data, dims)
    a, b = 0.4, 0.6
    point = Dict(x => a, y => b)
    evaluate(ex) = Symbolics.value(substitute(ex, point; fold = Val(true)))

    @testset "Mixed derivative before and after binding" begin
        @variables (q::NDInterpolation)(..)[1:2]
        binding = Dict(q => table)
        component = q(x, y)[2]
        dx_bound_first = Symbolics.derivative(substitute(component, binding), x)
        dx = Symbolics.derivative(component, x)
        dx_bound_second = substitute(dx, binding)
        @test evaluate(dx_bound_first) ≈ 7 - 10b
        @test evaluate(dx_bound_second) ≈ 7 - 10b
        @test evaluate(Symbolics.derivative(dx_bound_first, y)) ≈ -10
        @test evaluate(Symbolics.derivative(dx_bound_second, y)) ≈ -10
        @test evaluate(substitute(Symbolics.derivative(dx, y), binding)) ≈ -10
    end

    @testset "Concrete derivative shape without declared axes" begin
        @variables (q::NDInterpolation)(..)::Vector{Real}
        binding = Dict(q => table)
        component = q(x, y)[2]
        dx_bound_first = Symbolics.derivative(substitute(component, binding), x)
        dx_bound_second = substitute(Symbolics.derivative(component, x), binding)
        @test size(SU.arguments(unwrap(dx_bound_first))[1]) == (2,)
        @test size(SU.arguments(unwrap(dx_bound_second))[1]) == (2,)
        @test evaluate(dx_bound_second) ≈ 7 - 10b
    end
end
