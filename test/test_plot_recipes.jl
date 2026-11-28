using DataInterpolationsND
using DataInterpolationsND: RecipesBase
using Test

function test_surface(series, x, y, expected)
    plot_x, plot_y, values = series.args
    @test (plot_x, plot_y) == (x, y)
    @test size(values) == (length(y), length(x))
    return @test values == expected
end

@testset "Surface orientation" begin
    f(x, y) = x + 10y
    f(x, y, z) = f(x, y) + 100z
    linear_dim(t) = LinearInterpolationDimension(t; t_eval = t)

    x = [0.0, 1.0, 2.0]
    y = [10.0, 11.0]
    dims = map(linear_dim, (x, y))

    @testset "Rectangular grid" begin
        interp = NDInterpolation([f(xi, yi) for xi in x, yi in y], dims)
        series = only(RecipesBase.apply_recipe(Dict{Symbol, Any}(), interp))
        test_surface(series, x, y, [f(xi, yi) for yi in y, xi in x])
    end

    @testset "Square grid" begin
        y_square = [10.0, 11.0, 12.0]
        interp = NDInterpolation(
            [f(xi, yi) for xi in x, yi in y_square], map(linear_dim, (x, y_square))
        )
        series = only(RecipesBase.apply_recipe(Dict{Symbol, Any}(), interp))
        test_surface(series, x, y_square, [f(xi, yi) for yi in y_square, xi in x])
    end

    @testset "Vector output" begin
        interp = NDInterpolation([c * f(xi, yi) for xi in x, yi in y, c in 1:2], dims)
        series = RecipesBase.apply_recipe(Dict{Symbol, Any}(), interp)
        @test length(series) == 2
        for (c, component) in enumerate(series)
            test_surface(component, x, y, [c * f(xi, yi) for yi in y, xi in x])
        end
    end

    z = [1.0, 2.0, 3.0, 4.0]
    slice_dims = map(linear_dim, (x, y, z))

    @testset "Scalar 3D slice" begin
        interp = NDInterpolation([f(xi, yi, zi) for xi in x, yi in y, zi in z], slice_dims)
        series = only(RecipesBase.apply_recipe(Dict{Symbol, Any}(), interp))
        plane = only(filter(zi -> series.plotattributes[:title] == "Slice at z = $zi", z))
        test_surface(series, x, y, [f(xi, yi, plane) for yi in y, xi in x])
    end

    @testset "Vector 3D slice" begin
        interp = NDInterpolation(
            [c * f(xi, yi, zi) for xi in x, yi in y, zi in z, c in 1:2], slice_dims
        )
        series = RecipesBase.apply_recipe(Dict{Symbol, Any}(), interp)
        @test length(series) == 2
        for (c, component) in enumerate(series)
            plane = only(
                filter(
                    zi -> component.plotattributes[:label] ==
                        "Output $c (z=$zi)", z
                )
            )
            test_surface(component, x, y, [c * f(xi, yi, plane) for yi in y, xi in x])
        end
    end
end
