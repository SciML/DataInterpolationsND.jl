using DataInterpolationsND
using Test

# Stand-in for adapted/GPU storage (e.g. under `CUDA.allowscalar(false)`):
# size works, scalar `getindex` throws.
struct NoScalarVector{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::NoScalarVector) = size(v.data)
function Base.getindex(::NoScalarVector, ::Int)
    return error("Scalar indexing is disallowed")
end

@testset "Pretty printing" begin
    @testset "1D linear interpolation" begin
        t = [0.0, 1.0, 2.0, 3.0]
        u = [123.456, 234.567, 345.678, 456.789]
        itp = NDInterpolation(u, LinearInterpolationDimension(t))

        str = sprint(show, MIME("text/plain"), itp)
        @test occursin("NDInterpolation with 1 interpolation dimension", str)
        @test occursin("u: 4-element Vector{Float64}", str)
        @test occursin(
            "dim 1: LinearInterpolationDimension with 4 points in [0.0, 3.0], " *
                "extrapolation: Linear",
            str
        )
        # The data values themselves are not dumped
        @test !occursin("123.456", str)
        @test !occursin("234.567", str)

        # Compact single-line show
        one_line = sprint(show, itp)
        @test !occursin('\n', one_line)
        @test one_line == "NDInterpolation with 1 interpolation dimension, " *
            "u: 4-element Vector{Float64}"
    end

    @testset "2D mixed dimensions, array-valued u" begin
        dim1 = LinearInterpolationDimension([0.0, 1.0, 2.0, 3.0])
        dim2 = ConstantInterpolationDimension([0.0, 1.0, 2.0]; left = false)
        itp = NDInterpolation(rand(4, 3, 2), (dim1, dim2))

        str = sprint(show, MIME("text/plain"), itp)
        @test occursin("NDInterpolation with 2 interpolation dimensions", str)
        @test occursin("u: 4×3×2 Array{Float64, 3}", str)
        @test occursin(
            "dim 1: LinearInterpolationDimension with 4 points in [0.0, 3.0], " *
                "extrapolation: Linear",
            str
        )
        @test occursin(
            "dim 2: ConstantInterpolationDimension with 3 points in [0.0, 2.0], " *
                "left: false, extrapolation: Constant",
            str
        )
        # No cache line for the default empty cache
        @test !occursin("cache:", str)

        # A dimension on its own prints the same one-liner
        @test sprint(show, MIME("text/plain"), dim2) ==
            "ConstantInterpolationDimension with 3 points in [0.0, 2.0], " *
            "left: false, extrapolation: Constant"
        @test sprint(show, dim2) == sprint(show, MIME("text/plain"), dim2)
    end

    @testset "BSpline dimension and NURBS cache" begin
        dim = BSplineInterpolationDimension(
            [0.0, 1.0], 2; t_eval = [-1.0, 2.0],
            extrapolation = ExtrapolationType.Constant
        )
        itp = NDInterpolation(
            [2.0, 4.0, 7.0], dim; cache = NURBSWeights([1.0, 2.0, 1.0])
        )

        str = sprint(show, MIME("text/plain"), itp)
        @test occursin(
            "dim 1: BSplineInterpolationDimension with 2 points in [0.0, 1.0], " *
                "degree 2, extrapolation: Constant",
            str
        )
        @test occursin("cache: NURBSWeights with weights: 3-element Vector{Float64}", str)

        @test sprint(show, MIME("text/plain"), dim) ==
            "BSplineInterpolationDimension with 2 points in [0.0, 1.0], " *
            "degree 2, extrapolation: Constant"
    end

    @testset "Single-point dimension" begin
        dim = LinearInterpolationDimension([1.5])
        itp = NDInterpolation([9.9], dim)
        str = sprint(show, MIME("text/plain"), itp)
        @test occursin(
            "LinearInterpolationDimension with 1 points in [1.5, 1.5]", str
        )
        @test !occursin("9.9", str)
    end

    @testset "Empty grids" begin
        for dim in (
                LinearInterpolationDimension(Float64[]),
                ConstantInterpolationDimension(Float64[]),
            )
            @test occursin("with 0 points", sprint(show, dim))
            @test occursin(
                "with 0 points", sprint(show, MIME("text/plain"), dim)
            )
        end
        itp = NDInterpolation(
            Float64[], LinearInterpolationDimension(Float64[])
        )
        str = sprint(show, MIME("text/plain"), itp)
        @test occursin(
            "dim 1: LinearInterpolationDimension with 0 points", str
        )
    end

    @testset "Storage without host scalar reads" begin
        t = NoScalarVector{Float64}([0.0, 1.0, 2.0])
        # Inner constructor with `validate = false`: validation would read
        # the grid, exactly as adapting a built dimension skips it.
        dim = LinearInterpolationDimension(
            t, Float64[], Int[], DataInterpolationsND.ExtrapolationType.Linear;
            validate = false,
        )
        str = sprint(show, dim)
        @test occursin("LinearInterpolationDimension with 3 points", str)
        @test occursin("extrapolation: Linear", str)
        @test !occursin("[0.0, 2.0]", str)

        itp = NDInterpolation([1.0, 2.0, 3.0], dim)
        str = sprint(show, MIME("text/plain"), itp)
        @test occursin("dim 1: LinearInterpolationDimension with 3 points", str)
    end

    @testset "NURBSWeights repr round-trips" begin
        w = NURBSWeights([1.0, 2.0, 1.0])
        @test sprint(show, w) == "NURBSWeights([1.0, 2.0, 1.0])"
        @test eval(Meta.parse(sprint(show, w))).weights == [1.0, 2.0, 1.0]
        @test sprint(show, MIME("text/plain"), w) ==
            "NURBSWeights with weights: 3-element Vector{Float64}"
    end
end
