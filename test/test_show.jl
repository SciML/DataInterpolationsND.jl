using Adapt
using DataInterpolationsND
using Test

# A module that only imports the package: `repr`s must resolve there.
module ImportOnlyNURBSWeights
import DataInterpolationsND
end

# Stand-in for adapted/GPU storage (e.g. under `CUDA.allowscalar(false)`):
# size works, scalar `getindex` throws. Calls are counted so the tests can
# assert display never attempts one.
const NOSCALAR_GETINDEX_CALLS = Ref(0)
struct NoScalarVector{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::NoScalarVector) = size(v.data)
function Base.getindex(v::NoScalarVector, ::Int)
    NOSCALAR_GETINDEX_CALLS[] += 1
    return error("Scalar indexing is disallowed")
end

# `Adapt.adapt` into the stand-in, so dimensions are exercised through the
# same adaptation path that moves real storage onto a device. The element
# type is preserved per array (grids stay `Float64`, index vectors stay
# `Int`).
function Adapt.adapt_structure(
        ::Type{NoScalarVector{T}}, xs::AbstractVector{S}
    ) where {T, S}
    return NoScalarVector{S}(collect(S, xs))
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
        # Each dimension type is built on the CPU, moved onto the stand-in
        # storage through `Adapt.adapt` (the path real device storage takes),
        # then displayed. Display must not attempt a single scalar read: the
        # point count and extrapolation details print, the endpoint range
        # does not.
        dims = (
            LinearInterpolationDimension([0.0, 1.0, 2.0]),
            ConstantInterpolationDimension([0.0, 1.0, 2.0]; left = false),
            BSplineInterpolationDimension(
                [0.0, 1.0], 2; t_eval = [-1.0, 2.0],
                extrapolation = DataInterpolationsND.ExtrapolationType.Constant,
            ),
        )
        for dim in dims
            adapted = Adapt.adapt(NoScalarVector{Float64}, dim)
            NOSCALAR_GETINDEX_CALLS[] = 0
            str = sprint(show, adapted)
            @test NOSCALAR_GETINDEX_CALLS[] == 0
            @test occursin(
                "$(nameof(typeof(adapted))) with $(length(adapted.t)) points",
                str,
            )
            @test !occursin("[0.0, 2.0]", str)
            NOSCALAR_GETINDEX_CALLS[] = 0
            str_plain = sprint(show, MIME("text/plain"), adapted)
            @test NOSCALAR_GETINDEX_CALLS[] == 0
            @test occursin(
                "$(nameof(typeof(adapted))) with $(length(adapted.t)) points",
                str_plain,
            )
        end

        # The enclosing interpolation shows the adapted dimension the same way.
        itp = NDInterpolation(
            [1.0, 2.0, 3.0], LinearInterpolationDimension([0.0, 1.0, 2.0])
        )
        adapted_itp = Adapt.adapt(NoScalarVector{Float64}, itp)
        NOSCALAR_GETINDEX_CALLS[] = 0
        str = sprint(show, MIME("text/plain"), adapted_itp)
        @test NOSCALAR_GETINDEX_CALLS[] == 0
        @test occursin(
            "dim 1: LinearInterpolationDimension with 3 points", str
        )
        @test occursin("extrapolation: Linear", str)
    end

    @testset "NURBSWeights repr round-trips" begin
        # The default `show` qualifies the constructor with its module, so
        # the repr round-trips even in a module that only imports the
        # package — for vector, matrix, and range weights alike.
        for weights in (
                [1.0, 2.0, 1.0], [1.0 2.0; 3.0 4.0], 0.0:0.5:1.0,
            )
            w = NURBSWeights(weights)
            rt = Base.eval(
                ImportOnlyNURBSWeights, Meta.parse(sprint(show, w))
            )
            @test rt.weights == weights
        end
        @test sprint(show, MIME("text/plain"), NURBSWeights([1.0, 2.0, 1.0])) ==
            "NURBSWeights with weights: 3-element Vector{Float64}"
    end
end
