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

# Index vector whose scalar reads can be switched off after a view over it
# is built: view construction itself bounds-checks the indices, so the
# reads are disabled only once the view exists.
const INDEX_READS_ALLOWED = Ref(true)
struct NoScalarIndexVector <: AbstractVector{Int}
    data::Vector{Int}
end
Base.size(v::NoScalarIndexVector) = size(v.data)
function Base.getindex(v::NoScalarIndexVector, i::Int)
    INDEX_READS_ALLOWED[] || error("Scalar indexing disallowed on index vector")
    return v.data[i]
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

# Wrapper that forbids scalar reads but exposes its CPU parent: parent
# readability must not be taken as proof the wrapper itself is readable.
const RESTRICTED_GETINDEX_CALLS = Ref(0)
struct RestrictedWrapper{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(w::RestrictedWrapper) = size(w.data)
Base.parent(w::RestrictedWrapper) = w.data
function Base.getindex(w::RestrictedWrapper, ::Int)
    RESTRICTED_GETINDEX_CALLS[] += 1
    return error("Scalar indexing is disallowed")
end
function Adapt.adapt_structure(
        ::Type{RestrictedWrapper{T}}, xs::AbstractVector{S}
    ) where {T, S}
    return RestrictedWrapper{S}(collect(S, xs))
end

# Wrapper whose `parent` is not an `AbstractArray` at all: display must
# fall back to the point count instead of throwing in the readability check.
struct TupleParentVector <: AbstractVector{Float64}
    data::Tuple{Float64, Float64, Float64}
end
Base.size(v::TupleParentVector) = (3,)
Base.parent(v::TupleParentVector) = v.data
Base.getindex(v::TupleParentVector, i::Int) = v.data[i]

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
            "LinearInterpolationDimension with 1 point in [1.5, 1.5]", str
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
        # does not. The expected strings are the fixtures' known values,
        # not values derived from the adapted object.
        dims = (
            (
                LinearInterpolationDimension([0.0, 1.0, 2.0]),
                "LinearInterpolationDimension with 3 points",
                "[0.0, 2.0]",
            ),
            (
                ConstantInterpolationDimension([0.0, 1.0, 2.0]; left = false),
                "ConstantInterpolationDimension with 3 points",
                "[0.0, 2.0]",
            ),
            (
                BSplineInterpolationDimension(
                    [0.0, 1.0], 2; t_eval = [-1.0, 2.0],
                    extrapolation = DataInterpolationsND.ExtrapolationType.Constant,
                ),
                "BSplineInterpolationDimension with 2 points",
                "[0.0, 1.0]",
            ),
        )
        for (dim, expected, forbidden) in dims
            adapted = Adapt.adapt(NoScalarVector{Float64}, dim)
            NOSCALAR_GETINDEX_CALLS[] = 0
            str = sprint(show, adapted)
            @test NOSCALAR_GETINDEX_CALLS[] == 0
            @test occursin(expected, str)
            @test !occursin(forbidden, str)
            NOSCALAR_GETINDEX_CALLS[] = 0
            str_plain = sprint(show, MIME("text/plain"), adapted)
            @test NOSCALAR_GETINDEX_CALLS[] == 0
            @test occursin(expected, str_plain)
            @test !occursin(forbidden, str_plain)
        end

        # A wrapper that forbids scalar reads but exposes its CPU parent:
        # parent readability proves nothing about the wrapper's own
        # `getindex`, so display must not attempt a read here either.
        for (dim, expected, forbidden) in dims
            adapted = Adapt.adapt(RestrictedWrapper{Float64}, dim)
            RESTRICTED_GETINDEX_CALLS[] = 0
            str = sprint(show, adapted)
            @test RESTRICTED_GETINDEX_CALLS[] == 0
            @test occursin(expected, str)
            @test !occursin(forbidden, str)
            RESTRICTED_GETINDEX_CALLS[] = 0
            str_plain = sprint(show, MIME("text/plain"), adapted)
            @test RESTRICTED_GETINDEX_CALLS[] == 0
            @test occursin(expected, str_plain)
            @test !occursin(forbidden, str_plain)
        end

        # A view is only as readable as its indices: this dimension sits
        # over a view whose parent is a CPU array but whose index vector
        # disallows scalar reads. Display must not attempt to read the
        # index vector either, so no endpoint range prints — any read
        # throws, so a successful display proves zero reads. (The dimension
        # is built with validation off, as a precomputed-indices
        # construction would: validation itself reads the endpoints.)
        idx = NoScalarIndexVector([1, 2, 3])
        t_view = view([0.0, 1.0, 2.0], idx)
        dim_view = LinearInterpolationDimension(
            t_view, Float64[], Int[],
            DataInterpolationsND.ExtrapolationType.Linear; validate = false
        )
        INDEX_READS_ALLOWED[] = false
        try
            str = sprint(show, dim_view)
            @test occursin("LinearInterpolationDimension with 3 points", str)
            @test !occursin("[0.0, 2.0]", str)
            str_plain = sprint(show, MIME("text/plain"), dim_view)
            @test occursin("LinearInterpolationDimension with 3 points", str_plain)
            @test !occursin("[0.0, 2.0]", str_plain)
        finally
            INDEX_READS_ALLOWED[] = true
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

        restricted_itp = Adapt.adapt(RestrictedWrapper{Float64}, itp)
        RESTRICTED_GETINDEX_CALLS[] = 0
        str = sprint(show, MIME("text/plain"), restricted_itp)
        @test RESTRICTED_GETINDEX_CALLS[] == 0
        @test occursin(
            "dim 1: LinearInterpolationDimension with 3 points", str
        )
        @test !occursin("[0.0, 2.0]", str)

        # A wrapper whose `parent` returns a non-`AbstractArray` (a Tuple)
        # must display the point count only, not throw.
        dim_tuple = LinearInterpolationDimension(
            TupleParentVector((0.0, 1.0, 2.0)), Float64[], Int[],
            DataInterpolationsND.ExtrapolationType.Linear; validate = false
        )
        str = sprint(show, dim_tuple)
        @test occursin("LinearInterpolationDimension with 3 points", str)
        @test !occursin("[0.0, 2.0]", str)
        str_plain = sprint(show, MIME("text/plain"), dim_tuple)
        @test occursin("LinearInterpolationDimension with 3 points", str_plain)
        @test !occursin("[0.0, 2.0]", str_plain)

        # A reshaped array is an unknown wrapper to the readability
        # check, so it also reports the point count only. (Reshaping a
        # plain `Array` returns the array itself, so reshape a view to
        # get a genuine reshaped wrapper.)
        t_reshaped = reshape(view([0.0 1.0 2.0; 9.0 9.0 9.0], 1:1, :), 3)
        dim_reshaped = LinearInterpolationDimension(
            t_reshaped, Float64[], Int[],
            DataInterpolationsND.ExtrapolationType.Linear; validate = false
        )
        str = sprint(show, dim_reshaped)
        @test occursin("LinearInterpolationDimension with 3 points", str)
        @test !occursin("[0.0, 2.0]", str)
        str_plain = sprint(show, MIME("text/plain"), dim_reshaped)
        @test occursin("LinearInterpolationDimension with 3 points", str_plain)
        @test !occursin("[0.0, 2.0]", str_plain)
    end

    @testset "Display respects :limit for large views" begin
        # `summary` on a view prints its whole index list and ignores
        # `:limit` — a 20,000-element gather view used to produce
        # ~140,000 bytes of `text/plain` output. The header must stay
        # bounded.
        u = view(rand(20_000), collect(1:20_000))
        itp = NDInterpolation(u, LinearInterpolationDimension(collect(0.0:19_999.0)))
        str = sprint(show, MIME("text/plain"), itp; context = :limit => true)
        @test length(str) < 1_000
        @test occursin("20000-element", str)
        str_w = sprint(
            show, MIME("text/plain"), NURBSWeights(u); context = :limit => true
        )
        @test length(str_w) < 1_000
        @test occursin("20000-element", str_w)
    end

    @testset "NURBSWeights repr round-trips" begin
        # The default `show` qualifies the constructor with its module, so
        # the repr round-trips even in a module that only imports the
        # package — for vector, matrix, and range weights alike.
        for weights in (
                [1.0, 2.0, 1.0], [1.0 2.0; 3.0 4.0], 0.0:0.5:1.0,
            )
            w = NURBSWeights(weights)
            # The repr must resolve in the import-only receiver's namespace
            # even when this file is run directly from `Main` (where the
            # constructor name is visible unqualified): pass the receiver
            # as the `:module` context so the qualifier is never dropped.
            rt = Base.eval(
                ImportOnlyNURBSWeights,
                Meta.parse(
                    sprint(show, w; context = :module => ImportOnlyNURBSWeights)
                ),
            )
            @test rt.weights == weights
        end
        @test sprint(show, MIME("text/plain"), NURBSWeights([1.0, 2.0, 1.0])) ==
            "NURBSWeights with weights: 3-element Vector{Float64}"
    end
end
