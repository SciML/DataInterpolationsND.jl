using Test, DataInterpolationsND

struct CountedControls{T, N} <: AbstractArray{T, N}
    data::Array{T, N}
    reads::Base.RefValue{Int}
end
Base.size(a::CountedControls) = size(a.data)
Base.IndexStyle(::Type{<:CountedControls}) = IndexLinear()
function Base.getindex(a::CountedControls, i::Int)
    a.reads[] += 1
    return a.data[i]
end
Base.similar(a::CountedControls, ::Type{T}) where {T} = similar(a.data, T)
Base.similar(a::CountedControls, ::Type{T}, dims::Dims) where {T} = similar(a.data, T, dims)

@testset "Grid coefficients are reused" begin
    reads = Ref(0)
    data = CountedControls([Float64(i - 1) for i in 1:4, j in 1:4], reads)
    counts = Int[]
    for n in (100, 200)
        d = BSplineInterpolationDimension([0.0, 1.0], 3; t_eval = collect(range(0, 1; length = n)), max_derivative_order_eval = 1)
        a = NDInterpolation(data, (d, d))
        reads[] = 0
        result = eval_grid(a; derivative_orders = (1, 0))
        push!(counts, reads[])
        @test all(x -> isapprox(x, 3; rtol = 1.0e-12), result)
    end
    @test counts[1] > 0
    @test counts[1] == counts[2]
end

@testset "Cached tensor derivative accuracy" begin
    for T in (Float32, Float64), p in (3, 7), n in 1:3
        side = (32, 16, 12)[n]
        q = collect(range(T(0.05), T(0.95); length = side))
        d = BSplineInterpolationDimension(T[0, 1], p; t_eval = q, max_derivative_order_eval = 1)
        u = [T(100 + prod(Tuple(I) .- 1)) for I in CartesianIndices(ntuple(_ -> p + 1, n))]
        first = ntuple(i -> Int(i == 1), n)
        for orders in (n == 1 ? (first,) : (first, ntuple(_ -> 1, n)))
            expected = [
                T(p^n) * prod(i -> orders[i] == 0 ? q[I[i]] : one(T), 1:n)
                    for I in CartesianIndices(ntuple(_ -> side, n))
            ]
            for vector in (false, true)
                data = vector ? cat(u, 2u; dims = n + 1) : u
                a = NDInterpolation(data, ntuple(_ -> d, n))
                reference = vector ? cat(expected, 2expected; dims = n + 1) : expected
                actual = eval_grid(a; derivative_orders = orders)
                @test actual ≈ reference rtol = 32eps(T)
                @test eltype(actual) === T
                @test data == (vector ? cat(u, 2u; dims = n + 1) : u)
            end
        end
    end
end
