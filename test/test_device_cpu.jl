using Test, DataInterpolationsND, KernelAbstractions, Adapt
include("device_cases.jl")
@test Base.get_extension(DataInterpolationsND, :DataInterpolationsNDKernelAbstractionsExt) !== nothing
device_batch_cases(identity; backend = KernelAbstractions.CPU())

@testset "Large unstructured vector batch" begin
    q = repeat([-0.125, 0.25, 0.75, 1.125], 16384)
    dim = LinearInterpolationDimension([0.0, 1.0]; t_eval = q)
    u = [1.0 5.0; 3.0 15.0]
    itp = NDInterpolation(cat(u, 2u; dims = 3), (dim, dim))
    points = 1 .+ 6q .+ 8q .^ 2
    @test eval_unstructured(itp) ≈ hcat(points, 2points)
    @test eval_unstructured(itp; derivative_orders = (1, 1)) == repeat([8.0 16.0], length(q))
    # A long first axis must retain parallelism when the other axis has one query.
    other = LinearInterpolationDimension([0.0, 1.0]; t_eval = [0.5])
    thin = NDInterpolation(u, (dim, other))
    @test vec(eval_grid(thin)) ≈ 3 .+ 6q
    @test eval_grid(thin; derivative_orders = (1, 1)) == fill(8.0, length(q), 1)

end

struct WrappedBits <: AbstractVector{Bool}
    data::BitVector
end
Base.size(a::WrappedBits) = size(a.data)
Base.getindex(a::WrappedBits, i::Int) = a.data[i]
Base.setindex!(a::WrappedBits, v, i::Int) = (a.data[i] = v)
Base.parent(a::WrappedBits) = a.data
KernelAbstractions.get_backend(::WrappedBits) = CPU()

@testset "Packed and wrapped destinations" begin
    if Threads.nthreads() < 2
        @test_skip Threads.nthreads() >= 2
    end
    dim = ConstantInterpolationDimension([0.0, 1.0]; t_eval = ones(65538))
    itp = NDInterpolation([true, true], dim)
    for output in (falses(65538), view(falses(65538), :), WrappedBits(falses(65538)))
        for evaluate! in (eval_grid!, eval_unstructured!)
            fill!(output, false)
            @test evaluate!(output, itp) === output
            @test all(output)
        end
    end
    small = NDInterpolation([false, true], ConstantInterpolationDimension([0.0, 1.0]; t_eval = [0.0, 1.0]))
    for evaluate! in (eval_grid!, eval_unstructured!)
        output = WrappedBits(falses(2))
        @test evaluate!(output, small) === output
        @test collect(output) == [false, true]
    end
end

@testset "Warmed vector analytical batches" begin
    q = collect(range(0.0, 1.0; length = 129))
    dim = LinearInterpolationDimension([0.0, 1.0]; t_eval = q)
    values = [Float32(c * (1 + 2x + 3y + 4x*y)) for x in (0, 1), y in (0, 1), c in 1:3]
    itp = NDInterpolation(values, (dim, dim))
    grid = zeros(Float32, 129, 129, 3)
    points = zeros(Float32, 129, 3)
    for _ in 1:5
        @test eval_grid!(grid, itp) ≈ [c * (1 + 2x + 3y + 4x*y) for x in q, y in q, c in 1:3]
        @test eval_unstructured!(points, itp) ≈ [c * (1 + 5x + 4x*x) for x in q, c in 1:3]
    end
end

@testset "Validation precedes writes" begin
    a = LinearInterpolationDimension([0.0, 1.0]; t_eval = [0.5])
    b = LinearInterpolationDimension([0.0, 1.0]; t_eval = [0.25, 0.75])
    itp = NDInterpolation(ones(2, 2), (a, b))
    for (evaluate!, out) in ((eval_grid!, fill(-99.0, 2, 2)), (eval_unstructured!, fill(-99.0, 2)))
        @test_throws AssertionError evaluate!(out, itp)
        @test all(==(-99.0), out)
    end
end

struct ShiftedOutput{T,N} <: AbstractArray{T,N}
    data::Array{T,N}
end
Base.size(a::ShiftedOutput) = size(a.data)
Base.axes(a::ShiftedOutput) = map(n -> 0:(n-1), size(a))
Base.getindex(a::ShiftedOutput{T,N}, indices::Vararg{Int,N}) where {T,N} =
    a.data[map(i -> i + 1, indices)...]
Base.setindex!(a::ShiftedOutput{T,N}, value, indices::Vararg{Int,N}) where {T,N} =
    (a.data[map(i -> i + 1, indices)...] = value)
@testset "Reject offset axes before writes" begin
    dim = LinearInterpolationDimension([0.0, 1.0]; t_eval = [0.25, 0.75])
    itp = NDInterpolation([1.0, 2.0], dim)
    for evaluate! in (eval_grid!, eval_unstructured!)
        output = ShiftedOutput(fill(-99.0, 2))
        @test_throws ArgumentError evaluate!(output, itp)
        @test output.data == [-99.0, -99.0]
    end
end

@testset "Independent destination writes" begin
    independent = DataInterpolationsND.independent_writes
    bits = falses(65538)
    for output in (bits, view(bits, :), WrappedBits(bits), reinterpret(UInt8, zeros(UInt64, 2)),
            view(zeros(2), [1, 1]), view(zeros(2), StepRangeLen(1, 0, 2)),
            reshape(view(bits, :), 2, :), PermutedDimsArray(reshape(bits, 2, :), (2, 1)))
        @test !independent(output)
    end
    dense = zeros(4, 4)
    for output in (zeros(2), view(dense, :, 2:3), reshape(view(dense, :), 2, :),
            PermutedDimsArray(dense, (2, 1)), view(PermutedDimsArray(dense, (2, 1)), 1:2, :))
        @test independent(output)
    end
end

@testset "Injective destination wrappers" begin
    q = collect(range(0.0, 1.0; length = 256))
    dim = LinearInterpolationDimension([0.0, 1.0]; t_eval = q)
    itp = NDInterpolation([1.0 5.0; 3.0 7.0], (dim, dim))
    for output in (view(zeros(258, 258), 2:257, 2:257),
            PermutedDimsArray(zeros(256, 256), (2, 1)),
            reshape(view(zeros(65536), :), 256, 256))
        @test eval_grid!(output, itp) === output
        @test output ≈ [1 + 2x + 4y for x in q, y in q]
    end
    for output in (view(zeros(258), 2:257), reshape(view(zeros(256), :), 256))
        @test eval_unstructured!(output, itp) === output
        @test output ≈ 1 .+ 6q
    end
end

@testset "Small packed backend cost" begin
    bits = falses(2)
    @test DataInterpolationsND.execution_backend(bits) isa DataInterpolationsND.CPUBackend
    itp = NDInterpolation([false, true], ConstantInterpolationDimension([0.0, 1.0]; t_eval = [0.0, 1.0]))
    for evaluate! in (eval_grid!, eval_unstructured!)
        evaluate!(bits, itp)
        @test (@allocated evaluate!(bits, itp)) == 0
        @test bits == [false, true]
    end
end
