using DataInterpolationsND
using DataInterpolationsND: ExtrapolationError, get_n_basis_functions
using Adapt
using GPUArraysCore
using KernelAbstractions
using Random
using Test

const ET = ExtrapolationType

# The array type of the backend to test with. `GPU_BACKEND` selects "CUDA", "AMDGPU" or
# "JLArrays" (a CPU stand-in that runs the same device code paths); an explicitly
# requested backend that is unknown, not installed or not functional is an error. By
# default the first installed and functional GPU backend is used, and the tests are
# skipped if there is none. CUDA uses this directory's environment; JLArrays uses the
# separate jlarrays environment, selected by the GPU group when explicitly requested.
# AMDGPU can be added to run on AMD GPUs. "CPU" runs the same assertions with Arrays.
const BACKENDS = (
    (package = "CUDA", array_type = :CuArray, functional = :functional),
    (package = "AMDGPU", array_type = :ROCArray, functional = :functional),
    (package = "JLArrays", array_type = :JLArray, functional = nothing),
)

function load_array_type(backend; required)
    if Base.find_package(backend.package) === nothing
        required && error("GPU_BACKEND=$(backend.package) is not installed in the GPU test environment")
        return nothing
    end
    mod = Base.require(Main, Symbol(backend.package))
    if !(isnothing(backend.functional) || Base.invokelatest(getproperty(mod, backend.functional)))
        required && error("GPU_BACKEND=$(backend.package) is not functional")
        return nothing
    end
    return getproperty(mod, backend.array_type)
end

function select_array_type(requested)
    requested == "CPU" && return Array
    if !isempty(requested)
        index = findfirst(backend -> backend.package == requested, BACKENDS)
        isnothing(index) && error(
            "Unknown GPU_BACKEND=$requested, expected one of $(join(map(b -> b.package, BACKENDS), ", "))"
        )
        return load_array_type(BACKENDS[index]; required = true)
    end
    for backend in BACKENDS
        backend.package == "JLArrays" && continue
        array_type = load_array_type(backend; required = false)
        isnothing(array_type) || return array_type
    end
    return nothing
end

const AT = select_array_type(get(ENV, "GPU_BACKEND", ""))

evaluate(itp, derivative_orders, t...) = itp(t...; derivative_orders)

# GPU back-ends contract multiply-add pairs into FMA instructions, which the CPU does not,
# so the results can differ in the last bits. NaN (derivatives of constant interpolation
# at grid points) must occur at the same positions.
function matches_cpu(out_gpu, out_cpu; scale = maximum(abs, out_cpu[.!isnan.(out_cpu)]; init = 0.0))
    out_gpu = Array(out_gpu)
    isequal(isnan.(out_gpu), isnan.(out_cpu)) || return false
    finite = .!isnan.(out_cpu)
    # Extrapolated values can grow beyond the controls; retain their output scale too.
    scale = max(scale, maximum(abs, out_cpu[finite]; init = 0.0))
    return maximum(abs, out_gpu[finite] - out_cpu[finite]; init = 0.0) ≤
        64 * eps(scale)
end

function matches_cpu(out_gpu, out_cpu, interp; derivative_orders = ntuple(_ -> 0, length(interp.interp_dims)))
    # Derivatives are differences of controls divided by knot spans. Their rounding
    # scale survives cancellation in the output (for example a zero mixed partial).
    scale = maximum(abs, Array(interp.u); init = 0.0)
    for (dim, order) in zip(interp.interp_dims, derivative_orders)
        iszero(order) && continue
        degree = dim isa BSplineInterpolationDimension ? dim.degree : 1
        spacing = minimum(diff(Array(dim.t)))
        scale *= (2degree / spacing)^order
    end
    return matches_cpu(out_gpu, out_cpu; scale)
end

@testset "CPU comparison scale" begin
    @test matches_cpu([0.5], [0.5])
    @test !matches_cpu([0.5 + 96eps(0.5)], [0.5])
    @test matches_cpu([NaN], [NaN])
    @test matches_cpu([0.0], [0.0])
    interp = NDInterpolation([0.5, 0.5], LinearInterpolationDimension([0.0, 1.0]))
    @test !matches_cpu([0.5 + 96eps(0.5)], [0.5], interp)
    @test !matches_cpu([1.0e-4], [0.0], interp; derivative_orders = (1,))
    @test matches_cpu([1.0e-15], [0.0], interp; derivative_orders = (1,))
end

# Values plus partial derivatives of order 1, mixed order 2 (order 2 in 1D) and order 3
const DERIVATIVE_ORDERS = (
    ((0,), (1,), (2,), (3,)),
    ((0, 0), (1, 0), (1, 1), (2, 1)),
    ((0, 0, 0), (0, 1, 0), (1, 0, 1), (1, 1, 1)),
)

if AT === nothing
    @info "No functional GPU backend, skipping the GPU tests"
    @test_skip false
else
    @info "Running the GPU tests with $AT"
    GPUArraysCore.allowscalar(false)

    @testset "$(N_in)D cubic BSpline" for N_in in 1:3
        rng = Xoshiro(N_in)
        bounds = ((0.0, 1.0), (-2.0, 3.0), (1.0, 4.5))[1:N_in]
        dims = map(bounds) do (lo, hi)
            # Non-uniform knots on [lo, hi]
            t = sort!(lo .+ (hi - lo) .* rand(rng, 7))
            t[1], t[end] = lo, hi
            BSplineInterpolationDimension(t, 3)
        end
        itp = NDInterpolation(rand(rng, map(get_n_basis_functions, dims)...), dims)
        # Random points in range, every knot, and one out-of-range point
        ts = map(bounds, dims) do (lo, hi), dim
            vcat(lo .+ (hi - lo) .* rand(rng, 1000), dim.t, hi + (hi - lo) / 10)
        end

        itp_gpu = adapt(AT, itp)
        ts_gpu = map(AT, ts)
        for derivative_orders in DERIVATIVE_ORDERS[N_in]
            out_gpu = evaluate.(Ref(itp_gpu), Ref(derivative_orders), ts_gpu...)
            out_cpu = evaluate.(Ref(itp), Ref(derivative_orders), ts...)
            @test matches_cpu(out_gpu, out_cpu, itp; derivative_orders)
        end
    end

    @testset "In-place B-spline batches" begin
        f(x, y) = 1.0 + 2.0x - 3.0y + 4.0x * y
        knots = [0.0, 1.0]
        xs = [0.0, 0.25, 0.75]
        ys = [1.0, 0.5, 0.25]
        knots_gpu = AT(knots)
        dims = (
            BSplineInterpolationDimension(
                knots_gpu, 1; t_eval = AT(xs), max_derivative_order_eval = 1
            ),
            BSplineInterpolationDimension(
                knots_gpu, 1; t_eval = AT(ys), max_derivative_order_eval = 1
            ),
        )
        coefficients = [f(x, y) for x in knots, y in knots]
        expected_grid = [f(x, y) for x in xs, y in ys]
        expected_points = f.(xs, ys)

        scalar_itp = NDInterpolation(AT(coefficients), dims)
        grid = similar(scalar_itp.u, size(expected_grid))
        points = similar(scalar_itp.u, size(expected_points))
        @test Array(eval_grid!(grid, scalar_itp)) == expected_grid
        @test Array(eval_unstructured!(points, scalar_itp)) == expected_points
        @test all(==(4.0), Array(eval_grid!(grid, scalar_itp; derivative_orders = (1, 1))))
        @test all(
            ==(4.0), Array(eval_unstructured!(points, scalar_itp; derivative_orders = (1, 1)))
        )

        vector_itp = NDInterpolation(AT(cat(coefficients, 2 .* coefficients .- 1; dims = 3)), dims)
        vector_grid = similar(vector_itp.u, length(xs), length(ys), 2)
        vector_points = similar(vector_itp.u, length(xs), 2)
        @test Array(eval_grid!(vector_grid, vector_itp)) ==
            cat(expected_grid, 2 .* expected_grid .- 1; dims = 3)
        @test Array(eval_unstructured!(vector_points, vector_itp)) ==
            hcat(expected_points, 2 .* expected_points .- 1)
        @test Array(eval_grid!(vector_grid, vector_itp; derivative_orders = (1, 1))) ==
            cat(fill(4.0, size(expected_grid)), fill(8.0, size(expected_grid)); dims = 3)
        @test Array(eval_unstructured!(vector_points, vector_itp; derivative_orders = (1, 1))) ==
            hcat(fill(4.0, length(xs)), fill(8.0, length(xs)))
    end

    @testset "In-place weighted spline batches" begin
        t_eval = [0.0, 0.25, 0.75, 1.0]
        dim = BSplineInterpolationDimension([0.0, 1.0], 1; t_eval)
        itp = NDInterpolation([2.0, 6.0], dim; cache = NURBSWeights([1.0, 3.0]))
        itp_gpu = adapt(AT, itp)
        @test itp_gpu.cache.weights isa AT

        out = similar(itp_gpu.u, length(t_eval))
        expected = @. (2.0 + 16.0 * t_eval) / (1.0 + 2.0 * t_eval)
        @test Array(eval_grid!(out, itp_gpu)) ≈ expected
        @test Array(eval_unstructured!(out, itp_gpu)) ≈ expected
    end

    @testset "Integer queries on floating grids ($N D, $modes)" for N in (1, 2), modes in (
                N == 1 ? (nothing, (ET.Periodic,), (ET.Reflective,)) :
                (
                    nothing, (ET.Periodic, ET.Periodic), (ET.Reflective, ET.Reflective),
                    (ET.Periodic, ET.Linear), (ET.Periodic, ET.None),
                )
            )
        for (t, xs) in (
                (Float32[0, 0.25, 0.5, 0.75, 1], [-1001, -2, 0, 1, 2, 1001]),
                (Float32[16777216, 16777220], [16777217, 16777218, 16777219, 16777220]),
            )
            dims(array) = ntuple(N) do i
                kwargs = isnothing(modes) ? (;) : (; extrapolation = modes[i])
                queries = !isnothing(modes) && modes[i] == ET.None ? clamp.(xs, Int(first(t)), Int(last(t))) : xs
                ConstantInterpolationDimension(array(t); t_eval = array(queries), kwargs...)
            end
            u = reshape(Float32.(1:(length(t)^N)), ntuple(_ -> length(t), N))
            cpu = NDInterpolation(u, dims(identity))
            gpu = NDInterpolation(AT(u), dims(AT))
            for axis in 0:N
                orders = ntuple(i -> Int(i == axis), N)
                @test isequal(Array(eval_grid(gpu; derivative_orders = orders)), eval_grid(cpu; derivative_orders = orders))
                @test isequal(Array(eval_unstructured(gpu; derivative_orders = orders)), eval_unstructured(cpu; derivative_orders = orders))
                @test isequal(
                    Array(evaluate.(Ref(gpu), Ref(orders), map(dim -> dim.t_eval, gpu.interp_dims)...)),
                    evaluate.(Ref(cpu), Ref(orders), map(dim -> dim.t_eval, cpu.interp_dims)...)
                )
            end
        end
    end

    @testset "Folded extrapolation" begin
        # Points on both sides of the grids, several periods away, and inside
        xs = [-2.35, -0.4, 0.3, 1.63, 3.33]
        ys = [2.9, -0.65, 0.45, 1.2, -1.75]

        @testset "Spline index and basis function precomputation ($modes)" for modes in (
                (ET.Periodic, ET.Reflective), (ET.Reflective, ET.Periodic),
            )
            t = [0.0, 0.4, 1.1]
            u = [sin(i) + cos(j) + 0.1i * j for i in 1:5, j in 1:4]
            dims(array, xs, ys) = (
                BSplineInterpolationDimension(
                    array(t), 3; extrapolation = modes[1], t_eval = array(xs),
                    max_derivative_order_eval = 2
                ),
                BSplineInterpolationDimension(
                    array(t), 2; extrapolation = modes[2], t_eval = array(ys),
                    max_derivative_order_eval = 2
                ),
            )
            # Constructing the dimensions from device arrays runs the index and basis
            # function kernels on the device
            itp_cpu = NDInterpolation(u, dims(identity, xs, ys))
            itp_gpu = NDInterpolation(AT(u), dims(AT, xs, ys))
            @test Array(itp_gpu.interp_dims[1].idx_eval) == itp_cpu.interp_dims[1].idx_eval
            @test matches_cpu(itp_gpu.interp_dims[2].basis_function_eval, itp_cpu.interp_dims[2].basis_function_eval)

            vector_cpu = NDInterpolation(cat(u, 2u; dims = 3), itp_cpu.interp_dims)
            vector_gpu = NDInterpolation(AT(cat(u, 2u; dims = 3)), itp_gpu.interp_dims)
            for orders in ((0, 0), (1, 0), (0, 1), (2, 1))
                @test matches_cpu(eval_grid(itp_gpu; derivative_orders = orders), eval_grid(itp_cpu; derivative_orders = orders), itp_cpu; derivative_orders = orders)
                @test matches_cpu(eval_unstructured(itp_gpu; derivative_orders = orders), eval_unstructured(itp_cpu; derivative_orders = orders), itp_cpu; derivative_orders = orders)
                @test matches_cpu(eval_grid(vector_gpu; derivative_orders = orders), eval_grid(vector_cpu; derivative_orders = orders), vector_cpu; derivative_orders = orders)
                @test matches_cpu(eval_unstructured(vector_gpu; derivative_orders = orders), eval_unstructured(vector_cpu; derivative_orders = orders), vector_cpu; derivative_orders = orders)
                # Scalar evaluation inside a kernel
                out_gpu = evaluate.(Ref(adapt(AT, itp_cpu)), Ref(orders), AT(xs), AT(ys))
                @test matches_cpu(out_gpu, evaluate.(Ref(itp_cpu), Ref(orders), xs, ys), itp_cpu; derivative_orders = orders)
            end
        end

        @testset "Reflected derivative sign" begin
            t = [0.0, 0.2, 0.5, 0.7, 1.0]
            u = [sin(3i) + cos(2j) for i in 1:5, j in 1:5]
            # Mirrored copies of `x` across the right edge, and its periodic copy
            x = [0.1, 0.35, 0.6]
            mirrored = 2.0 .- x
            dims(array, mode) = (
                LinearInterpolationDimension(array(t); extrapolation = mode, t_eval = array(vcat(x, mirrored))),
                LinearInterpolationDimension(array(t); t_eval = array(fill(0.45, 6))),
            )
            reflective = NDInterpolation(AT(u), dims(AT, ET.Reflective))
            values = Array(eval_unstructured(reflective))
            slopes = Array(eval_unstructured(reflective; derivative_orders = (1, 0)))
            other_slopes = Array(eval_unstructured(reflective; derivative_orders = (0, 1)))
            @test values[1:3] ≈ values[4:6]
            @test slopes[1:3] ≈ -slopes[4:6]
            @test other_slopes[1:3] ≈ other_slopes[4:6]
            cpu = NDInterpolation(u, dims(identity, ET.Reflective))
            @test matches_cpu(slopes, eval_unstructured(cpu; derivative_orders = (1, 0)), cpu; derivative_orders = (1, 0))

            # The same through a vector valued interpolation and through `eval_grid`
            vector = NDInterpolation(AT(cat(u, -u; dims = 3)), dims(AT, ET.Reflective))
            vector_slopes = Array(eval_grid(vector; derivative_orders = (1, 0)))
            @test vector_slopes[1:3, :, 1] ≈ -vector_slopes[4:6, :, 1]
            @test vector_slopes[:, :, 2] ≈ -vector_slopes[:, :, 1]
            @test matches_cpu(
                vector_slopes,
                eval_grid(NDInterpolation(cat(u, -u; dims = 3), cpu.interp_dims); derivative_orders = (1, 0)),
                NDInterpolation(cat(u, -u; dims = 3), cpu.interp_dims); derivative_orders = (1, 0)
            )
        end

        @testset "Periodic $Dimension" for Dimension in (
                LinearInterpolationDimension, ConstantInterpolationDimension,
            )
            t = [0.0, 0.3, 0.7, 1.0]
            u = [sin(i) + cos(j) for i in 1:4, j in 1:4]
            dims(array, xs) = (
                Dimension(array(t); extrapolation = ET.Periodic, t_eval = array(xs)),
                Dimension(array(t); extrapolation = ET.Periodic, t_eval = array(ys)),
            )
            itp_gpu = NDInterpolation(AT(u), dims(AT, xs))
            itp_cpu = NDInterpolation(u, dims(identity, xs))
            @test Array(itp_gpu.interp_dims[1].idx_eval) == itp_cpu.interp_dims[1].idx_eval
            for orders in ((0, 0), (1, 0), (1, 1))
                @test matches_cpu(eval_grid(itp_gpu; derivative_orders = orders), eval_grid(itp_cpu; derivative_orders = orders), itp_cpu; derivative_orders = orders)
                @test matches_cpu(eval_unstructured(itp_gpu; derivative_orders = orders), eval_unstructured(itp_cpu; derivative_orders = orders), itp_cpu; derivative_orders = orders)
            end
            # One period apart along the first axis
            shifted = NDInterpolation(AT(u), dims(AT, xs .+ 1.0))
            @test Array(eval_grid(shifted)) ≈ Array(eval_grid(itp_gpu))
        end

        @testset "Integer grids ($mode)" for mode in (ET.Linear, ET.Periodic, ET.Reflective)
            # Integer folding must compile without 128-bit integers
            for (t, xs) in (([0, 3, 7, 10], [-13, 0, 5, 52]), (Bool[false, true], [-3, 0, 1, 4]))
                u = Float64.(1:length(t)) .^ 2
                itp_cpu = NDInterpolation(u, LinearInterpolationDimension(t; extrapolation = mode, t_eval = xs))
                itp_gpu = NDInterpolation(AT(u), LinearInterpolationDimension(AT(t); extrapolation = mode, t_eval = AT(xs)))
                for orders in ((0,), (1,))
                    @test Array(eval_grid(itp_gpu; derivative_orders = orders)) == eval_grid(itp_cpu; derivative_orders = orders)
                    @test Array(eval_unstructured(itp_gpu; derivative_orders = orders)) == eval_unstructured(itp_cpu; derivative_orders = orders)
                end
                @test Array(evaluate.(Ref(adapt(AT, itp_cpu)), Ref((0,)), AT(xs))) == [itp_cpu(x) for x in xs]
            end
            # Integer knots in the basis function recursion, including queries far outside
            t = [0, 3, 7, 10]
            xs = [typemin(Int64), -13, 0, 5, 52, typemax(Int64)]
            spline(array) = NDInterpolation(
                array(Float64.(1:5)),
                BSplineInterpolationDimension(array(t), 2; extrapolation = mode, t_eval = array(xs), max_derivative_order_eval = 1)
            )
            for orders in ((0,), (1,))
                @test matches_cpu(eval_grid(spline(AT); derivative_orders = orders), eval_grid(spline(identity); derivative_orders = orders), spline(identity); derivative_orders = orders)
            end
            @test matches_cpu(evaluate.(Ref(adapt(AT, spline(identity))), Ref((0,)), AT(xs)), [spline(identity)(x) for x in xs], spline(identity))
        end

        @testset "None checks multi-point queries on the host" begin
            t = [0.0, 0.5, 1.0]
            dims(array, xs) = (
                LinearInterpolationDimension(array(t); extrapolation = ET.None, t_eval = array(xs)),
                LinearInterpolationDimension(array(t); t_eval = array(fill(0.5, length(xs)))),
            )
            u = AT([1.0 2.0 3.0; 4.0 5.0 6.0; 7.0 8.0 9.0])
            inside = NDInterpolation(u, dims(AT, [0.0, 0.25, 1.0]))
            @test Array(eval_unstructured(inside)) ≈ [2.0, 3.5, 8.0]
            @test Array(eval_grid(inside; derivative_orders = (1, 0))) ≈ fill(6.0, 3, 3)
            below = NDInterpolation(u, dims(AT, [0.25, -0.1]))
            @test_throws ExtrapolationError(1, true) eval_unstructured(below)
            above = NDInterpolation(u, dims(AT, [1.5, 0.25]))
            @test_throws ExtrapolationError(1, false) eval_grid(above)
            for xs in ([NaN, 2.0], [2.0, NaN], [NaN, -1.0], [-1.0, NaN])
                invalid = NDInterpolation(u, dims(AT, xs))
                error = ExtrapolationError(1, any(<(0), xs))
                @test_throws error eval_grid(invalid)
                @test_throws error eval_unstructured(invalid)
                for (evaluate!, shape) in ((eval_grid!, (2, 2)), (eval_unstructured!, (2,)))
                    out = AT(fill(123.0, shape))
                    @test_throws error evaluate!(out, invalid)
                    @test Array(out) == fill(123.0, shape)
                end
            end
        end
    end
end
