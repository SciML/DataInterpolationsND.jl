using DataInterpolationsND, Random, Serialization

# Run in separate main/head processes with the same seed; compare the serialized
# outputs with isequal before interpreting the timing table.
function scalar_sum(interp, queries)
    total = 0.0
    for point in zip(queries...)
        total += interp(point...)
    end
    return total
end

function derivative_sum(interp, queries, orders)
    total = 0.0
    for point in zip(queries...)
        total += interp(point...; derivative_orders = orders)
    end
    return total
end

function measure(f)
    f()
    elapsed = @elapsed f()
    repetitions = clamp(ceil(Int, 0.002 / max(elapsed, 1.0e-9)), 1, 10000)
    samples = Float64[]
    sink = 0.0
    for _ in 1:51
        start = time_ns()
        for _ in 1:repetitions
            sink += f()
        end
        push!(samples, (time_ns() - start) / repetitions)
    end
    return minimum(samples), @allocated(f()), sink
end

function benchmark(output)
    rng = Xoshiro(123)
    results = Any[]
    println("case,operation,ns,bytes")
    for (name, N, kind) in (
            ("linear1", 1, :linear), ("constant1", 1, :constant),
            ("spline1", 1, :spline), ("linear2", 2, :linear), ("spline2", 2, :spline),
        )
        t = collect(range(0.0, 3.0; length = 9))
        queries = ntuple(_ -> collect(range(-0.5, 3.5; length = N == 1 ? 1000 : 37)), N)
        dims = map(queries) do xs
            kind == :spline && return BSplineInterpolationDimension(t, 3; t_eval = xs, max_derivative_order_eval = 1)
            kind == :constant && return ConstantInterpolationDimension(t; t_eval = xs)
            return LinearInterpolationDimension(t; t_eval = xs)
        end
        sizes = map(dim -> kind == :spline ? length(t) + 2 : length(t), dims)
        interp = NDInterpolation(randn(rng, sizes...), dims)
        grid = zeros(map(length, queries)...)
        points = zeros(length(first(queries)))
        orders = ntuple(i -> Int(i == 1), N)
        for (operation, f) in (
                ("grid", () -> (eval_grid!(grid, interp); last(grid))),
                ("unstructured", () -> (eval_unstructured!(points, interp); last(points))),
                ("scalar", () -> scalar_sum(interp, queries)),
                ("derivative", () -> derivative_sum(interp, queries, orders)),
            )
            ns, bytes, sink = measure(f)
            println(name, ',', operation, ',', ns, ',', bytes)
            isnan(sink) && kind != :constant && error("Unexpected NaN")
        end
        push!(
            results, (
                copy(eval_grid!(grid, interp)), copy(eval_unstructured!(points, interp)),
                [interp(point...) for point in zip(queries...)],
                [interp(point...; derivative_orders = orders) for point in zip(queries...)],
            )
        )
    end
    return serialize(output, results)
end

benchmark(only(ARGS))
