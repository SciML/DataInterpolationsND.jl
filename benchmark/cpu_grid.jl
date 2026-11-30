# Use an environment containing DataInterpolationsND and KernelAbstractions.
# Run this same script against main and the candidate with --threads=1 and 8.
# Timings exclude setup and validation; each sample batches twenty warmed calls.
using DataInterpolationsND, KernelAbstractions, Statistics

function measure(n)
    t = collect(range(0.0, 1.0; length = 17))
    q = collect(range(-0.125, 1.125; length = n))
    dims = ntuple(_ -> LinearInterpolationDimension(t; t_eval = q), 2)
    itp = NDInterpolation([1 + 2x + 4y for x in t, y in t], dims)
    out = zeros(n, n)
    for _ in 1:3
        eval_grid!(out, itp)
    end
    @assert out ≈ [1 + 2x + 4y for x in q, y in q]
    bytes = @allocated eval_grid!(out, itp)
    times = map(1:9) do _
        elapsed = @elapsed begin
            for _ in 1:20
                eval_grid!(out, itp)
            end
        end
        elapsed / 20
    end
    return println(
        "threads=", Threads.nthreads(), " n=", n, " bytes=", bytes,
        " median_ms=", median(times) * 1000, " min_ms=", minimum(times) * 1000
    )
end
println("Julia ", VERSION, " KA ", pkgversion(KernelAbstractions))
for n in (256, 512, 1024)
    measure(n)
end
