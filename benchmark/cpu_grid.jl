# Use an environment containing DataInterpolationsND and KernelAbstractions.
# Run this same script against main and the candidate with --threads=1 and 8.
# Timings exclude setup and validation; each sample batches twenty warmed calls.
using DataInterpolationsND, KernelAbstractions, Statistics

function measure(n, m; wrapped = false)
    t = collect(range(0.0, 1.0; length = 17))
    q = n == 1 ? [0.5] : collect(range(-0.125, 1.125; length = n))
    r = m == 1 ? [0.5] : collect(range(-0.125, 1.125; length = m))
    dims = (LinearInterpolationDimension(t; t_eval = q), LinearInterpolationDimension(t; t_eval = r))
    itp = NDInterpolation([1 + 2x + 4y for x in t, y in t], dims)
    out = wrapped ? view(zeros(n + 2, m + 2), 2:(n + 1), 2:(m + 1)) : zeros(n, m)
    for _ in 1:3
        eval_grid!(out, itp)
    end
    @assert out ≈ [1 + 2x + 4y for x in q, y in r]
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
        "threads=", Threads.nthreads(), " view=", wrapped, " size=", (n, m), " bytes=", bytes,
        " median_ms=", median(times) * 1000, " min_ms=", minimum(times) * 1000
    )
end
println("Julia ", VERSION, " KA ", pkgversion(KernelAbstractions))
for (n, m) in ((32, 32), (64, 64), (255, 255), (256, 256), (65536, 1), (1, 65536), (512, 512), (1024, 1024))
    measure(n, m)
end

for n in (256, 512)
    measure(n, n; wrapped = true)
end
