using BenchmarkTools
using DataInterpolationsND
using DataInterpolationsND: EmptyCache

const SUITE = BenchmarkGroup()

n1d = 100
t1 = collect(range(0.0, 1.0; length = n1d))
u1 = sin.(2π .* t1)
t_eval_1d = collect(range(0.05, 0.95; length = 50))

n2d = 20
t2 = collect(range(0.0, 1.0; length = n2d))
u2 = [sin(2π * x) * cos(2π * y) for x in t2, y in t2]
pts_2d = [(0.37, 0.62), (0.11, 0.89), (0.55, 0.45), (0.78, 0.21), (0.33, 0.77)]

SUITE["1d"] = BenchmarkGroup()
SUITE["1d"]["linear_construct"] = @benchmarkable NDInterpolation($u1, LinearInterpolationDimension($t1))
itp_lin = NDInterpolation(u1, LinearInterpolationDimension(t1))
SUITE["1d"]["linear_eval"] = @benchmarkable $itp_lin.($t_eval_1d)
SUITE["1d"]["constant_construct"] = @benchmarkable NDInterpolation($u1, ConstantInterpolationDimension($t1))
itp_con = NDInterpolation(u1, ConstantInterpolationDimension(t1))
SUITE["1d"]["constant_eval"] = @benchmarkable $itp_con.($t_eval_1d)
u1_bs = sin.(2π .* range(0.0, 1.0; length = n1d + 1))
SUITE["1d"]["bspline_construct"] = @benchmarkable NDInterpolation($u1_bs, BSplineInterpolationDimension($t1, 2))
itp_bs = NDInterpolation(u1_bs, BSplineInterpolationDimension(t1, 2))
SUITE["1d"]["bspline_eval"] = @benchmarkable $itp_bs.($t_eval_1d)
SUITE["1d"]["bspline_derivative"] = @benchmarkable $itp_bs.($t_eval_1d; derivative_orders = (1,))

SUITE["2d"] = BenchmarkGroup()
dims_lin = ntuple(_ -> LinearInterpolationDimension(t2; t_eval = t_eval_1d), 2)
SUITE["2d"]["linear_construct"] = @benchmarkable NDInterpolation($u2, $dims_lin)
itp_2d = NDInterpolation(u2, dims_lin)
SUITE["2d"]["linear_eval"] = @benchmarkable foreach(p -> $itp_2d(p), $pts_2d)
SUITE["2d"]["eval_grid"] = @benchmarkable eval_grid($itp_2d)

u2_bs = [sin(2π * x) * cos(2π * y) for x in range(0.0, 1.0; length = n2d + 1), y in range(0.0, 1.0; length = n2d + 1)]
dims_bs = (BSplineInterpolationDimension(t2, 2), BSplineInterpolationDimension(t2, 2))
SUITE["2d"]["bspline_construct"] = @benchmarkable NDInterpolation($u2_bs, $dims_bs)
itp_2d_bs = NDInterpolation(u2_bs, dims_bs)
SUITE["2d"]["bspline_eval"] = @benchmarkable foreach(p -> $itp_2d_bs(p), $pts_2d)
SUITE["2d"]["bspline_derivative"] = @benchmarkable foreach(
    p -> $itp_2d_bs(p; derivative_orders = (1, 0)), $pts_2d
)

SUITE["batch"] = BenchmarkGroup()
for (nx, ny) in ((32, 32), (64, 64), (255, 255), (256, 256), (65536, 1), (1, 65536))
    x = nx == 1 ? [0.5] : collect(range(0.0, 1.0; length = nx))
    y = ny == 1 ? [0.5] : collect(range(0.0, 1.0; length = ny))
    dims = (LinearInterpolationDimension(t2; t_eval = x), LinearInterpolationDimension(t2; t_eval = y))
    itp = NDInterpolation([1 + 2a + 4b for a in t2, b in t2], dims)
    out = zeros(nx, ny)
    @assert eval_grid!(out, itp) ≈ [1 + 2a + 4b for a in x, b in y]
    SUITE["batch"]["$(nx)x$(ny)"] = @benchmarkable eval_grid!($out, $itp)
end
for n in (1024, 4096)
    queries = collect(range(0.0, 1.0; length = n))
    itp = NDInterpolation([1 + 2x for x in t1], LinearInterpolationDimension(t1; t_eval = queries))
    out = zeros(n)
    @assert eval_unstructured!(out, itp) ≈ 1 .+ 2queries
    SUITE["batch"]["unstructured_$n"] = @benchmarkable eval_unstructured!($out, $itp)
end
for n in (256, 512)
    queries = collect(range(0.0, 1.0; length = n))
    dims = ntuple(_ -> LinearInterpolationDimension(t2; t_eval = queries), 2)
    itp = NDInterpolation([1 + 2x + 4y for x in t2, y in t2], dims)
    out = view(zeros(n + 2, n + 2), 2:(n + 1), 2:(n + 1))
    @assert eval_grid!(out, itp) ≈ [1 + 2x + 4y for x in queries, y in queries]
    SUITE["batch"]["view_$(n)x$(n)"] = @benchmarkable eval_grid!($out, $itp)
end
