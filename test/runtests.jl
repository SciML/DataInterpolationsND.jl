using SafeTestsets, SciMLTesting

run_tests(;
    core = () -> begin
        @safetestset "Optional KernelAbstractions" include("test_optional_dependency.jl")
        @safetestset "Extrapolation" include("test_extrapolation.jl")
        @safetestset "Interpolations" include("test_interpolations.jl")
        @safetestset "Derivatives" include("test_derivatives.jl")
        @safetestset "Derivative grids" include("test_grid_derivatives.jl")
        @safetestset "DataInterpolations" include("test_datainterpolations_comparison.jl")
        @safetestset "Device integration (KA CPU)" include("test_device_cpu.jl")
        @safetestset "Interface" include("test_interface.jl")
        @safetestset "Show" include("test_show.jl")
    end,
    groups = Dict(
        "Extensions" => joinpath(@__DIR__, "Extensions", "test_symbolics_ext.jl"),
        "GPU" => (; env = joinpath(@__DIR__, "gpu"), body = joinpath(@__DIR__, "gpu", "test_gpu.jl")),
    ),
    qa = (; env = joinpath(@__DIR__, "qa"), body = joinpath(@__DIR__, "qa", "qa.jl")),
    all = ["Core"],
    umbrellas = Dict("CPU" => ["Core", "Extensions", "QA"]),
)
