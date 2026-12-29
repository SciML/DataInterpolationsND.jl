using SafeTestsets, SciMLTesting

run_tests(;
    core = () -> begin
        @safetestset "Optional KernelAbstractions" include("test_optional_dependency.jl")
        @safetestset "Extrapolation" include("test_extrapolation.jl")
        @safetestset "Extrapolation modes" include("test_extrapolation_modes.jl")
        @safetestset "Extrapolation precision" include("test_extrapolation_precision.jl")
        @safetestset "Non-folding paths" include("test_nonfolding.jl")
        @safetestset "Interpolations" include("test_interpolations.jl")
        @safetestset "Derivatives" include("test_derivatives.jl")
        @safetestset "DataInterpolations" include("test_datainterpolations_comparison.jl")
        @safetestset "Interface" include("test_interface.jl")
        @safetestset "Show" include("test_show.jl")
    end,
    groups = Dict(
        "Extensions" => joinpath(@__DIR__, "Extensions", "test_symbolics_ext.jl"),
        "GPU" => (;
            env = get(ENV, "GPU_BACKEND", "") == "JLArrays" ?
                joinpath(@__DIR__, "gpu", "jlarrays") : joinpath(@__DIR__, "gpu"),
            body = joinpath(@__DIR__, "gpu", "test_gpu.jl"),
        ),
    ),
    qa = (; env = joinpath(@__DIR__, "qa"), body = joinpath(@__DIR__, "qa", "qa.jl")),
    all = ["Core"],
)
