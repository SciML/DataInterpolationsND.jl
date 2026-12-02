using Test

# A preloaded KA in the parent must not turn this test into an empty pass.
project = dirname(Base.active_project())
child = joinpath(@__DIR__, "optional_dependency_child.jl")
@test success(`$(Base.julia_cmd()) --startup-file=no --project=$project $child`)
