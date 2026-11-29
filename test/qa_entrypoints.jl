using Test

# Run with Julia after developing the checkout into test/qa and instantiating it.
# Pass a checkout path as the sole argument to test another checkout.
const CHECKOUT = isempty(ARGS) ? dirname(@__DIR__) : abspath(only(ARGS))
const QA_PROJECT = joinpath(CHECKOUT, "test", "qa")
const QA_ITEMS = Set(["Aqua", "ExplicitImports", "JET static analysis", "JET type optimization"])

function run_qa_entrypoint(script, dir)
    julia = Base.julia_cmd()
    cmd = Cmd(`$julia --startup-file=no --color=no --project=$QA_PROJECT $script`; dir)
    output = IOBuffer()
    process = run(pipeline(ignorestatus(addenv(cmd, "GROUP" => "QA")); stdout = output, stderr = output))
    return success(process), String(take!(output))
end

@testset "QA entry points" verbose = true begin
    for (label, script, dir) in (
            ("Standalone", joinpath(QA_PROJECT, "runtests.jl"), CHECKOUT),
            ("Grouped", joinpath(CHECKOUT, "test", "runtests.jl"), joinpath(CHECKOUT, "test")),
        )
        @testset "$label" begin
            passed, output = run_qa_entrypoint(script, dir)
            print(output)
            @test passed
            # In the verbose summary, items are indented below their file's test set.
            @test Set(m[1] for m in eachmatch(r"^    (\S.*?)\s+\|"m, output)) == QA_ITEMS
        end
    end

    @testset "Standalone propagates item failures" begin
        mktempdir() do dir
            script = joinpath(dir, "runtests.jl")
            cp(joinpath(QA_PROJECT, "runtests.jl"), script)
            write(
                joinpath(dir, "test_qa_aqua.jl"), """
                @testitem "QA failure probe" begin
                    @test false
                end
                """
            )
            passed, output = run_qa_entrypoint(script, dir)
            @test !passed
            @test occursin("QA failure probe: Test Failed", output)
        end
    end
end
