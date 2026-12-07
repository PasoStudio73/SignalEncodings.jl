using Test
using SignalEncodings

using SoleData: Artifacts
# fill your Artifacts.toml file;
Artifacts.fillartifacts()

function run_tests(list)
    println("\n" * ("#"^50))
    for test in list
        println("TEST: $test")
        include(test)
    end
end

println("Julia version: ", VERSION)

test_suites = [
    ("Deviation Funcs", ["deviations.jl"]),
    ("Usage", ["signalencodings.jl"]),
    ("Single Vector Encoding", ["singleencodings.jl"])
]

@testset "SignalEncodings.jl" begin
    for ts in eachindex(test_suites)
        name = test_suites[ts][1]
        list = test_suites[ts][2]
        let
            @testset "$name" begin
                run_tests(list)
            end
        end
    end
    println()
end
