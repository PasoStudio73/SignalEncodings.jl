using Test
using SignalEncodings
using Random

# ---------------------------------------------------------------------------- #
#        encode(x, edges) and encode(X, edges): encoding with saved edges      #
# ---------------------------------------------------------------------------- #
# The new methods must give exactly the bins that `encode(config, Xtrain)` gave the
# training data, and follow the limits stated in their docstrings.

rng = Xoshiro(1)
nobs, nfeats = 200, 5
# features with different scales and signs, as real audio features have
Xtrain = Float32.(randn(rng, nobs, nfeats) .* [1 10 100 0.01 1000] .+ [0 -5 50 0 1e4])

@testset "encode with saved edges" begin
    for config in (Quantile(; nbins=16), Quantile(; nbins=32, type=:linear),
            Uniform(; nbins=16))
        name = nameof(typeof(config))
        Xtrain_bin, edges = encode(config, Xtrain)
        Xtrain_mat = reduce(hcat, Xtrain_bin)

        @testset "$name: returned edges are Vector{Vector{Float32}}" begin
            @test edges isa Vector{Vector{Float32}}
        end

        @testset "$name: one observation matches training" begin
            for i in 1:nobs
                xbin = encode(Xtrain[i, :], edges)
                @test xbin isa Vector{UInt8}
                @test length(xbin) == nfeats
                @test xbin == Xtrain_mat[i, :]
            end
        end

        @testset "$name: one observation as a view" begin
            @test encode(view(Xtrain, 3, :), edges) == Xtrain_mat[3, :]
        end

        @testset "$name: matrix matches training" begin
            Xbin = encode(Xtrain, edges)
            @test Xbin isa Matrix{UInt8}
            @test size(Xbin) == size(Xtrain)
            @test Xbin == Xtrain_mat
        end

        @testset "$name: matrix equals row by row" begin
            Xnew = Float32.(randn(rng, 30, nfeats) .* [1 10 100 0.01 1000] .+
                [0 -5 50 0 1e4])
            Xbin = encode(Xnew, edges)
            @test Xbin == permutedims(reduce(hcat, [encode(r, edges)
                for r in eachrow(Xnew)]))
        end

        @testset "$name: a single row matrix" begin
            @test encode(Xtrain[4:4, :], edges) == Xtrain_mat[4:4, :]
        end

        @testset "$name: other input element types" begin
            # Float64 values that are exactly representable in Float32
            @test encode(Float64.(Xtrain[5, :]), edges) == Xtrain_mat[5, :]
            @test encode(Float64.(Xtrain), edges) == Xtrain_mat
            # integers
            xint = round.(Int, Xtrain[6, :])
            @test encode(xint, edges) == UInt8.(searchsortedfirst.(edges, xint))
        end

        @testset "$name: values outside the training range" begin
            lo = minimum(Xtrain; dims=1)[:] .- 1.0f6
            hi = maximum(Xtrain; dims=1)[:] .+ 1.0f6
            @test all(==(1), encode(lo, edges))
            # above the last edge: index length(edges) + 1
            @test encode(hi, edges) == UInt8.(length.(edges) .+ 1)
            if config isa Uniform
                # documented: Uniform gives nbins + 1, a bin never seen in training
                @test all(==(16 + 1), encode(hi, edges))
                @test maximum(Xtrain_mat) == 16
            else
                # Quantile: the top bin, the same one the training maximum falls in
                @test all(==(Int(config.nbins)), encode(hi, edges))
                @test maximum(Xtrain_mat) == config.nbins
            end
        end

        @testset "$name: dimension mismatch" begin
            @test_throws DimensionMismatch encode(Xtrain[1, 1:end-1], edges)
            @test_throws DimensionMismatch encode(vcat(Xtrain[1, :], 0.0f0), edges)
            @test_throws DimensionMismatch encode(Xtrain[:, 1:end-1], edges)
            @test_throws DimensionMismatch encode(hcat(Xtrain, Xtrain[:, 1]), edges)
        end
    end

    @testset "constant feature (a single edge)" begin
        X = hcat(Xtrain[:, 1], fill(3.0f0, nobs))
        Xbin, edges = encode(Quantile(; nbins=8), X)
        @test encode(X, edges) == reduce(hcat, Xbin)
        @test encode(Float32[0, 3], edges)[2] == reduce(hcat, Xbin)[1, 2]
    end

    @testset "edges learned on Float64 data are refused" begin
        _, edges64 = encode(Quantile(; nbins=8), Float64.(Xtrain))
        @test edges64 isa Vector{Vector{Float64}}
        @test_throws MethodError encode(Xtrain[1, :], edges64)
        @test_throws MethodError encode(Xtrain, edges64)
    end

    @testset "Jenks: documented difference of at most one bin" begin
        Xbin, edges = encode(Jenks(; nbins=8, maxiter=50), Xtrain[:, 1:2])
        diff = Int.(encode(Xtrain[:, 1:2], edges)) .- Int.(reduce(hcat, Xbin))
        @test all(d -> 0 <= d <= 1, diff)
    end
end
