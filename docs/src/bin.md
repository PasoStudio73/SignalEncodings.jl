```@meta
CurrentModule = SignalEncodings
```

# SignalEncodings functions

This page documents the `bin` methods provided by `SignalEncodings.jl`.

`bin` converts numeric data into integer bin indices and returns a tuple of:

- `X_bin`: binned values as `UInt8`
- `edges`: learned bin boundaries

The exact return shape depends on the input layout:

- `AbstractVector{<:Real}`: a binned vector and one edge vector
- `AbstractArray{<:Real}`: one binned vector per feature/column
- `Matrix{<:AbstractArray}`: preserves the original cell layout for time series,
  images, and tensors

## Common behavior

All binning methods follow the same general pattern:

1. select a subset of observations when edge estimation would be too expensive,
2. learn bin boundaries from the selected values,
3. map each observation to its bin index.

The `max_nobs` and `rng` fields of the configuration control subsampling.

## Vector binning

### Uniform binning

Uniform binning uses linearly spaced edges between the minimum and maximum value.

```@docs
encode(::Uniform, ::AbstractVector{<:Real})
```

### Quantile binning

Quantile binning places edges at empirical quantile positions.

```@docs
encode(::Quantile, ::AbstractVector{<:Real})
```

### Jenks binning

Jenks binning iteratively adjusts class breaks to reduce within-bin deviation.

```@docs
encode(::Jenks, ::AbstractVector{<:Real})
```

## Tabular data

For matrices of numeric values, each column is binned independently.

```@docs
encode(::BinningConfig, ::AbstractArray{<:Real})
```

## Encoding new data with saved edges

A model trained on binned data only understands bin indices computed with the
**training edges**. Learning new edges on the data you want to predict would give
different bins and wrong predictions. Instead, keep the `edges` returned during
training and pass them to `encode` together with the new data:

```julia
using SignalEncodings

# training
Xtrain_bin, edges = encode(Quantile(; nbins=50), Xtrain)
# ... train the model on Xtrain_bin and save `edges` with it ...

# prediction: one new item
xnew_bin = encode(xnew, edges)        # xnew::Vector, one value per feature

# prediction: a test set
Xtest_bin = encode(Xtest, edges)      # Xtest::Matrix, n_samples × n_features
```

These methods learn nothing from the new data: feature `j` is always encoded with
`edges[j]`, using the same rule as in training. The features must be in the same
order as the columns of the training matrix.

!!! note
    - Use edges from `Uniform` or `Quantile`. `Jenks` assigns bins with
      `searchsortedlast`, so its edges give indices that differ by up to 1.
    - The edges must be `Vector{Vector{Float32}}`, i.e. learned on `Float32` data.
    - The test-set method returns a `Matrix{UInt8}`, while `encode(config, Xtrain)`
      returns one vector per feature; use `reduce(hcat, Xtrain_bin)` to compare them.

```@docs
encode(::AbstractVector{<:Real}, ::Vector{Vector{Float32}})
encode(::AbstractMatrix{<:Real}, ::Vector{Vector{Float32}})
```

get_idxs
```