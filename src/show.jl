function _dim_summary(dim::AbstractInterpolationDimension)
    n = length(dim.t)
    n == 0 && return "$(nameof(typeof(dim))) with 0 points"
    # Endpoints are read only when the underlying storage permits host
    # scalar reads: adapted/GPU storage (e.g. under `CUDA.allowscalar(false)`)
    # throws on scalar indexing, and display must never throw.
    endpoints = try
        " in [$(first(dim.t)), $(last(dim.t))]"
    catch
        ""
    end
    return "$(nameof(typeof(dim))) with $n points" * endpoints
end

function Base.show(io::IO, dim::LinearInterpolationDimension)
    return print(io, _dim_summary(dim), ", extrapolation: ", dim.extrapolation)
end

function Base.show(io::IO, dim::ConstantInterpolationDimension)
    return print(
        io, _dim_summary(dim), ", left: ", dim.left,
        ", extrapolation: ", dim.extrapolation
    )
end

function Base.show(io::IO, dim::BSplineInterpolationDimension)
    return print(
        io, _dim_summary(dim), ", degree ", dim.degree,
        ", extrapolation: ", dim.extrapolation
    )
end

function Base.show(io::IO, ::MIME"text/plain", dim::AbstractInterpolationDimension)
    return show(io, dim)
end

# Two-argument `show` keeps a parseable constructor form, as on the base
# revision; the `text/plain` method below is the short summary.
function Base.show(io::IO, cache::NURBSWeights)
    return print(io, "NURBSWeights(", cache.weights, ")")
end

function Base.show(io::IO, ::MIME"text/plain", cache::NURBSWeights)
    return print(io, "NURBSWeights with weights: ", summary(cache.weights))
end

function Base.show(io::IO, itp::NDInterpolation)
    n = length(itp.interp_dims)
    return print(
        io, "NDInterpolation with ", n, " interpolation dimension",
        n == 1 ? "" : "s", ", u: ", summary(itp.u)
    )
end

function Base.show(io::IO, mime::MIME"text/plain", itp::NDInterpolation)
    show(io, itp)
    for (i, dim) in enumerate(itp.interp_dims)
        print(io, "\n  dim ", i, ": ")
        show(io, mime, dim)
    end
    if !(itp.cache isa EmptyCache)
        print(io, "\n  cache: ")
        show(io, mime, itp.cache)
    end
    return nothing
end
