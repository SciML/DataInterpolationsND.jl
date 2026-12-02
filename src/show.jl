# Pretty printing for interpolation dimensions, caches and `NDInterpolation`
# objects (SciML/DataInterpolationsND.jl#8). The default struct dump prints
# every field — including the full data arrays and internal evaluation caches —
# so these methods show a short summary instead: the kind of dimension, the
# number of points and their range, and the extrapolation mode.

function _dim_summary(dim::AbstractInterpolationDimension)
    return "$(nameof(typeof(dim))) with $(length(dim.t)) points " *
        "in [$(first(dim.t)), $(last(dim.t))]"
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

function Base.show(io::IO, cache::NURBSWeights)
    return print(io, "NURBSWeights with weights: ", summary(cache.weights))
end

function Base.show(io::IO, ::MIME"text/plain", cache::NURBSWeights)
    return show(io, cache)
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
        show(io, itp.cache)
    end
    return nothing
end
