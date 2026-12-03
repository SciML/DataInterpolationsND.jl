function _dim_summary(dim::AbstractInterpolationDimension)
    n = length(dim.t)
    n == 0 && return "$(nameof(typeof(dim))) with 0 points"
    # Endpoints are read only from storage known to live on the host: plain
    # CPU arrays, ranges (which compute values without storage reads), and
    # views into such storage. Anything else (adapted/GPU storage, custom
    # wrappers) reports the point count only, so display never attempts a
    # scalar read it is not allowed to make — and never swallows an interrupt
    # while trying, as an unconditional `catch` would.
    endpoints = _host_readable(dim.t) ? " in [$(first(dim.t)), $(last(dim.t))]" : ""
    return "$(nameof(typeof(dim))) with $n points" * endpoints
end

# Whether grid endpoints may be read from the host. The default is false:
# only storage whose reads are known to be plain host reads qualifies.
_host_readable(::AbstractArray) = false
_host_readable(::AbstractRange) = true
_host_readable(::Array) = true
_host_readable(t::SubArray) = _host_readable(parent(t))
_host_readable(t::Base.ReshapedArray) = _host_readable(parent(t))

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
