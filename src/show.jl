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
    return "$(nameof(typeof(dim))) with $n point$(n == 1 ? "" : "s")" * endpoints
end

# Whether grid endpoints may be read from the host. The default is false:
# only storage whose reads are known to be plain host reads qualifies.
# Ranges are trusted to compute their endpoints without storage reads;
# a custom `AbstractRange` subtype whose `first`/`last` read restricted
# storage would break that assumption.
_host_readable(::AbstractRange) = true
_host_readable(::Array) = true
# A view is only as readable as its indices: reading an endpoint of a
# view reads both its parent and its index vector, so a view over a CPU
# parent with a restricted (e.g. device) index vector must not print
# endpoints either.
_host_readable(t::SubArray) = _host_readable(parent(t)) && all(_index_readable, parentindices(t))
_index_readable(::Any) = true
_index_readable(idx::AbstractArray) = _host_readable(idx)
# Any other wrapper is NOT assumed readable, even when its parent is a
# plain CPU array: a wrapper can expose a host parent while forbidding
# scalar reads itself (adapted storage does exactly this), and parent
# readability proves nothing about the wrapper's own `getindex`. Such
# storage (reshaped arrays included) reports the point count only.
_host_readable(::Any) = false

# `summary` on a view prints its (potentially huge) index list and ignores
# the caller's `:limit`, so build the same short form from the size and the
# type instead — for a plain array this is exactly what `summary` prints
# (e.g. `4-element Vector{Float64}`), and for a view it stays bounded.
# (`Base.dims2string` produces this size form but is not a public name,
# so it is built here instead.)
_compact_summary(x::AbstractArray) = string(_size_string(size(x)), " ", typeof(x))

# Short size form matching `summary`: "4-element" for a vector, "5×5"
# for a matrix, "0-dimensional" for a 0-d array.
function _size_string(sz::Tuple)
    if isempty(sz)
        return "0-dimensional"
    elseif length(sz) == 1
        return string(only(sz), "-element")
    else
        return join(sz, "×")
    end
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

function Base.show(io::IO, ::MIME"text/plain", cache::NURBSWeights)
    return print(io, "NURBSWeights with weights: ", _compact_summary(cache.weights))
end

function Base.show(io::IO, itp::NDInterpolation)
    n = length(itp.interp_dims)
    return print(
        io, "NDInterpolation with ", n, " interpolation dimension",
        n == 1 ? "" : "s", ", u: ", _compact_summary(itp.u)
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
