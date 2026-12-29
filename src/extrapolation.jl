"""
    ExtrapolationType

Extrapolation modes for each interpolation dimension, using the naming convention of
DataInterpolations.jl. The `extrapolation::ExtrapolationType.T` keyword sets the mode
for both sides of a dimension. Different dimensions can use different modes; when several
dimensions are out of range at once, the per-dimension rules compose as a tensor product.

  - `ExtrapolationType.None`: throw an [`DataInterpolationsND.ExtrapolationError`](@ref)
    when evaluating outside the grid. Scalar evaluation inside a device kernel raises the
    backend's kernel exception instead.
  - `ExtrapolationType.Constant`: hold the boundary value. Derivatives along an axis
    strictly outside its grid are zero; derivatives at the boundary use the interpolation.
  - `ExtrapolationType.Linear`: continue with the boundary value and the boundary slope,
    `f(x_b) + ∂f/∂xᵢ(x_b) (xᵢ - x_bᵢ)`. This is the default for linear dimensions.
    For constant dimensions the slope is zero. Not supported with `NURBSWeights`.
  - `ExtrapolationType.Extension`: extend the boundary interpolation polynomial.
    This is the default for spline dimensions. Constant dimensions default to `Constant`.
  - `ExtrapolationType.Periodic`: wrap the query point periodically onto the grid.
  - `ExtrapolationType.Reflective`: reflect the query point back onto the grid. Odd
    derivatives along the axis change sign on mirrored copies.

For `Periodic` and `Reflective`, the phase is lost once the period is below the float spacing at the query's magnitude.

The mode type is `ExtrapolationType.T`.
"""
module ExtrapolationType
    "Enum type for the extrapolation modes in [`ExtrapolationType`](@ref)."
    @enum T Constant Linear Extension None Periodic Reflective
    @doc "Hold the boundary value outside the grid, with zero derivatives along the held axis." Constant
    @doc "Continue with the boundary value and boundary slope outside the grid; unsupported with `NURBSWeights`." Linear
    @doc "Continue the boundary interpolation polynomial outside the grid." Extension
    @doc "Throw a `DataInterpolationsND.ExtrapolationError` when evaluating outside the grid." None
    @doc "Wrap the query point periodically onto the grid." Periodic
    @doc "Reflect the query point back onto the grid; odd derivatives change sign on mirrored copies." Reflective
    export T, Constant, Linear, Extension, None, Periodic, Reflective
end

"""
    DataInterpolationsND.ExtrapolationError(dim::Int, left::Bool)

Thrown when an interpolation is evaluated outside the grid of interpolation dimension
`dim` and that dimension uses `ExtrapolationType.None`. `left` is `true` if the query
point was below the first grid point and `false` if it was above the last one.
"""
struct ExtrapolationError <: Exception
    dim::Int
    left::Bool
end

function Base.showerror(io::IO, e::ExtrapolationError)
    return print(
        io, "ExtrapolationError: cannot extrapolate ",
        e.left ? "below the first" : "above the last",
        " point of interpolation dimension ", e.dim,
        " because its extrapolation is `ExtrapolationType.None`."
    )
end

# Boundary handling inside the evaluation methods. `None`, `Periodic` and `Reflective` are
# resolved before evaluation (by `check_extrapolation` and `fold_extrapolation`), so any
# remaining out-of-range query for those modes only comes from rounding and is treated as
# `Extension`.
function extrapolation_boundary(dim, t)
    value = search_value(t)
    return if value < first(dim.t)
        first(dim.t), dim.extrapolation, true
    elseif value > last(dim.t)
        last(dim.t), dim.extrapolation, true
    else
        value, ExtrapolationType.Extension, false
    end
end

@inline function hold_edge(dim, t)
    t = query_coordinate(dim, t)
    boundary, mode, outside = extrapolation_boundary(dim, t)
    hold = outside && mode == ExtrapolationType.Constant
    return hold ? to_coordinate(boundary) + zero(t) : t, hold
end

const SmallUnsigned = Union{UInt8, UInt16, UInt32, UInt64}
const FixedSigned = Union{Int8, Int16, Int32, Int64, Int128}
const FixedInteger = Union{FixedSigned, SmallUnsigned, UInt128}

folds_dimension(dim) = dim.extrapolation == ExtrapolationType.Periodic ||
    dim.extrapolation == ExtrapolationType.Reflective
needs_folding(dims::Tuple) = any(folds_dimension, dims)
needs_folding(interp::NDInterpolation) = !iszero(interp.extrapolation_flags & 0x02)
function extrapolation_flags(dims)
    checks = any(dim -> dim.extrapolation == ExtrapolationType.None, dims) ? 0x01 : 0x00
    return checks | (needs_folding(dims) ? 0x02 : 0x00)
end

@inline function query_coordinate(dim::AbstractInterpolationDimension, t::Number)
    t = signed_query(t)
    # Widen integer coordinates together, but never round an integer query onto a
    # floating knot. Interval searches and differences still use the original query.
    T = promote_type(typeof(t), coordinate_type(eltype(dim.t)))
    if !(search_value(t) isa Integer && eltype(dim.t) <: AbstractFloat)
        t = convert(T, t)
    end
    return t
end

"""
    fold_extrapolation(dim, t) -> (t_folded, keep_sign)

Map `t` onto the grid of `dim` for `Periodic` and `Reflective` extrapolation; other modes
and points in the grid keep its value in the arithmetic coordinate type. Interval
searches use the original query when it is not folded, before this conversion.
`keep_sign` is `false` on mirrored copies, where odd derivatives change sign.
"""
@inline function fold_extrapolation(dim::AbstractInterpolationDimension, t::Number)
    t = signed_query(t)
    value = search_value(t)
    coordinate = convert(promote_type(typeof(t), coordinate_type(eltype(dim.t))), t)
    mode = dim.extrapolation
    if !(mode == ExtrapolationType.Periodic || mode == ExtrapolationType.Reflective)
        return coordinate, true
    end
    t0 = first(dim.t)
    t1 = last(dim.t)
    if isone(length(dim.t)) || (t0 <= value <= t1)
        return coordinate, true
    end
    # Fixed width integers are folded in their common type. Otherwise the period is
    # computed once, as exactly as possible,
    # in the type `S` of the query (see `fold_period`), and the grid values are used as
    # they are.
    S = promote_type(typeof(signed_query(value)), coordinate_type(eltype(dim.t)))
    periodic = mode == ExtrapolationType.Periodic
    folded, keep_sign = if S <: FixedSigned
        fold_value(convert(S, value), convert(S, t0), convert(S, t1), periodic)
    else
        fold_value(value, t0, t1, periodic, fold_period(S, t0, t1))
    end
    # The folded point is assembled as `(t - value) + folded` so that dual numbers keep
    # their partials (with flipped sign on mirrored copies).
    return convert(typeof(coordinate), keep_sign ? (t - value) + folded : (value - t) + folded), keep_sign
end

# Compare before converting an integer query to the floating grid's coordinate type.
# Branch around the search itself, so no tuple with union-typed elements reaches a GPU.
@inline function search_folded(f, dim, original, folded)
    value = search_value(original)
    if !folds_dimension(dim) || first(dim.t) <= value <= last(dim.t)
        return f(dim, original)
    end
    return f(dim, folded)
end

search_folded(f, dim, ::Nothing, folded) = f(dim, folded)

# Fold `value` outside `[t0, t1]` onto the grid: `r = mod(value - t0, P)` with the period
# `P = t1 - t0` (`Periodic`) or `P = 2(t1 - t0)` (`Reflective`, mirrored if `r > t1 - t0`).
function fold_value(value, t0, t1, periodic::Bool, period = t1 - t0)
    if periodic
        r = mod_offset(value, t0, period)
        return r < 0 ? t1 + r : t0 + r, true
    end
    r = mod_offset(value, t0, 2 * period)
    if abs(r) <= period / 2
        return t0 + abs(r), r >= 0
    end
    # Measure from the nearer edge: subtracting a tiny distance from a full period
    # first would erase it, including its orientation on reflected copies.
    r = mod_offset(value, t1, 2 * period)
    return t1 - abs(r), r <= 0
end

# Fixed width signed integers fold exactly without a wider type: the span and the distance
# of `value` to `t0` are below `2^nbits`, so they are exact in the unsigned type of the same
# width with wrap around arithmetic, as is the folded point, which lies in the grid. The
# reflective case uses the parity of the number of spans instead of `2(t1 - t0)`, which can
# overflow. The results match `fold_value` for other number types, including the sign at
# points that fold onto the grid ends.
function fold_value(value::T, t0::T, t1::T, periodic::Bool) where {T <: FixedSigned}
    span = unsigned(t1) - unsigned(t0)
    above = value > t1
    distance = above ? unsigned(value) - unsigned(t0) : unsigned(t0) - unsigned(value)
    k, rem = divrem(distance, span)
    # `r = mod(value - t0, P)` is represented as `r = rem′` (not mirrored) or
    # `r = span + rem′` (mirrored)
    mirrored, rem′ = if periodic
        false, (above || iszero(rem)) ? rem : span - rem
    elseif above
        isodd(k) && !iszero(rem), (isodd(k) && iszero(rem)) ? span : rem
    elseif iszero(rem)
        false, isodd(k) ? span : zero(span)
    else
        iseven(k), span - rem
    end
    return if mirrored
        (unsigned(t1) - rem′) % T, false
    else
        (unsigned(t0) + rem′) % T, true
    end
end

# The centered remainder of `value - t0`. Both operands are reduced first, which is
# exact, so that the subtraction cannot round away the grid origin `t0` for queries far
# away from the grid. The fold is exact only when the period `t1 - t0` is exactly
# representable; otherwise its rounding error accumulates over the number of periods
# between the query and the grid, giving an error on the scale of the float spacing at
# the query.
function mod_offset(value, t0, period)
    a, b = fold_remainder(value, period), fold_remainder(t0, period)
    return remainder_difference(a, b, period)
end

remainder_difference(a, b, period) = rem(a - b, period, RoundNearest)
function remainder_difference(a::AbstractFloat, b::AbstractFloat, period)
    s, error = compensated_sum(a, -b)
    return rem(rem(s, period, RoundNearest) + error, period, RoundNearest)
end

function compensated_sum(a, b)
    s = a + b
    z = s - a
    return s, (a - (s - z)) + (b - z)
end

fold_remainder(value, period) = rem(value, period, RoundNearest)
fold_remainder(value::Unsigned, period::AbstractFloat) = fold_remainder(signed_query(value), period)

# Reduce integer queries before converting them to floating point. Converting the
# whole integer first can discard the very bits that determine its phase.
function fold_remainder(value::FixedSigned, period::AbstractFloat)
    magnitude = value < 0 ? -unsigned(value) : unsigned(value)
    # Float16 needs exact smaller chunks and a wider shifted remainder to avoid
    # overflow. The Float32/Float64 paths retain their 16-bit chunks and arithmetic.
    bits = period isa Float16 ? 8 : 16
    work_period = period isa Float16 ? widen(period) : period
    mask = (one(magnitude) << bits) - one(magnitude)
    r = zero(work_period)
    for shift in reverse(0:bits:(8sizeof(value) - 1))
        chunk = (magnitude >> shift) & mask
        a = rem(ldexp(r, bits), work_period, RoundNearest)
        b = rem(typeof(work_period)(chunk), work_period, RoundNearest)
        s, error = compensated_sum(a, b)
        r = rem(rem(s, work_period, RoundNearest) + error, work_period, RoundNearest)
    end
    return typeof(period)(value < 0 ? -r : r)
end

# Coordinate type of a grid element type. Unsigned grids use a wider signed type, so that
# differences with queries below the grid cannot wrap around; other types are unchanged
# (`Bool` grids use `Int`). `UInt128` grids use `Int128`, so for them grid points and
# queries above `typemax(Int128)` are not supported. `UInt64` grids use `Int128`, which not
# every GPU backend supports.
coordinate_type(::Type{T}) where {T <: SmallUnsigned} = signed(widen(T))
coordinate_type(::Type{UInt128}) = Int128
coordinate_type(::Type{Bool}) = Int
coordinate_type(::Type{T}) where {T} = T
to_coordinate(x) = convert(coordinate_type(typeof(x)), x)

# `a - b` of two coordinates, used where a query is subtracted from a grid point or the
# other way around. Fixed width signed integers can overflow there, so their difference is
# computed in the result type `F`: for fixed width integer types `F` it is exact when it
# fits in `F` and wraps around in `F` otherwise, as integer arithmetic does (`Bool` wraps
# modulo 2, giving `true` for an odd difference); for other integer types (e.g. `BigInt`)
# it is exact; and otherwise it is computed exactly as a
# magnitude in the unsigned type of the same width, with the sign from comparing the
# coordinates, and converted to `F` once. Other numbers are subtracted as usual.
coordinate_difference(F, a, b) = a - b
function coordinate_difference(F, a::Integer, b::Integer)
    return integer_difference(F, promote(to_coordinate(a), to_coordinate(b))...)
end
function integer_difference(::Type{F}, a::T, b::T) where {F, T <: FixedSigned}
    F <: FixedInteger && return (a % F) - (b % F)
    # `Bool` wraps modulo 2; `Bool - Bool` would be an `Int`, so use `xor`
    F === Bool && return xor(a % Bool, b % Bool)
    F <: Integer && return F(a) - F(b)
    return a >= b ? F(unsigned(a) - unsigned(b)) : -F(unsigned(b) - unsigned(a))
end
integer_difference(F, a, b) = a - b

# Period `t1 - t0` of a grid for folding a query of the type `S` that is not a fixed width
# integer, computed once and as exactly as possible in `S`: floating point grid values are
# converted to `S` first (exact for widening conversions), integer grid spans are computed
# exactly, and rational grid spans are computed exactly when that does not overflow.
fold_period(::Type{S}, t0::AbstractFloat, t1::AbstractFloat) where {S} = convert(S, t1) - convert(S, t0)
fold_period(::Type{S}, t0::Integer, t1::Integer) where {S} = coordinate_difference(S, t1, t0)
function fold_period(::Type{S}, t0::Rational{T}, t1::Rational{T}) where {S, T <: FixedSigned}
    # `t1 - t0` as in Base, but with an overflow flag instead of a checked error
    g = gcd(t0.den, t1.den)
    d0, d1 = div(t0.den, g), div(t1.den, g)
    a, overflow_a = Base.Checked.mul_with_overflow(t1.num, d0)
    b, overflow_b = Base.Checked.mul_with_overflow(t0.num, d1)
    num, overflow_num = Base.Checked.sub_with_overflow(a, b)
    den, overflow_den = Base.Checked.mul_with_overflow(t1.den, d0)
    overflow = overflow_a | overflow_b | overflow_num | overflow_den
    return overflow ? convert(S, t1) - convert(S, t0) : convert(S, num // den)
end
fold_period(::Type{S}, t0, t1) where {S} = convert(S, t1 - t0)

# Unsigned queries are converted to a signed type for the same reason. `UInt128` queries
# above `typemax(Int128)` throw an `InexactError`.
signed_query(x::SmallUnsigned) = signed(widen(x))
signed_query(x::UInt128) = Int128(x)
signed_query(x) = x

@inline function fold_extrapolation(
        interp_dims::NTuple{N_in, AbstractInterpolationDimension},
        t::Tuple{Vararg{Number, N_in}}
    ) where {N_in}
    # `map` rather than indexing with a loop variable, as the dimensions can differ in type
    folded = map(fold_extrapolation, interp_dims, t)
    return map(first, folded), map(last, folded)
end

# Whether the folded derivative changes sign: odd derivative orders along mirrored axes flip it.
function fold_flips_sign(
        keep_sign::NTuple{N_in, Bool}, derivative_orders::NTuple{N_in, <:Integer}
    ) where {N_in}
    flips = false
    for i in 1:N_in
        flips ⊻= !keep_sign[i] & isodd(derivative_orders[i])
    end
    return flips
end

negate!!(out::Number) = -out
negate!!(out::AbstractArray) = (out .= .-out)

# `ExtrapolationType.None`: throw for query points outside the grid.
@inline function check_extrapolation(
        interp_dims::NTuple{N_in, AbstractInterpolationDimension},
        t::Tuple{Vararg{Number, N_in}}
    ) where {N_in}
    map(check_extrapolation, interp_dims, t, ntuple(identity, Val(N_in)))
    return nothing
end

@inline function check_extrapolation(dim::AbstractInterpolationDimension, t::Number, i::Int)
    dim.extrapolation == ExtrapolationType.None || return nothing
    value = search_value(t)
    value < first(dim.t) && throw(ExtrapolationError(i, true))
    value > last(dim.t) && throw(ExtrapolationError(i, false))
    return nothing
end

# Host side check of the `t_eval` points for multi point evaluation. Uses reductions instead
# of scalar indexing so that it also works for GPU arrays.
function check_extrapolation_eval(
        interp_dims::NTuple{N_in, AbstractInterpolationDimension}
    ) where {N_in}
    map(check_extrapolation_eval, interp_dims, ntuple(identity, Val(N_in)))
    return nothing
end

function check_extrapolation_eval(dim::AbstractInterpolationDimension, i::Int)
    (dim.extrapolation == ExtrapolationType.None && !isempty(dim.t_eval)) || return nothing
    lo, hi = minimum(dim.t), maximum(dim.t)
    any(x -> x < lo, dim.t_eval) && throw(ExtrapolationError(i, true))
    any(x -> x > hi, dim.t_eval) && throw(ExtrapolationError(i, false))
    return nothing
end
