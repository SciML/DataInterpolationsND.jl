using DataInterpolationsND, Adapt, Test

struct UnfoldedQuery <: Real
    value::Float64
end

@testset "Folding with None on another axis survives adaptation" begin
    for mode in (ExtrapolationType.Periodic, ExtrapolationType.Reflective)
        interp = NDInterpolation(
            [0.0 1.0; 2.0 3.0],
            (
                LinearInterpolationDimension([0.0, 1.0]; extrapolation = mode, t_eval = [1.25, 1.75]),
                LinearInterpolationDimension([0.0, 1.0]; extrapolation = ExtrapolationType.None, t_eval = [0.25, 0.75]),
            )
        )
        xs = mode == ExtrapolationType.Periodic ? [0.25, 0.75] : [0.75, 0.25]
        sign = mode == ExtrapolationType.Periodic ? 1 : -1
        for itp in (interp, adapt(Array, interp))
            @test itp(1.25, 0.25) == 2xs[1] + 0.25
            @test eval_grid(itp) == [2x + y for x in xs, y in (0.25, 0.75)]
            @test eval_unstructured(itp) == 2xs .+ [0.25, 0.75]
            @test eval_unstructured(itp; derivative_orders = (1, 0)) == fill(2sign, 2)
            @test_throws DataInterpolationsND.ExtrapolationError itp(1.25, 2.0)
        end
    end
end

const folding_calls = Ref(0)
function DataInterpolationsND.fold_extrapolation(dim::DataInterpolationsND.AbstractInterpolationDimension, x::UnfoldedQuery)
    folding_calls[] += 1
    return x, true
end
DataInterpolationsND.search_value(x::UnfoldedQuery) = x.value
Base.promote_rule(::Type{UnfoldedQuery}, ::Type{Float64}) = Float64
Base.convert(::Type{Float64}, x::UnfoldedQuery) = x.value
Base.one(::Type{UnfoldedQuery}) = 1.0
Base.zero(::Type{UnfoldedQuery}) = 0.0
Base.:-(a::UnfoldedQuery, b::Number) = a.value - b
Base.:-(a::Number, b::UnfoldedQuery) = a - b.value
Base.:<(a::UnfoldedQuery, b::Real) = a.value < b
Base.:>(a::UnfoldedQuery, b::Real) = a.value > b

@testset "Non-folding paths bypass coordinate folding" begin
    for mode in (ExtrapolationType.Constant, ExtrapolationType.Linear, ExtrapolationType.Extension, ExtrapolationType.None),
            kind in (:constant, :linear, :spline)
        xs = UnfoldedQuery.([0.25, 0.75])
        folding_calls[] = 0
        dim = if kind == :spline
            BSplineInterpolationDimension([0.0, 0.5, 1.0], 2; t_eval = xs, extrapolation = mode)
        elseif kind == :linear
            LinearInterpolationDimension([0.0, 0.5, 1.0]; t_eval = xs, extrapolation = mode)
        else
            ConstantInterpolationDimension([0.0, 0.5, 1.0]; t_eval = xs, extrapolation = mode)
        end
        interp = NDInterpolation(kind == :spline ? [0.0, 1.0, 2.0, 3.0] : [0.0, 1.0, 2.0], dim)
        scalar = interp.(xs)
        @test eval_grid(interp) == scalar
        @test eval_unstructured(interp) == scalar
        @test folding_calls[] == 0
    end
    # This control proves the counter detects an active folding path.
    folding_calls[] = 0
    interp = NDInterpolation([0.0, 1.0], LinearInterpolationDimension([0.0, 1.0]; extrapolation = ExtrapolationType.Periodic))
    interp(UnfoldedQuery(0.25))
    @test folding_calls[] > 0
end
