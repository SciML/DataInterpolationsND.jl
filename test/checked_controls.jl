using Test, DataInterpolationsND, OffsetArrays

d = BSplineInterpolationDimension(
    [0.0, 1.0], 1;
    t_eval = [0.5], max_derivative_order_eval = 1
)
for controls in (
        OffsetArray([10.0, 20.0], 2:3),
        OffsetArray(view([123.0, 10.0, 20.0, 30.0], 2:3), 2:3),
    )
    a = NDInterpolation(controls, d)
    @test_throws BoundsError a(0.5; derivative_orders = (1,))
    @test_throws BoundsError eval_grid!(zeros(1), a; derivative_orders = (1,))
    @test_throws BoundsError eval_unstructured!(zeros(1), a; derivative_orders = (1,))
end
a = NDInterpolation(OffsetArray([0.0 1.0; 1.0 5.0], 1:2, 0:1), d)
out = OffsetArray(zeros(2), 0:1)
@test a(out, 0.5; derivative_orders = (1,)) === out
@test collect(out) == [1.0, 4.0]
for evaluate! in (eval_grid!, eval_unstructured!)
    buffer = OffsetArray(zeros(1, 2), 1:1, 0:1)
    @test evaluate!(buffer, a; derivative_orders = (1,)) === buffer
    @test parent(buffer) == [1.0 4.0]
end
