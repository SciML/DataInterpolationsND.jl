using DataInterpolationsND, Adapt, Test

# A stand-in for a device adaptor: arrays become another concrete array type (views).
struct StandInAdaptor end
Adapt.adapt_storage(::StandInAdaptor, x::Array) = view(x, ntuple(_ -> Colon(), ndims(x))...)

@testset "adapt keeps the B-spline degree type parameter" begin
    adaptor = StandInAdaptor()
    for degrees in ((1,), (3,), (1, 3), (3, 2))
        dims = ntuple(length(degrees)) do i
            BSplineInterpolationDimension(collect(0.0:1.0:(3 + i)), degrees[i])
        end
        u = rand(ntuple(i -> length(dims[i].t) + degrees[i] - 1, length(dims))...)
        itp = NDInterpolation(u, dims)
        for x in (dims[1], itp)
            @test isconcretetype(Base.promote_op(Adapt.adapt, typeof(adaptor), typeof(x)))
            @test @inferred(Adapt.adapt(adaptor, x)) isa typeof(x).name.wrapper
        end
        adapted = Adapt.adapt(adaptor, itp)
        @test adapted.u isa SubArray
        # the degree `D` is kept as a type parameter
        @test [typeof(d).parameters[end] for d in adapted.interp_dims] == collect(degrees)
        point = ntuple(i -> 0.5 + 0.37i, length(degrees))
        @test adapted(point...) == itp(point...)
    end
end
