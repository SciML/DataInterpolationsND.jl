using Test
ka_loaded() = any(id -> id.name == "KernelAbstractions", keys(Base.loaded_modules))
@test !ka_loaded()
using DataInterpolationsND
@test !ka_loaded()
dim = LinearInterpolationDimension([0.0, 1.0]; t_eval = [0.25, 0.75])
itp = NDInterpolation([0.0 1.0; 1.0 2.0], (dim, dim))
@test eval_grid(itp) == [0.5 1.0; 1.0 1.5]
@test eval_unstructured(itp) == [0.5, 1.5]
@test !ka_loaded()
packed_dim = ConstantInterpolationDimension([0.0, 1.0]; t_eval = ones(65538))
packed_itp = NDInterpolation([true, true], packed_dim)
for evaluate! in (eval_grid!, eval_unstructured!)
    output = falses(65538)
    @test evaluate!(output, packed_itp) === output
    @test all(output)
end
@test !ka_loaded()
