using CUDA
using BenchmarkTools
using LinearAlgebra


X = CUDA.rand(2^10, 2^10)
Y = CUDA.rand(2^10, 2^10)
Z = CuArray{Float32, 2}(undef, 2^10, 2^10);


# using LinearAlgebra.mul!
@btime mul!($Z,$X,$Y);

# using cuBLAS
@btime CUDA.@sync $X * $Y;
