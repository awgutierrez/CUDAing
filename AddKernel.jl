using CUDA
using BenchmarkTools

function kvadd!(C, A, B)
    i = threadIdx().x + (blockIdx().x - 1) * blockDim().x
    if i <= length(A)
        @inbounds C[i] = A[i] + B[i]
    end
    return
end

A, B = CUDA.ones(2^10)*2, CUDA.ones(2^10)*3;
C = similar(A);

nthreads = 256
numblocks = cld(length(A), nthreads)

@btime CUDA.@sync @cuda threads = nthreads blocks=numblocks kvadd!($C, $A, $B)

@assert all(Array(C) .== 5.0)
