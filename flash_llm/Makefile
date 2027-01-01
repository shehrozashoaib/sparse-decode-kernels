# nvcc 12.4 and cuBLAS come from the anaconda base install on this machine.
NVCC     ?= nvcc
CUDA_LIB ?= $(HOME)/anaconda3/lib

flash_bench: main.cu kernels.cuh formats.h
	$(NVCC) -O3 -std=c++17 -arch=sm_89 -lineinfo -o $@ main.cu -L$(CUDA_LIB) -lcublas -Xlinker -rpath=$(CUDA_LIB)

clean:
	rm -f flash_bench
