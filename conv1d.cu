#include <cuda_runtime.h>

// Goal: implement a conv1d kernel from scratch

__global__ void conv1d(
	const float* __restrict__ x, 
	const float* __restrict__ w, 
	float* __restrict__ y,
	int L,
	int K
) {
	// kernel layout
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	
	if (i >= L - K + 1) return;

	float acc = 0.0f;

	// data layout
	for (int k=0; k<K; ++k) {
		acc = fmaf(x[i+k], w[k], acc);
	}
	y[i] = acc;
}

int main() {
	int T = 256;
	int N = L 

}
