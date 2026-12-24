#include <cuda_runtime.h>
#include <vector>
#include <iostream>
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
	// problem dimensions
	int L = 1024;
	int K = 5;
	int N = L - K + 1;

	// launch config
	int T = 256;
	int blocks = (N + T - 1) / T;

	std::vector<float> h_x(L, 1.0f);
	std::vector<float> h_w(K, 2.0f);
	std::vector<float> h_y(N);

	float *d_x, *d_y, *d_w;

	cudaMalloc(&d_x, L * sizeof(float));
	cudaMalloc(&d_w, K * sizeof(float));
	cudaMalloc(&d_y, N * sizeof(float));

	cudaMemcpy(d_x, h_x.data(), L*sizeof(float), cudaMemcpyHostToDevice);
	cudaMemcpy(d_w, h_w.data(), K*sizeof(float), cudaMemcpyHostToDevice);
	
	conv1d<<<blocks, T>>>(d_x, d_w, d_y, L, K);

	cudaDeviceSynchronize();
	
	cudaMemcpy(h_y.data(), d_y, N*sizeof(float), cudaMemcpyDeviceToHost);

	std::cout << "y[0] = " << h_y[0] << std::endl;
	cudaFree(d_x);
	cudaFree(d_w);
	cudaFree(d_y);
	return 0;
}
