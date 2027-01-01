// Link only. No device calls are executed by the CPU test.
#pragma once
using cudaError_t = int;
using cudaEvent_t = void*;
enum { cudaSuccess, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost };
cudaError_t cudaGetDeviceCount(int*);
inline const char* cudaGetErrorString(int) { return "CPU link fixture"; }
inline int cudaMalloc(...) { return 0; }
inline int cudaMemcpy(...) { return 0; }
inline int cudaFree(...) { return 0; }
inline int cudaDeviceSynchronize() { return 0; }
inline int cudaEventCreate(...) { return 0; }
inline int cudaEventRecord(...) { return 0; }
inline int cudaEventSynchronize(...) { return 0; }
inline int cudaEventElapsedTime(...) { return 0; }
inline int cudaEventDestroy(...) { return 0; }
