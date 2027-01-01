// Host-only Loader::run tests. There is no device or pinned staging here.
#pragma once

#include <cstdlib>

using cudaError_t = int;
using cudaEvent_t = void*;
using cudaStream_t = void*;
enum {
    cudaSuccess, cudaErrorInvalidDevice, cudaStreamNonBlocking, cudaEventDisableTiming,
    cudaMemcpyDeviceToHost, cudaMemcpyHostToDevice, cudaHostAllocPortable
};
inline int cudaGetDevice(int*) { return cudaErrorInvalidDevice; }
inline const char* cudaGetErrorString(int) { return "no device"; }
inline int cudaGetLastError() { return cudaSuccess; }
inline int cudaHostAlloc(...) { return cudaErrorInvalidDevice; }
inline int cudaFreeHost(...) { std::abort(); }
inline int cudaSetDevice(...) { std::abort(); }
inline int cudaStreamCreateWithFlags(...) { std::abort(); }
inline int cudaEventCreateWithFlags(...) { std::abort(); }
inline int cudaStreamDestroy(...) { std::abort(); }
inline int cudaEventDestroy(...) { std::abort(); }
inline int cudaDeviceSynchronize(...) { std::abort(); }
inline int cudaEventSynchronize(...) { std::abort(); }
inline int cudaStreamSynchronize(...) { std::abort(); }
inline int cudaMemcpyAsync(...) { std::abort(); }
inline int cudaMemcpyPeerAsync(...) { std::abort(); }
inline int cudaEventRecord(...) { std::abort(); }
