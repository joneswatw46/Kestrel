// Reuse the other stubs, but require an external cudaMemcpy just like the toolkit.
#pragma once
#include <cstddef>
#define cudaMemcpy unused_inline_cudaMemcpy
#include "../cuda_runtime.h"
#undef cudaMemcpy
extern "C" cudaError_t cudaMemcpy(void*, const void*, std::size_t, int);
