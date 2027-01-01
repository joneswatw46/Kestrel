// CPU link fixture only. Use the same C symbol names as the CUDA headers.
#pragma once
#ifdef DIRECT_CUBLAS_LINK
#error EXL3 prefill must use the Basalt loader even when CUDA::cublas exists
#endif
#define CUBLAS_VER_MAJOR 0
#define CUBLASWINAPI
#define cublasCreate cublasCreate_v2
#define cublasDestroy cublasDestroy_v2
using cublasHandle_t = void*;
using cudaStream_t = void*;
using cublasStatus_t = int;
using cublasMath_t = int;
using cublasPointerMode_t = int;
using cublasOperation_t = int;
using cublasComputeType_t = int;
using cublasGemmAlgo_t = int;
using cudaDataType = int;
using cudaDataType_t = int;
using libraryPropertyType = int;
enum { CUBLAS_STATUS_SUCCESS, CUBLAS_STATUS_NOT_SUPPORTED, CUBLAS_OP_T, CUBLAS_OP_N, CUDA_R_16F, CUDA_R_32F,
       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT, MAJOR_VERSION, MINOR_VERSION, PATCH_LEVEL };

extern "C" cublasStatus_t cublasCreate(cublasHandle_t*);
extern "C" cublasStatus_t cublasDestroy(cublasHandle_t);
extern "C" cublasStatus_t cublasGemmEx(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
                                      const void*, const void*, cudaDataType, int, const void*, cudaDataType, int,
                                      const void*, void*, cudaDataType, int, cublasComputeType_t, cublasGemmAlgo_t);
