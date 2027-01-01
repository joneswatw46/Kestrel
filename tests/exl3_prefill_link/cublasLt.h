// Opaque types needed to compile Basalt's forwarders without a toolkit.
#pragma once
using cublasLtHandle_t = void*;
using cublasLtMatrixLayout_t = void*;
using cublasLtMatmulDesc_t = void*;
using cublasLtMatmulPreference_t = void*;
using cublasLtMatmulDescAttributes_t = int;
using cublasLtMatmulAlgoConfigAttributes_t = int;
using cublasLtMatmulPreferenceAttributes_t = int;
struct cublasLtMatmulAlgo_t;
struct cublasLtMatmulHeuristicResult_t;
