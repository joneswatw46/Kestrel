set(CUDAToolkit_FOUND TRUE)
set(CUDAToolkit_INCLUDE_DIRS "${CMAKE_CURRENT_LIST_DIR}")
add_library(CUDA::cudart INTERFACE IMPORTED)
if(WITH_CUBLAS_TARGET)
  add_library(CUDA::cublas INTERFACE IMPORTED)
  # Even when available, linking the imported target would bypass the loader.
  target_compile_definitions(CUDA::cublas INTERFACE DIRECT_CUBLAS_LINK)
endif()
