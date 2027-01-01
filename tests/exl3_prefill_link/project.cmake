# Injected only into the nested CPU build of Kestrel. Configure the real GPU
# test target and compile its host-only .cu as C++, without probing for nvcc.
list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}")
set_source_files_properties(tests/exl3_prefill.cu PROPERTIES LANGUAGE CXX)

function(enable_language language)
  if(NOT language STREQUAL "CUDA")
    _enable_language(${ARGV})
  endif()
endfunction()

function(add_subdirectory dir)
  if(NOT dir STREQUAL "third_party/basalt")
    _add_subdirectory(${ARGV})
    return()
  endif()
  # Keep the real loader, including its exported symbols and link interface.
  set(CMAKE_CXX_STANDARD 20)
  set(BASALT_CUDA_RUNPATH OFF)
  include(third_party/basalt/cmake/platform.cmake)
  include(third_party/basalt/cmake/cublas.cmake)
  add_library(kernels STATIC "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/kernels.cpp")
  target_include_directories(kernels PRIVATE "${BASALT_CMAKE_ROOT}/include")
  add_library(kernels_cpu INTERFACE)
endfunction()
