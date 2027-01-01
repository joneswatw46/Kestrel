# Injected only into the nested CPU build of Kestrel. Configure the real GPU
# test target and compile its host-only .cu as C++, without probing for nvcc.
list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}")
# Device-only executables also need a linker language to generate build files.
file(GLOB cuda_sources "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.cu" "${CMAKE_CURRENT_SOURCE_DIR}/bench/*.cu")
set_source_files_properties(${cuda_sources} PROPERTIES LANGUAGE CXX)

function(enable_language language)
  if(NOT language STREQUAL "CUDA")
    _enable_language(${ARGV})
  endif()
endfunction()

if(CHECK_BASALT_GRAPH)
  include("${CMAKE_CURRENT_LIST_DIR}/graph.cmake")
  return()
endif()

# The separate link test needs only host objects, even on CPU toolchains
# that do not meet the full Basalt project's CMake and compiler minimums.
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
