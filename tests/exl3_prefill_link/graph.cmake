# Configure the real Basalt subdirectories without compiling any device code.
# Its build-tool check asks nvcc for the toolkit version before project().
set(CMAKE_CUDA_COMPILER "${CMAKE_CURRENT_BINARY_DIR}/nvcc-version")
file(WRITE "${CMAKE_CUDA_COMPILER}" [=[#!/bin/sh
[ "$1" = "--version" ] || exit 1
echo "CPU configure fixture, release 13.0"
]=])
file(CHMOD "${CMAKE_CUDA_COMPILER}" PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE)
set(CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_LIST_DIR}")
macro(project name)
  set(project_args ${ARGN})
  list(REMOVE_ITEM project_args CUDA)
  _project(${name} ${project_args})
endmacro()

# Include optional host targets when their development libraries are installed.
find_package(ZLIB QUIET)
set(KESTREL_PNG "${ZLIB_FOUND}")
find_path(PCRE2_INCLUDE_DIR pcre2.h)
find_library(PCRE2_LIBRARY NAMES pcre2-8)
if(PCRE2_INCLUDE_DIR AND PCRE2_LIBRARY)
  set(KESTREL_TEKKEN ON)
endif()

function(check_fixture_targets)
  foreach(target IN ITEMS basalt model_mistral5 model_museglimmer vision_cuda kestrel-exl3-prefill-gpu-test)
    if(NOT TARGET ${target})
      message(FATAL_ERROR "Missing target in the CPU configure fixture: ${target}")
    endif()
  endforeach()
  if((WITH_CUBLAS_TARGET AND NOT TARGET CUDA::cublas) OR (NOT WITH_CUBLAS_TARGET AND TARGET CUDA::cublas))
    message(FATAL_ERROR "Unexpected CUDA::cublas target state")
  endif()
endfunction()
cmake_language(DEFER CALL check_fixture_targets)
