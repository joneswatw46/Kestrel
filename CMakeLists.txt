cmake_minimum_required(VERSION 3.20)
project(Kestrel LANGUAGES CXX)

find_package(simdjson CONFIG REQUIRED)
add_library(kestrel src/checkpoint.cpp src/layout.cpp)
target_include_directories(kestrel PUBLIC src)
target_compile_features(kestrel PUBLIC cxx_std_20)
target_link_libraries(kestrel PRIVATE simdjson::simdjson)

add_executable(kestrel-inspect src/inspect.cpp)
target_link_libraries(kestrel-inspect PRIVATE kestrel)

include(CTest)
option(KESTREL_LOAD_BENCH "Build the POSIX CPU checkpoint comparison" OFF)
if(KESTREL_LOAD_BENCH)
  find_package(OpenSSL REQUIRED COMPONENTS Crypto)
  add_executable(kestrel-load bench/load.cpp bench/plan.cpp)
  target_link_libraries(kestrel-load PRIVATE kestrel OpenSSL::Crypto)
endif()
if(BUILD_TESTING)
  find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter)
  foreach(suite IN ITEMS read failures)
    add_test(NAME checkpoint-${suite}
             COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixture.py
                     $<TARGET_FILE:kestrel-inspect> ${suite})
  endforeach()
  if(KESTREL_LOAD_BENCH)
    add_test(NAME load-cache COMMAND Python3::Interpreter
             ${CMAKE_CURRENT_SOURCE_DIR}/tests/load_cache.py $<TARGET_FILE:kestrel-load>)
    set_tests_properties(load-cache PROPERTIES TIMEOUT 60)
  endif()
endif()
