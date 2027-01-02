cmake_minimum_required(VERSION 3.20)
project(Kestrel LANGUAGES CXX)

find_package(simdjson CONFIG REQUIRED)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
set(KESTREL_OPENSSL_INCLUDES ${OPENSSL_INCLUDE_DIR})
if(EXISTS "${OPENSSL_INCLUDE_DIR}/x86_64-linux-gnu/openssl/opensslconf.h")
  list(APPEND KESTREL_OPENSSL_INCLUDES "${OPENSSL_INCLUDE_DIR}/x86_64-linux-gnu")
endif()
add_library(kestrel src/checkpoint.cpp src/layout.cpp src/image_layout.cpp src/image_pixels.cpp)
target_include_directories(kestrel PUBLIC src)
target_compile_features(kestrel PUBLIC cxx_std_20)
target_link_libraries(kestrel PRIVATE simdjson::simdjson)

add_executable(kestrel-inspect src/inspect.cpp)
target_include_directories(kestrel-inspect PRIVATE bench)
target_link_libraries(kestrel-inspect PRIVATE kestrel)

add_executable(kestrel-run src/launch.cpp src/plan.cpp src/nano_exl3.cpp)
target_compile_features(kestrel-run PRIVATE cxx_std_20)
target_compile_definitions(kestrel-run PRIVATE KESTREL_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
target_include_directories(kestrel-run PRIVATE src ${KESTREL_OPENSSL_INCLUDES})
target_link_libraries(kestrel-run PRIVATE OpenSSL::Crypto)
set_target_properties(kestrel-run PROPERTIES OUTPUT_NAME kestrel)

include(CTest)
option(KESTREL_BASALT "Build the vendored Basalt 0.12.0 mistral5 and museglimmer cores" OFF)
if(KESTREL_BASALT AND BUILD_TESTING)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  # Basalt host objects include cuda_runtime.h. A parent CUDA enable can leave
  # CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES empty, so keep the toolkit include visible.
  include_directories(SYSTEM ${CUDAToolkit_INCLUDE_DIRS})
endif()
if(KESTREL_BASALT)
  set(BASALT_MODELS "mistral5;museglimmer" CACHE STRING "Kestrel builds mistral5 and museglimmer" FORCE)
  set(PEER_ADA OFF CACHE BOOL "Kestrel V1 disables Ada peer kernels" FORCE)
  set(PEER_AMPERE OFF CACHE BOOL "Kestrel V1 disables Ampere peer kernels" FORCE)
  set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "Kestrel V1 is SM120" FORCE)
  set(BASALT_PYTHON_ENV OFF CACHE BOOL "Kestrel V1 does not sync Basalt serve venv" FORCE)
  set(_kestrel_build_testing ${BUILD_TESTING})
  set(BUILD_TESTING OFF CACHE BOOL "Basalt tests stay off in the Kestrel tree" FORCE)
  add_subdirectory(third_party/basalt)
  set(BUILD_TESTING ${_kestrel_build_testing} CACHE BOOL "Build the testing tree." FORCE)
  if(TARGET expert_tier)
    target_sources(expert_tier PRIVATE third_party/basalt/src/core/down_image.cpp)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
      target_compile_definitions(expert_tier PUBLIC KESTREL_DOWN_CACHE=1)
    endif()
    target_include_directories(expert_tier PRIVATE ${KESTREL_OPENSSL_INCLUDES})
    target_link_libraries(expert_tier PRIVATE OpenSSL::Crypto)
  endif()
  if(TARGET model_mistral5)
    target_compile_definitions(model_mistral5 PRIVATE KESTREL_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    target_include_directories(model_mistral5 PRIVATE ${KESTREL_OPENSSL_INCLUDES} ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(model_mistral5 PRIVATE OpenSSL::Crypto)
  endif()
  if(TARGET model_museglimmer)
    target_compile_definitions(model_museglimmer PRIVATE KESTREL_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    target_include_directories(model_museglimmer PRIVATE ${KESTREL_OPENSSL_INCLUDES} ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(model_museglimmer PRIVATE OpenSSL::Crypto)
  endif()
  if(TARGET basalt)
    target_include_directories(basalt PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  endif()
endif()
option(KESTREL_PNG "Build the bounded Nano RGB8/RGBA8 PNG decoder" OFF)
if(KESTREL_PNG)
  find_package(ZLIB REQUIRED)
  target_sources(kestrel PRIVATE src/image_png.cpp)
  target_link_libraries(kestrel PRIVATE ZLIB::ZLIB)
endif()
option(KESTREL_LOAD_BENCH "Build the POSIX CPU checkpoint comparison" OFF)
option(KESTREL_SM120 "Build the full checkpoint benchmark and SM120 verification" OFF)
option(KESTREL_TEKKEN "Enable pinned Nano 95B text and single-user chat inputs" OFF)
if(KESTREL_TEKKEN AND (BUILD_TESTING OR KESTREL_SM120))
  find_package(OpenSSL REQUIRED COMPONENTS Crypto)
  find_path(PCRE2_INCLUDE_DIR pcre2.h REQUIRED)
  find_library(PCRE2_LIBRARY NAMES pcre2-8 REQUIRED)
endif()
if(KESTREL_SM120)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  find_package(OpenSSL REQUIRED COMPONENTS Crypto)
  add_executable(kestrel-fp8 bench/fp8.cu)
  target_link_libraries(kestrel-fp8 PRIVATE CUDA::cudart)
  set_target_properties(kestrel-fp8 PROPERTIES CUDA_ARCHITECTURES 120-real
                        CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
  add_executable(kestrel-prefix bench/prefix.cu bench/plan.cpp bench/startup.cpp)
  target_link_libraries(kestrel-prefix PRIVATE kestrel CUDA::cudart OpenSSL::Crypto)
  if(KESTREL_TEKKEN)
    target_sources(kestrel-prefix PRIVATE bench/tekken.cpp)
    if(KESTREL_PNG)
      target_sources(kestrel-prefix PRIVATE bench/png_prompt.cpp bench/vision_prefill.cpp
                     bench/vision_patch.cu bench/vision_weights.cpp)
      target_compile_definitions(kestrel-prefix PRIVATE KESTREL_IMAGE_CHAT)
    endif()
    target_compile_definitions(kestrel-prefix PRIVATE KESTREL_TEKKEN)
    target_include_directories(kestrel-prefix PRIVATE ${PCRE2_INCLUDE_DIR})
    target_link_libraries(kestrel-prefix PRIVATE simdjson::simdjson ${PCRE2_LIBRARY})
    if(BUILD_TESTING)
      add_executable(kestrel-prompt-test tests/image_prompt.cpp bench/tekken.cpp bench/plan.cpp)
      if(KESTREL_PNG)
        target_sources(kestrel-prompt-test PRIVATE bench/png_prompt.cpp)
        target_compile_definitions(kestrel-prompt-test PRIVATE KESTREL_PNG)
      endif()
      target_include_directories(kestrel-prompt-test PRIVATE bench ${PCRE2_INCLUDE_DIR})
      target_link_libraries(kestrel-prompt-test PRIVATE kestrel simdjson::simdjson
                            OpenSSL::Crypto ${PCRE2_LIBRARY})
    endif()
  endif()
  set_target_properties(kestrel-prefix PROPERTIES CUDA_ARCHITECTURES 120-real
                        CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
  add_executable(kestrel-sm120 bench/full.cpp bench/plan.cpp bench/decode.cu)
  target_link_libraries(kestrel-sm120 PRIVATE kestrel OpenSSL::Crypto CUDA::cudart)
  set_target_properties(kestrel-sm120 PROPERTIES CUDA_ARCHITECTURES 120-real CUDA_STANDARD 17)
  if(BUILD_TESTING)
    add_test(NAME sm120-decode COMMAND kestrel-sm120 --self-test)
    add_executable(kestrel-kv-gpu-test tests/kv_gpu.cu)
    target_include_directories(kestrel-kv-gpu-test PRIVATE bench src)
    target_link_libraries(kestrel-kv-gpu-test PRIVATE CUDA::cudart)
    set_target_properties(kestrel-kv-gpu-test PROPERTIES CUDA_ARCHITECTURES 120-real
                          CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    add_test(NAME sm120-kv-page COMMAND kestrel-kv-gpu-test)
    set_tests_properties(sm120-kv-page PROPERTIES LABELS "sm120")
    add_executable(kestrel-kv-read-test tests/kv_read.cu)
    target_include_directories(kestrel-kv-read-test PRIVATE bench src)
    target_link_libraries(kestrel-kv-read-test PRIVATE CUDA::cudart)
    set_target_properties(kestrel-kv-read-test PROPERTIES CUDA_ARCHITECTURES 120-real
                          CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    add_test(NAME sm120-kv-read COMMAND kestrel-kv-read-test)
    set_tests_properties(sm120-kv-read PROPERTIES LABELS "sm120")
    add_executable(kestrel-kv-attention-test tests/kv_attention.cu)
    target_include_directories(kestrel-kv-attention-test PRIVATE bench src)
    target_link_libraries(kestrel-kv-attention-test PRIVATE CUDA::cudart)
    set_target_properties(kestrel-kv-attention-test PROPERTIES CUDA_ARCHITECTURES 120-real
                          CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    add_test(NAME sm120-kv-attention COMMAND kestrel-kv-attention-test)
    set_tests_properties(sm120-kv-attention PROPERTIES LABELS "sm120")
    find_package(Threads REQUIRED)
    add_executable(kestrel-vision-test tests/vision_weights.cpp bench/vision_weights.cpp)
    target_include_directories(kestrel-vision-test PRIVATE bench)
    target_link_libraries(kestrel-vision-test PRIVATE kestrel CUDA::cudart Threads::Threads)
    add_executable(kestrel-patch-test bench/vision_patch.cu bench/vision_weights.cpp
                   tests/vision_patch.cpp)
    target_include_directories(kestrel-patch-test PRIVATE bench)
    target_link_libraries(kestrel-patch-test PRIVATE kestrel CUDA::cudart Threads::Threads)
    set_target_properties(kestrel-patch-test PROPERTIES CUDA_ARCHITECTURES 120-real
                          CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    add_executable(kestrel-vision-text-test bench/prefix.cu bench/plan.cpp bench/startup.cpp
                   bench/vision_weights.cpp tests/vision_text.cpp)
    target_compile_definitions(kestrel-vision-text-test PRIVATE KESTREL_TEST_VISION)
    target_include_directories(kestrel-vision-text-test PRIVATE bench)
    target_link_libraries(kestrel-vision-text-test PRIVATE kestrel CUDA::cudart
                          OpenSSL::Crypto Threads::Threads)
    set_target_properties(kestrel-vision-text-test PROPERTIES CUDA_ARCHITECTURES 120-real
                          CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
  endif()
endif()
if(KESTREL_LOAD_BENCH)
  find_package(OpenSSL REQUIRED COMPONENTS Crypto)
  add_executable(kestrel-load bench/load.cpp bench/plan.cpp)
  target_link_libraries(kestrel-load PRIVATE kestrel OpenSSL::Crypto)
endif()
if(BUILD_TESTING)
  find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter)
  foreach(suite IN ITEMS tp1 native sm120_gate full_index service_budget context_plan kv_capacity fp8_kv kv_page kv_page_codec
                         kv_prefill kv_slot kv_prefill_replay kv_budget kv_storage dsa_select dsa_rows dsa_replay dsa_scale dsa_audit
                         chat_response chat_request chat_utf8 chat_delivery chat_endpoint)
    add_executable(kestrel-${suite}-test tests/${suite}.cpp)
    target_include_directories(kestrel-${suite}-test PRIVATE bench src)
    target_compile_features(kestrel-${suite}-test PRIVATE cxx_std_20)
    add_test(NAME ${suite} COMMAND kestrel-${suite}-test)
    set_tests_properties(${suite} PROPERTIES LABELS "tp1")
  endforeach()
  target_link_libraries(kestrel-chat_response-test PRIVATE simdjson::simdjson)
  target_link_libraries(kestrel-chat_request-test PRIVATE simdjson::simdjson)
  target_link_libraries(kestrel-chat_utf8-test PRIVATE simdjson::simdjson)
  target_link_libraries(kestrel-chat_delivery-test PRIVATE simdjson::simdjson)
  target_link_libraries(kestrel-chat_endpoint-test PRIVATE simdjson::simdjson)
  if(UNIX)
    add_executable(kestrel-chat-http-test tests/chat_http.cpp)
    if(NOT KESTREL_TEKKEN)
      target_link_libraries(kestrel-chat-http-test PRIVATE kestrel simdjson::simdjson)
    endif()
    add_test(NAME chat_http COMMAND kestrel-chat-http-test)
    set_tests_properties(chat_http PROPERTIES LABELS tp1 TIMEOUT 30)
    add_test(NAME chat_prompt COMMAND Python3::Interpreter -B
             ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_chat_prompt.py)
    set_tests_properties(chat_prompt PROPERTIES LABELS tp1 TIMEOUT 120)
    add_test(NAME resident_image_launcher COMMAND Python3::Interpreter -B
             ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_resident_image.py)
    set_tests_properties(resident_image_launcher PROPERTIES LABELS tp1 TIMEOUT 60)
  endif()
  if(KESTREL_TEKKEN)
    add_library(kestrel-chat-codec-test STATIC bench/tekken.cpp bench/plan.cpp)
    if(KESTREL_PNG)
      target_sources(kestrel-chat-codec-test PRIVATE bench/png_prompt.cpp)
      target_compile_definitions(kestrel-chat-codec-test PUBLIC KESTREL_IMAGE_CHAT)
      add_executable(kestrel-resident-image-test tests/resident_image.cpp)
      target_link_libraries(kestrel-resident-image-test PRIVATE kestrel-chat-codec-test)
      add_test(NAME resident_image COMMAND kestrel-resident-image-test)
      set_tests_properties(resident_image PROPERTIES LABELS tp1)
    endif()
    target_include_directories(kestrel-chat-codec-test PUBLIC bench PRIVATE ${PCRE2_INCLUDE_DIR})
    target_link_libraries(kestrel-chat-codec-test PUBLIC kestrel simdjson::simdjson
                          PRIVATE OpenSSL::Crypto ${PCRE2_LIBRARY})
    if(UNIX)
      target_link_libraries(kestrel-chat-http-test PRIVATE kestrel-chat-codec-test)
      target_compile_definitions(kestrel-chat-http-test PRIVATE KESTREL_CHAT_TEKKEN)
    endif()
    add_executable(kestrel-chat-encode-test tests/chat_encode.cpp)
    target_link_libraries(kestrel-chat-encode-test PRIVATE kestrel-chat-codec-test)
    add_test(NAME chat_encode COMMAND kestrel-chat-encode-test)
    set_tests_properties(chat_encode PROPERTIES LABELS tp1)
  endif()
  add_test(NAME sm120-compare COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_sm120_compare.py)
  set_tests_properties(sm120-compare PROPERTIES LABELS "tp1")
  add_test(NAME weight-plan COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/weight_plan.py $<TARGET_FILE:kestrel-inspect>)
  set_tests_properties(weight-plan PROPERTIES LABELS "tp1")
  add_test(NAME launch-reject COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_launch.py $<TARGET_FILE:kestrel-run>)
  set_tests_properties(launch-reject PROPERTIES LABELS "tp1")
  add_test(NAME text-service COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_text_service.py $<TARGET_FILE:kestrel-run>)
  set_tests_properties(text-service PROPERTIES LABELS "tp1" TIMEOUT 120)
  add_test(NAME auto-tune COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_autotune.py $<TARGET_FILE:kestrel-run>)
  set_tests_properties(auto-tune PROPERTIES LABELS "tp1" TIMEOUT 120)
  add_test(NAME tekken-split COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_tekken_split.py)
  set_tests_properties(tekken-split PROPERTIES LABELS "tp1")
  add_test(NAME muse-tok COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_muse_tok.py)
  set_tests_properties(muse-tok PROPERTIES LABELS "tp1" TIMEOUT 30)
  add_executable(kestrel-kir-mapping-test tests/kir_mapping.cpp src/plan.cpp src/nano_exl3.cpp)
  target_include_directories(kestrel-kir-mapping-test PRIVATE src ${KESTREL_OPENSSL_INCLUDES})
  target_compile_features(kestrel-kir-mapping-test PRIVATE cxx_std_20)
  target_compile_definitions(kestrel-kir-mapping-test PRIVATE KESTREL_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(kestrel-kir-mapping-test PRIVATE OpenSSL::Crypto)
  add_test(NAME kir-mapping COMMAND kestrel-kir-mapping-test)
  set_tests_properties(kir-mapping PROPERTIES LABELS "tp1")
  add_executable(kestrel-native-plan-test tests/native_plan.cpp src/plan.cpp src/nano_exl3.cpp)
  target_include_directories(kestrel-native-plan-test PRIVATE src ${KESTREL_OPENSSL_INCLUDES})
  target_compile_features(kestrel-native-plan-test PRIVATE cxx_std_20)
  target_compile_definitions(kestrel-native-plan-test PRIVATE KESTREL_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(kestrel-native-plan-test PRIVATE OpenSSL::Crypto)
  add_test(NAME native-plan COMMAND kestrel-native-plan-test)
  set_tests_properties(native-plan PROPERTIES LABELS "tp1")
  add_test(NAME startup-plan COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_startup_plan.py $<TARGET_FILE:kestrel-run>)
  set_tests_properties(startup-plan PROPERTIES LABELS "tp1")
  add_test(NAME hash-receipt COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_hash_receipt.py $<TARGET_FILE:kestrel-run>)
  set_tests_properties(hash-receipt PROPERTIES LABELS "tp1")
  add_test(NAME layout-identity COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/layout_identity.py $<TARGET_FILE:kestrel-inspect>)
  set_tests_properties(layout-identity PROPERTIES LABELS "tp1")
  add_test(NAME per-tensor-format COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/per_tensor_format.py $<TARGET_FILE:kestrel-inspect>
           $<TARGET_FILE:kestrel-run>)
  set_tests_properties(per-tensor-format PROPERTIES LABELS "tp1")
  add_test(NAME first-load COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_first_load.py $<TARGET_FILE:kestrel-inspect>
           $<TARGET_FILE:kestrel-run>)
  set_tests_properties(first-load PROPERTIES LABELS "tp1")
  add_test(NAME nano-exl3 COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/nano_exl3.py $<TARGET_FILE:kestrel-run>
           $<TARGET_FILE:kestrel-basalt-contract>)
  set_tests_properties(nano-exl3 PROPERTIES LABELS "tp1" TIMEOUT 120)
  add_test(NAME nano-exl3-realweights COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/quant_realweights.py
           --format exl3
           --contract $<TARGET_FILE:kestrel-basalt-contract>
           --cache ${CMAKE_CURRENT_BINARY_DIR}/realweights-cache)
  set_tests_properties(nano-exl3-realweights PROPERTIES LABELS "realweights" TIMEOUT 3600)
  add_test(NAME nano-serve COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nano_serve.py)
  set_tests_properties(nano-serve PROPERTIES LABELS "tp1")
  add_test(NAME mtp-arena COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_mtp_arena.py)
  set_tests_properties(mtp-arena PROPERTIES LABELS "tp1")
  add_test(NAME unpinned-weights COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_unpinned_weights.py $<TARGET_FILE:kestrel-inspect>
           $<TARGET_FILE:kestrel-run>)
  set_tests_properties(unpinned-weights PROPERTIES LABELS "tp1")
  add_executable(kestrel-pack-weights-test tests/kestrel_weights.cpp)
  target_include_directories(kestrel-pack-weights-test PRIVATE src)
  target_compile_features(kestrel-pack-weights-test PRIVATE cxx_std_20)
  add_test(NAME kestrel-pack COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_kestrel_pack.py $<TARGET_FILE:kestrel-inspect>
           $<TARGET_FILE:kestrel-run> $<TARGET_FILE:kestrel-pack-weights-test>)
  set_tests_properties(kestrel-pack PROPERTIES LABELS "tp1" TIMEOUT 180)
  add_executable(kestrel-native-cache-identity-test tests/native_cache_identity.cpp src/plan.cpp src/nano_exl3.cpp)
  target_include_directories(kestrel-native-cache-identity-test PRIVATE src ${KESTREL_OPENSSL_INCLUDES})
  target_compile_features(kestrel-native-cache-identity-test PRIVATE cxx_std_20)
  target_compile_definitions(kestrel-native-cache-identity-test PRIVATE KESTREL_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(kestrel-native-cache-identity-test PRIVATE OpenSSL::Crypto)
  add_test(NAME native-cache-identity COMMAND kestrel-native-cache-identity-test)
  set_tests_properties(native-cache-identity PROPERTIES LABELS "tp1")
  add_test(NAME muse-nvfp4 COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_muse_nvfp4.py $<TARGET_FILE:kestrel-run>)
  set_tests_properties(muse-nvfp4 PROPERTIES LABELS "tp1")
  add_executable(kestrel-muse-native-test tests/muse_native.cpp src/muse_native.cpp src/muse_tokenizer.cpp src/plan.cpp src/nano_exl3.cpp)
  target_include_directories(kestrel-muse-native-test PRIVATE src ${KESTREL_OPENSSL_INCLUDES})
  target_compile_features(kestrel-muse-native-test PRIVATE cxx_std_20)
  target_compile_definitions(kestrel-muse-native-test PRIVATE KESTREL_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(kestrel-muse-native-test PRIVATE simdjson::simdjson OpenSSL::Crypto)
  add_test(NAME muse-native COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_muse_native.py $<TARGET_FILE:kestrel-muse-native-test>)
  set_tests_properties(muse-native PROPERTIES LABELS "tp1")
  add_executable(kestrel-load-order-kplan-test tests/load_order_kplan.cpp src/plan.cpp src/nano_exl3.cpp)
  target_include_directories(kestrel-load-order-kplan-test PRIVATE src ${KESTREL_OPENSSL_INCLUDES})
  target_compile_features(kestrel-load-order-kplan-test PRIVATE cxx_std_20)
  target_compile_definitions(kestrel-load-order-kplan-test PRIVATE KESTREL_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(kestrel-load-order-kplan-test PRIVATE OpenSSL::Crypto)
  add_test(NAME load-order-kplan COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_load_order_kplan.py
           $<TARGET_FILE:kestrel-load-order-kplan-test>
           $<TARGET_FILE:kestrel-muse-native-test>)
  set_tests_properties(load-order-kplan PROPERTIES LABELS "tp1")
  add_test(NAME muse-http COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_muse_http.py $<TARGET_FILE:kestrel-run>)
  set_tests_properties(muse-http PROPERTIES LABELS "tp1" TIMEOUT 120)
  add_test(NAME muse-dflash COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_muse_dflash.py $<TARGET_FILE:kestrel-run>
           $<TARGET_FILE:kestrel-muse-native-test>)
  set_tests_properties(muse-dflash PROPERTIES LABELS "tp1")
  add_test(NAME first-load-hash COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_first_load_hash.py $<TARGET_FILE:kestrel-inspect>)
  set_tests_properties(first-load-hash PROPERTIES LABELS "tp1")
  add_subdirectory(tests/basalt_cpu)
  add_test(NAME basalt-bench COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tools/basalt_bench.py --self-test)
  set_tests_properties(basalt-bench PROPERTIES LABELS "tp1")
  add_test(NAME source-pack COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tools/source_pack.py --self-test)
  set_tests_properties(source-pack PROPERTIES LABELS "tp1")
  set(link_fixture_options -DKESTREL_BASALT=ON -DBUILD_TESTING=ON -DCMAKE_CUDA_ARCHITECTURES=120
      "-DCMAKE_PROJECT_Kestrel_INCLUDE=${CMAKE_CURRENT_SOURCE_DIR}/tests/exl3_prefill_link/project.cmake"
      "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}" "-Dsimdjson_DIR=${simdjson_DIR}"
      "-DOPENSSL_INCLUDE_DIR:PATH=${OPENSSL_INCLUDE_DIR}"
      "-DOPENSSL_CRYPTO_LIBRARY:FILEPATH=${OPENSSL_CRYPTO_LIBRARY}"
      # A toolkit -I in inherited or cached flags outranks the fixture's -isystem stubs.
      -DCMAKE_CXX_FLAGS:STRING= -DCMAKE_C_FLAGS:STRING= -DCMAKE_CUDA_FLAGS:STRING=)
  foreach(with_cublas IN ITEMS OFF ON)
    add_test(NAME exl3-prefill-link-${with_cublas}
      COMMAND "${CMAKE_CTEST_COMMAND}" --build-and-test "${CMAKE_CURRENT_SOURCE_DIR}"
              "${CMAKE_CURRENT_BINARY_DIR}/exl3-prefill-link-${with_cublas}"
              --build-generator "${CMAKE_GENERATOR}" --build-target kestrel-exl3-prefill-gpu-test
              --build-noclean --build-options ${link_fixture_options} -DWITH_CUBLAS_TARGET=${with_cublas})
    set_tests_properties(exl3-prefill-link-${with_cublas} PROPERTIES LABELS "tp1")

    # Basalt requires CMake 3.24 and GCC 13+ or Clang. The version probe uses sh.
    if(UNIX AND CMAKE_VERSION VERSION_GREATER_EQUAL 3.24 AND
       (CMAKE_CXX_COMPILER_ID MATCHES "Clang" OR
        (CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 13)))
      add_test(NAME cublas-targets-${with_cublas}
        COMMAND "${CMAKE_COMMAND}" -S "${CMAKE_CURRENT_SOURCE_DIR}"
                -B "${CMAKE_CURRENT_BINARY_DIR}/cublas-targets-${with_cublas}" -G "${CMAKE_GENERATOR}"
                ${link_fixture_options} -DWITH_CUBLAS_TARGET=${with_cublas}
                -DCHECK_BASALT_GRAPH=ON -DKESTREL_SM120=ON -DKESTREL_LOAD_BENCH=ON
                -DCMAKE_MESSAGE_LOG_LEVEL=VERBOSE)
      set_tests_properties(cublas-targets-${with_cublas} PROPERTIES LABELS "tp1")
    endif()
  endforeach()
  if(TEST cublas-targets-ON)
    add_test(NAME link-fixture-isolation COMMAND Python3::Interpreter -B
             "${CMAKE_CURRENT_SOURCE_DIR}/tests/exl3_prefill_link/test_isolation.py"
             "${CMAKE_COMMAND}" "${CMAKE_CTEST_COMMAND}" "${CMAKE_GENERATOR}" "${CMAKE_CXX_COMPILER}"
             "${simdjson_DIR}" "${OPENSSL_INCLUDE_DIR}" "${OPENSSL_CRYPTO_LIBRARY}")
    set_tests_properties(link-fixture-isolation PROPERTIES LABELS "tp1")
  endif()
  add_test(NAME cublas-loader COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cublas_loader.py)
  set_tests_properties(cublas-loader PROPERTIES LABELS "tp1")
  add_executable(kestrel-exl3-prefill-ref-test tests/exl3_prefill_ref.cpp
                 third_party/basalt/src/kernels/cpu/exl3_prefill_ref.cpp)
  target_include_directories(kestrel-exl3-prefill-ref-test PRIVATE
                             ${CMAKE_CURRENT_SOURCE_DIR}/third_party/basalt/include
                             ${CMAKE_CURRENT_SOURCE_DIR}/third_party/basalt/src)
  target_compile_features(kestrel-exl3-prefill-ref-test PRIVATE cxx_std_20)
  add_test(NAME exl3-prefill-ref COMMAND kestrel-exl3-prefill-ref-test)
  set_tests_properties(exl3-prefill-ref PROPERTIES LABELS "tp1")
  add_executable(kestrel-exl3-core-test tests/exl3_core.cpp)
  target_include_directories(kestrel-exl3-core-test PRIVATE third_party/basalt/include)
  target_compile_features(kestrel-exl3-core-test PRIVATE cxx_std_20)
  add_test(NAME exl3-core COMMAND kestrel-exl3-core-test)
  set_tests_properties(exl3-core PROPERTIES LABELS "tp1")
  add_executable(kestrel-exl3-prefill-test tests/exl3_prefill.cpp)
  target_include_directories(kestrel-exl3-prefill-test PRIVATE third_party/basalt/include)
  target_compile_features(kestrel-exl3-prefill-test PRIVATE cxx_std_20)
  add_test(NAME exl3-prefill COMMAND kestrel-exl3-prefill-test)
  set_tests_properties(exl3-prefill PROPERTIES LABELS "tp1")
  add_executable(kestrel-exl3-dense-test tests/exl3_dense.cpp)
  target_include_directories(kestrel-exl3-dense-test PRIVATE third_party/basalt/include)
  target_compile_features(kestrel-exl3-dense-test PRIVATE cxx_std_20)
  add_test(NAME exl3-dense COMMAND kestrel-exl3-dense-test)
  set_tests_properties(exl3-dense PROPERTIES LABELS "tp1")
  add_executable(kestrel-exl3-strided-test tests/exl3_strided.cpp)
  target_include_directories(kestrel-exl3-strided-test PRIVATE
                             ${CMAKE_CURRENT_SOURCE_DIR}/third_party/basalt/include
                             ${CMAKE_CURRENT_SOURCE_DIR}/third_party/basalt/src)
  target_compile_features(kestrel-exl3-strided-test PRIVATE cxx_std_20)
  add_test(NAME exl3-strided COMMAND kestrel-exl3-strided-test)
  set_tests_properties(exl3-strided PROPERTIES LABELS "tp1")
  add_executable(kestrel-exl3-wave-equivalence-test tests/exl3_wave_equivalence.cpp)
  target_include_directories(kestrel-exl3-wave-equivalence-test PRIVATE
                             ${CMAKE_CURRENT_SOURCE_DIR}/third_party/basalt/include
                             ${CMAKE_CURRENT_SOURCE_DIR}/third_party/basalt/src)
  target_compile_features(kestrel-exl3-wave-equivalence-test PRIVATE cxx_std_20)
  add_test(NAME exl3-wave-equivalence COMMAND kestrel-exl3-wave-equivalence-test)
  set_tests_properties(exl3-wave-equivalence PROPERTIES LABELS "tp1")
  if(KESTREL_BASALT AND TARGET kernels)
    add_executable(kestrel-exl3-dense-gpu-test tests/exl3_dense.cu)
    target_link_libraries(kestrel-exl3-dense-gpu-test PRIVATE kernels kernels_cpu CUDA::cudart cublas_library)
    set_target_properties(kestrel-exl3-dense-gpu-test PROPERTIES CUDA_ARCHITECTURES 120-real
                          CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    add_test(NAME sm120-exl3-dense COMMAND kestrel-exl3-dense-gpu-test)
    set_tests_properties(sm120-exl3-dense PROPERTIES LABELS "sm120" SKIP_RETURN_CODE 77 TIMEOUT 600)

    add_executable(kestrel-exl3-prompt-products-gpu-test tests/exl3_prompt_products.cu)
    target_include_directories(kestrel-exl3-prompt-products-gpu-test PRIVATE third_party/basalt/src)
    target_link_libraries(kestrel-exl3-prompt-products-gpu-test PRIVATE model_mistral5 CUDA::cudart CUDA::cuda_driver cublas_library)
    set_target_properties(kestrel-exl3-prompt-products-gpu-test PROPERTIES CUDA_ARCHITECTURES 120-real
                          CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    add_test(NAME sm120-exl3-prompt-products COMMAND kestrel-exl3-prompt-products-gpu-test)
    set_tests_properties(sm120-exl3-prompt-products PROPERTIES LABELS "sm120" SKIP_RETURN_CODE 77 TIMEOUT 600)

    add_executable(kestrel-exl3-stream-gpu-test tests/exl3_stream.cu)
    target_include_directories(kestrel-exl3-stream-gpu-test PRIVATE third_party/basalt/src)
    target_link_libraries(kestrel-exl3-stream-gpu-test PRIVATE model_mistral5 CUDA::cudart CUDA::cuda_driver cublas_library)
    set_target_properties(kestrel-exl3-stream-gpu-test PROPERTIES CUDA_ARCHITECTURES 120-real
                          CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    add_test(NAME sm120-exl3-stream COMMAND kestrel-exl3-stream-gpu-test)
    set_tests_properties(sm120-exl3-stream PROPERTIES LABELS "sm120" SKIP_RETURN_CODE 77 TIMEOUT 600)

    add_executable(kestrel-exl3-consume-gpu-test tests/exl3_consume.cu)
    target_include_directories(kestrel-exl3-consume-gpu-test PRIVATE third_party/basalt/src)
    target_link_libraries(kestrel-exl3-consume-gpu-test PRIVATE model_mistral5 CUDA::cudart CUDA::cuda_driver cublas_library)
    set_target_properties(kestrel-exl3-consume-gpu-test PROPERTIES CUDA_ARCHITECTURES 120-real
                          CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    add_test(NAME sm120-exl3-consume COMMAND kestrel-exl3-consume-gpu-test)
    set_tests_properties(sm120-exl3-consume PROPERTIES LABELS "sm120" SKIP_RETURN_CODE 77 TIMEOUT 600)

    add_executable(kestrel-exl3-wave-gpu-test tests/exl3_wave.cu)
    target_link_libraries(kestrel-exl3-wave-gpu-test PRIVATE model_mistral5 CUDA::cudart CUDA::cuda_driver cublas_library)
    set_target_properties(kestrel-exl3-wave-gpu-test PROPERTIES CUDA_ARCHITECTURES 120-real
                          CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    add_test(NAME sm120-exl3-wave COMMAND kestrel-exl3-wave-gpu-test)
    set_tests_properties(sm120-exl3-wave PROPERTIES LABELS "sm120" SKIP_RETURN_CODE 77 TIMEOUT 600)

    add_executable(kestrel-exl3-strided-gpu-test tests/exl3_strided.cu)
    target_include_directories(kestrel-exl3-strided-gpu-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/basalt/src)
    target_link_libraries(kestrel-exl3-strided-gpu-test PRIVATE model_mistral5 CUDA::cudart cublas_library)
    set_target_properties(kestrel-exl3-strided-gpu-test PROPERTIES CUDA_ARCHITECTURES 120-real
                          CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    add_test(NAME sm120-exl3-core COMMAND kestrel-exl3-strided-gpu-test --core-ab)
    set_tests_properties(sm120-exl3-core PROPERTIES LABELS "sm120" SKIP_RETURN_CODE 77 TIMEOUT 600)
    add_test(NAME sm120-exl3-strided COMMAND kestrel-exl3-strided-gpu-test)
    set_tests_properties(sm120-exl3-strided PROPERTIES LABELS "sm120" SKIP_RETURN_CODE 77 TIMEOUT 600)

    add_executable(kestrel-exl3-prefill-gpu-test tests/exl3_prefill.cu
                   third_party/basalt/src/kernels/cpu/exl3_prefill_ref.cpp)
    target_include_directories(kestrel-exl3-prefill-gpu-test PRIVATE
                               ${CMAKE_CURRENT_SOURCE_DIR}/third_party/basalt/include
                               ${CMAKE_CURRENT_SOURCE_DIR}/third_party/basalt/src)
    target_link_libraries(kestrel-exl3-prefill-gpu-test PRIVATE kernels kernels_cpu CUDA::cudart cublas_library)
    set_target_properties(kestrel-exl3-prefill-gpu-test PROPERTIES CUDA_ARCHITECTURES 120-real
                          CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CXX_STANDARD 20)
    add_test(NAME sm120-exl3-prefill COMMAND kestrel-exl3-prefill-gpu-test)
    set_tests_properties(sm120-exl3-prefill PROPERTIES LABELS "sm120" SKIP_RETURN_CODE 77 TIMEOUT 600)

    add_executable(kestrel-exl3-latent-test tests/exl3_latent.cu tests/exl3_session.cpp)
    target_include_directories(kestrel-exl3-latent-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/basalt/src)
    target_link_libraries(kestrel-exl3-latent-test PRIVATE model_mistral5 CUDA::cudart cublas_library)
    set_target_properties(kestrel-exl3-latent-test PROPERTIES CUDA_ARCHITECTURES 120-real
                          CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CXX_STANDARD 20)
    add_test(NAME sm120-exl3-latent COMMAND kestrel-exl3-latent-test)
    set_tests_properties(sm120-exl3-latent PROPERTIES LABELS "sm120" SKIP_RETURN_CODE 77 TIMEOUT 600)
  endif()
  add_test(NAME kestrel-fetch COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_kestrel_fetch.py)
  set_tests_properties(kestrel-fetch PROPERTIES LABELS "tp1" TIMEOUT 60)
  add_executable(kestrel-native-dump-test tests/native_dump.cpp
                 third_party/basalt/src/models/mistral5/native_dump.cpp)
  target_include_directories(kestrel-native-dump-test PRIVATE
                             ${CMAKE_CURRENT_SOURCE_DIR}/third_party/basalt/src)
  target_compile_features(kestrel-native-dump-test PRIVATE cxx_std_20)
  add_test(NAME native-dump COMMAND kestrel-native-dump-test)
  set_tests_properties(native-dump PROPERTIES LABELS "tp1")
  add_test(NAME moe-internal-dump COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/moe_internal_dump.py --self-test)
  set_tests_properties(moe-internal-dump PROPERTIES LABELS "tp1"
                       WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  add_executable(kestrel-native-kv-test tests/native_kv.cpp)
  target_include_directories(kestrel-native-kv-test PRIVATE
                             ${CMAKE_CURRENT_SOURCE_DIR}/third_party/basalt/src
                             ${CMAKE_CURRENT_SOURCE_DIR}/third_party/basalt/include)
  target_compile_features(kestrel-native-kv-test PRIVATE cxx_std_20)
  add_test(NAME native-kv COMMAND kestrel-native-kv-test)
  set_tests_properties(native-kv PROPERTIES LABELS "tp1")
  add_executable(kestrel-native-expert-act-test tests/native_expert_act.cpp)
  target_include_directories(kestrel-native-expert-act-test PRIVATE
                             ${CMAKE_CURRENT_SOURCE_DIR}/third_party/basalt/src
                             ${CMAKE_CURRENT_SOURCE_DIR}/third_party/basalt/include)
  target_compile_features(kestrel-native-expert-act-test PRIVATE cxx_std_20)
  add_test(NAME native-expert-act COMMAND kestrel-native-expert-act-test)
  set_tests_properties(native-expert-act PROPERTIES LABELS "tp1")
  add_executable(kestrel-native-prefill-test tests/native_prefill.cpp)
  target_include_directories(kestrel-native-prefill-test PRIVATE
                             ${CMAKE_CURRENT_SOURCE_DIR}/third_party/basalt/src
                             ${CMAKE_CURRENT_SOURCE_DIR}/third_party/basalt/include)
  target_compile_features(kestrel-native-prefill-test PRIVATE cxx_std_20)
  add_test(NAME native-prefill COMMAND kestrel-native-prefill-test)
  set_tests_properties(native-prefill PROPERTIES LABELS "tp1")
  add_executable(kestrel-native-vhead-test tests/native_vhead.cpp)
  target_include_directories(kestrel-native-vhead-test PRIVATE
                             ${CMAKE_CURRENT_SOURCE_DIR}/third_party/basalt/src
                             ${CMAKE_CURRENT_SOURCE_DIR}/third_party/basalt/include)
  target_compile_features(kestrel-native-vhead-test PRIVATE cxx_std_20)
  add_test(NAME native-vhead COMMAND kestrel-native-vhead-test)
  set_tests_properties(native-vhead PROPERTIES LABELS "tp1")
  add_test(NAME release-progress COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_release_progress.py)
  set_tests_properties(release-progress PROPERTIES LABELS "tp1")
  add_test(NAME live-coverage COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_live_coverage.py)
  set_tests_properties(live-coverage PROPERTIES LABELS "tp1"
                       ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/tools")
  add_test(NAME weight-benchmark COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/weight_benchmark.py)
  set_tests_properties(weight-benchmark PROPERTIES LABELS "tp1")
  add_test(NAME kv-write-report COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/kv_write_report.py --self-test)
  set_tests_properties(kv-write-report PROPERTIES LABELS tp1)
  add_test(NAME resident-report COMMAND Python3::Interpreter -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/resident.py --self-test)
  set_tests_properties(resident-report PROPERTIES LABELS tp1)
  add_test(NAME resident-fp8-report COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/resident_fp8.py --self-test)
  set_tests_properties(resident-fp8-report PROPERTIES LABELS tp1)
  add_test(NAME resident-eviction-report COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_resident_eviction.py)
  set_tests_properties(resident-eviction-report PROPERTIES LABELS tp1)
  add_test(NAME retrieval-tier COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_retrieval_tier.py)
  set_tests_properties(retrieval-tier PROPERTIES LABELS tp1)
  foreach(suite IN ITEMS dsa_profile dsa_run dsa_local)
    add_test(NAME ${suite} COMMAND Python3::Interpreter -B
             ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_${suite}.py)
    set_tests_properties(${suite} PROPERTIES LABELS tp1)
  endforeach()
  add_executable(kestrel-speculative-test tests/speculative.cpp)
  target_include_directories(kestrel-speculative-test PRIVATE bench)
  target_link_libraries(kestrel-speculative-test PRIVATE kestrel)
  add_test(NAME speculative-greedy COMMAND kestrel-speculative-test)
  foreach(panel IN ITEMS cpu_rounds recursive_paths stream_delivery)
    add_test(NAME speculative-${panel} COMMAND Python3::Interpreter -B
             ${CMAKE_CURRENT_SOURCE_DIR}/tests/${panel}.py $<TARGET_FILE:kestrel-speculative-test>)
  endforeach()
  if(KESTREL_PNG)
    add_executable(kestrel-png-test tests/image_png.cpp)
    target_link_libraries(kestrel-png-test PRIVATE kestrel)
    add_test(NAME image-png COMMAND Python3::Interpreter
             ${CMAKE_CURRENT_SOURCE_DIR}/tests/image_png.py $<TARGET_FILE:kestrel-png-test>)
  endif()
  add_executable(kestrel-layout-test tests/image_layout.cpp)
  target_link_libraries(kestrel-layout-test PRIVATE kestrel)
  add_test(NAME image-layout COMMAND Python3::Interpreter
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/image_layout.py $<TARGET_FILE:kestrel-layout-test>)
  add_executable(kestrel-pixels-test tests/image_pixels.cpp)
  target_link_libraries(kestrel-pixels-test PRIVATE kestrel)
  add_test(NAME image-pixels COMMAND Python3::Interpreter
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/image_pixels.py $<TARGET_FILE:kestrel-pixels-test>)
  add_test(NAME lora-format COMMAND Python3::Interpreter
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/lora.py $<TARGET_FILE:kestrel-inspect>)
  if(UNIX)
    add_executable(kestrel-fd-test tests/fd.cpp)
    target_link_libraries(kestrel-fd-test PRIVATE kestrel)
    add_test(NAME checkpoint-fd COMMAND Python3::Interpreter
             ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixture.py $<TARGET_FILE:kestrel-fd-test> fd)
  endif()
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

include(cmake/check_cublas_links.cmake)
