# Exercise the two native readers against the real Basalt host ABI even on a CPU-only build.
set(basalt_root "${PROJECT_SOURCE_DIR}/third_party/basalt")
set(host "${basalt_root}/src")
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT KESTREL_BASALT)
  include("${basalt_root}/cmake/platform.cmake")
  add_library(adapter_files STATIC
    ${host}/adapter/adapter.cpp ${host}/adapter/read_gguf.cpp ${host}/adapter/read_peft.cpp
    ${host}/program/json_scan.cpp ${host}/program/grammar/json_value.cpp)
  target_link_libraries(adapter_files PUBLIC artifact platform)
endif()

add_library(kestrel-native-host OBJECT
  ${host}/core/down_image.cpp
  ${host}/models/mistral5/pack.cpp ${host}/models/mistral5/places.cpp
  ${host}/models/mistral5/native_pack.cpp ${host}/models/mistral5/native_exl3.cpp
  ${host}/models/mistral5/native_plan.cpp
  ${host}/models/museglimmer/places.cpp
  ${host}/models/museglimmer/native_pack.cpp ${host}/models/museglimmer/native_plan.cpp
  ${PROJECT_SOURCE_DIR}/src/plan.cpp ${PROJECT_SOURCE_DIR}/src/nano_exl3.cpp
  ${PROJECT_SOURCE_DIR}/src/muse_native.cpp
  ${PROJECT_SOURCE_DIR}/src/muse_tokenizer.cpp)
target_compile_definitions(kestrel-native-host PUBLIC KESTREL_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
target_include_directories(kestrel-native-host PUBLIC ${host} ${PROJECT_SOURCE_DIR}/src ${KESTREL_OPENSSL_INCLUDES})
target_link_libraries(kestrel-native-host PUBLIC model_file adapter_files simdjson::simdjson OpenSSL::Crypto)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(kestrel-native-host PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(kestrel-native-host INTERFACE -fsanitize=address,undefined)
endif()
add_executable(kestrel-basalt-contract contract.cpp)
target_link_libraries(kestrel-basalt-contract PRIVATE kestrel-native-host)
add_executable(kestrel-native-start loader.cpp)
target_link_libraries(kestrel-native-start PRIVATE kestrel-native-host)
add_test(NAME native-start COMMAND Python3::Interpreter -B
         ${CMAKE_CURRENT_SOURCE_DIR}/test_native_start.py
         $<TARGET_FILE:kestrel-inspect> $<TARGET_FILE:kestrel-native-start>)
set_tests_properties(native-start PROPERTIES LABELS "tp1" TIMEOUT 180)
add_test(NAME native-assistant-handoff COMMAND Python3::Interpreter -B
         ${CMAKE_CURRENT_SOURCE_DIR}/test_native_assistant.py
         $<TARGET_FILE:kestrel-inspect> $<TARGET_FILE:kestrel-native-start>)
set_tests_properties(native-assistant-handoff PROPERTIES LABELS "tp1" TIMEOUT 60)
add_test(NAME basalt-native-abi COMMAND kestrel-basalt-contract)
add_test(NAME basalt-native-draft COMMAND Python3::Interpreter -B ${PROJECT_SOURCE_DIR}/tests/test_native_draft.py)
add_test(NAME basalt-wiring COMMAND Python3::Interpreter -B ${CMAKE_CURRENT_SOURCE_DIR}/test_wiring.py)
set_tests_properties(basalt-native-abi basalt-native-draft basalt-wiring PROPERTIES LABELS "tp1" TIMEOUT 30)

# Inject deterministic I/O faults at the platform boundary without a CUDA build.
find_package(Threads REQUIRED)
add_executable(kestrel-aligned-read aligned_read.cpp)
target_include_directories(kestrel-aligned-read PRIVATE ${host} ${basalt_root}/include)
target_link_libraries(kestrel-aligned-read PRIVATE Threads::Threads)
add_test(NAME aligned-read COMMAND kestrel-aligned-read)
set_tests_properties(aligned-read PROPERTIES LABELS "tp1")

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # Link the production scalar/host permutation without unrelated decode kernels.
  add_executable(kestrel-layer-pipeline layer_pipeline.cpp
    ${host}/core/loader.cpp ${host}/core/load_progress.cpp
    ${host}/kernels/cpu/expert_layout.cpp)
  target_compile_definitions(kestrel-layer-pipeline PRIVATE KESTREL_FIXTURES=1)
  target_include_directories(kestrel-layer-pipeline BEFORE PRIVATE host_only ${host} ${KESTREL_OPENSSL_INCLUDES})
  target_compile_options(kestrel-layer-pipeline PRIVATE -ffunction-sections)
  target_link_options(kestrel-layer-pipeline PRIVATE -Wl,--gc-sections)
  target_link_libraries(kestrel-layer-pipeline PRIVATE kestrel-native-host Threads::Threads)
  add_test(NAME layer-pipeline COMMAND kestrel-layer-pipeline)
  add_test(NAME layer-fixtures COMMAND Python3::Interpreter -B
           ${CMAKE_CURRENT_SOURCE_DIR}/test_layer_fixtures.py
           $<TARGET_FILE:kestrel-inspect> $<TARGET_FILE:kestrel-native-start> $<TARGET_FILE:kestrel-layer-pipeline>)
  set_tests_properties(layer-pipeline layer-fixtures PROPERTIES LABELS "tp1")

  add_executable(kestrel-layer-handoff layer_handoff.cpp
    ${host}/core/loader.cpp ${host}/core/load_progress.cpp)
  target_include_directories(kestrel-layer-handoff BEFORE PRIVATE host_only)
  target_link_libraries(kestrel-layer-handoff PRIVATE kestrel-native-host Threads::Threads)
  add_test(NAME layer-handoff COMMAND kestrel-layer-handoff)
  set_tests_properties(layer-handoff PROPERTIES LABELS "tp1")
endif()
