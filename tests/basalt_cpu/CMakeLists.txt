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

add_executable(kestrel-basalt-contract contract.cpp
  ${host}/models/mistral5/pack.cpp ${host}/models/mistral5/places.cpp
  ${host}/models/mistral5/native_pack.cpp ${host}/models/mistral5/native_exl3.cpp
  ${host}/models/mistral5/native_plan.cpp
  ${host}/models/museglimmer/places.cpp
  ${host}/models/museglimmer/native_pack.cpp ${host}/models/museglimmer/native_plan.cpp
  ${PROJECT_SOURCE_DIR}/src/plan.cpp ${PROJECT_SOURCE_DIR}/src/nano_exl3.cpp
  ${PROJECT_SOURCE_DIR}/src/muse_native.cpp
  ${PROJECT_SOURCE_DIR}/src/muse_tokenizer.cpp)
target_compile_definitions(kestrel-basalt-contract PRIVATE KESTREL_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
target_include_directories(kestrel-basalt-contract PRIVATE ${host} ${PROJECT_SOURCE_DIR}/src ${KESTREL_OPENSSL_INCLUDES})
target_link_libraries(kestrel-basalt-contract PRIVATE model_file adapter_files simdjson::simdjson OpenSSL::Crypto)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(kestrel-basalt-contract PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(kestrel-basalt-contract PRIVATE -fsanitize=address,undefined)
endif()
add_test(NAME basalt-native-abi COMMAND kestrel-basalt-contract)
add_test(NAME basalt-native-draft COMMAND Python3::Interpreter -B ${PROJECT_SOURCE_DIR}/tests/test_native_draft.py)
add_test(NAME basalt-wiring COMMAND Python3::Interpreter -B ${CMAKE_CURRENT_SOURCE_DIR}/test_wiring.py)
set_tests_properties(basalt-native-abi basalt-native-draft basalt-wiring PROPERTIES LABELS "tp1" TIMEOUT 30)
