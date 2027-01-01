# cuBLAS is a runtime dependency. Check the declared links, including those of
# unbuilt targets and interface libraries, before CMake evaluates generator
# expressions. Imported toolkit targets themselves are external to the project.
function(kestrel_check_cublas_links directory)
  get_property(targets DIRECTORY "${directory}" PROPERTY BUILDSYSTEM_TARGETS)
  list(LENGTH targets count)
  message(VERBOSE "Checking cuBLAS links in ${directory} (target count ${count})")
  foreach(target IN LISTS targets)
    foreach(property IN ITEMS LINK_LIBRARIES INTERFACE_LINK_LIBRARIES INTERFACE_LINK_LIBRARIES_DIRECT
                              LINK_OPTIONS INTERFACE_LINK_OPTIONS)
      get_property(links TARGET "${target}" PROPERTY "${property}")
      # A plain alias can hide the imported name in the stored link list.
      foreach(item IN LISTS links)
        if(TARGET "${item}")
          get_target_property(alias "${item}" ALIASED_TARGET)
          if(alias STREQUAL "CUDA::cublas")
            message(FATAL_ERROR "${target} links ${item}, an alias of CUDA::cublas. Use cublas_library instead.")
          endif()
        endif()
      endforeach()
      if(links MATCHES "(^|[^A-Za-z0-9_])CUDA::cublas([^A-Za-z0-9_]|$)")
        message(FATAL_ERROR "${target} references CUDA::cublas in ${property}. Use Basalt's cublas_library instead.")
      endif()
    endforeach()
  endforeach()
  get_property(children DIRECTORY "${directory}" PROPERTY SUBDIRECTORIES)
  foreach(child IN LISTS children)
    kestrel_check_cublas_links("${child}")
  endforeach()
endfunction()

cmake_language(DEFER CALL kestrel_check_cublas_links "${CMAKE_CURRENT_SOURCE_DIR}")
