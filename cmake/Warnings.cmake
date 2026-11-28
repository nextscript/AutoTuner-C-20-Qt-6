function(autotuner_set_warnings target)
  if(MSVC)
    target_compile_options(${target} PRIVATE /W4 /permissive- /utf-8 /Zc:__cplusplus)
    if(AUTOTUNER_WARNINGS_AS_ERRORS)
      target_compile_options(${target} PRIVATE /WX)
    endif()
  else()
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    # Python rounds every float operation separately; clang (default on arm64)
    # and GCC may fuse a*b+c into one FMA, which changes the last bit and
    # with it rounded GB values in messages (macOS arm64 test_compute).
    target_compile_options(${target} PRIVATE -ffp-contract=off)
    if(AUTOTUNER_WARNINGS_AS_ERRORS)
      target_compile_options(${target} PRIVATE -Werror)
      if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        # GCC 13 reports false positives for std::optional<QString> members at -O3
        # (maybe-uninitialized) and for functions returning a reference to an
        # argument (dangling-reference); they stay warnings, not errors.
        target_compile_options(${target} PRIVATE -Wno-error=maybe-uninitialized)
        if(CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 13)
          target_compile_options(${target} PRIVATE -Wno-error=dangling-reference)
        endif()
      endif()
    endif()
  endif()
endfunction()
