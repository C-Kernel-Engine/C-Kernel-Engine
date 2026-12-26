# Rolling CPU oracle only. Keep all production dot/repack ISA flags.
# Apply after upstream creates ggml-base, without editing the oracle checkout.
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    function(ck_reference_quantization)
        get_target_property(src ggml-base SOURCE_DIR)
        if(NOT EXISTS "${src}/ggml-quants.c")
            message(FATAL_ERROR "Review the upstream ggml-base quantizer location")
        endif()
        set_property(SOURCE "${src}/ggml-quants.c" TARGET_DIRECTORY ggml-base
                     APPEND PROPERTY COMPILE_OPTIONS -ffp-contract=off)
        message(STATUS "CKE reference quantization: ggml-quants.c -ffp-contract=off")
    endfunction()
    cmake_language(DEFER CALL ck_reference_quantization)
endif()
