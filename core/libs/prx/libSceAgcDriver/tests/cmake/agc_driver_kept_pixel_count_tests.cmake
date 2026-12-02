if(ANYPS5_ENABLE_SPIRV_TOOLS)
    target_compile_definitions(agc_driver_kept_pixel_count_tests PRIVATE ANYPS5_ENABLE_SPIRV_TOOLS=1)
    target_link_libraries(agc_driver_kept_pixel_count_tests PRIVATE SPIRV-Tools-static)
endif()
