if(BUILD_TESTING)
    add_test(NAME agc_driver_split_draw_samples_transitions COMMAND agc_driver_split_draw_samples_tests)
    set_tests_properties(agc_driver_split_draw_samples_transitions PROPERTIES ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1;APS5_DRAW_TRANSITIONS=1" SKIP_RETURN_CODE 77 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    if(WIN32)
        set_tests_properties(agc_driver_split_draw_samples_transitions PROPERTIES ENVIRONMENT_MODIFICATION
            "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
    endif()
endif()
