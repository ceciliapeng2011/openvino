# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.16)
project(minimax_h3_fl2va_sample LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

get_filename_component(OV_UPSTREAM_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

if(NOT OpenVINO_DIR)
    if(EXISTS "${OV_UPSTREAM_ROOT}/build_RelWithDebInfo/OpenVINOConfig.cmake")
        set(OpenVINO_DIR "${OV_UPSTREAM_ROOT}/build_RelWithDebInfo" CACHE PATH "Path to upstream OpenVINO build/cmake dir" FORCE)
    elseif(EXISTS "${OV_UPSTREAM_ROOT}/build_Debug/OpenVINOConfig.cmake")
        set(OpenVINO_DIR "${OV_UPSTREAM_ROOT}/build_Debug" CACHE PATH "Path to upstream OpenVINO build/cmake dir" FORCE)
    elseif(EXISTS "${OV_UPSTREAM_ROOT}/build/OpenVINOConfig.cmake")
        set(OpenVINO_DIR "${OV_UPSTREAM_ROOT}/build" CACHE PATH "Path to upstream OpenVINO build/cmake dir" FORCE)
    endif()
endif()

find_package(OpenVINO REQUIRED COMPONENTS Runtime)
find_package(Threads REQUIRED)

add_executable(minimax_h3_fl2va_sample
    main.cpp
)

target_include_directories(minimax_h3_fl2va_sample PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_include_directories(minimax_h3_fl2va_sample SYSTEM PRIVATE
    "${OV_UPSTREAM_ROOT}/src/common/transformations/include"
    "${OV_UPSTREAM_ROOT}/thirdparty/json/nlohmann_json/single_include"
)

target_compile_options(minimax_h3_fl2va_sample PRIVATE
    -Wall
    -Wextra
)

target_link_libraries(minimax_h3_fl2va_sample PRIVATE
    openvino::runtime
    Threads::Threads
)

set_target_properties(minimax_h3_fl2va_sample PROPERTIES
    BUILD_RPATH "$<TARGET_FILE_DIR:openvino::runtime>;${OV_UPSTREAM_ROOT}/bin/intel64/Debug;${OV_UPSTREAM_ROOT}/bin/intel64/RelWithDebInfo;${OV_UPSTREAM_ROOT}/bin/intel64/Release"
    INSTALL_RPATH_USE_LINK_PATH ON
)

add_custom_command(TARGET minimax_h3_fl2va_sample POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E create_symlink
            "$<TARGET_FILE_NAME:minimax_h3_fl2va_sample>"
            "$<TARGET_FILE_DIR:minimax_h3_fl2va_sample>/minimax_h3_sample"
    COMMENT "Creating unified convenience symlink minimax_h3_sample"
)
