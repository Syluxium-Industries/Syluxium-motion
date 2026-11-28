# Copyright (c) 2026 Syluxium Industries.
# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.22)
project(SyluxiumMotionBench LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(SM_VULKAN_HEADERS)
    add_library(Vulkan::Headers INTERFACE IMPORTED)
    target_include_directories(Vulkan::Headers INTERFACE ${SM_VULKAN_HEADERS})
endif()
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../.. ${CMAKE_BINARY_DIR}/engine)
add_executable(smbench bench.cpp)
target_link_libraries(smbench PRIVATE SyluxiumMotion::Motion)
