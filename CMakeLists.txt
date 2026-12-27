cmake_minimum_required(VERSION 3.10)
project(TracingTheUnboundedWorld LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Optimised by default (the brief asks for a Release build for the ray tracer).
# IDEs such as CLion choose their own build type explicitly, so this only affects plain "cmake .."
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(OpenGL REQUIRED)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

# ---------------------------------------------------------------------------
# Locate the course "external" folder (glfw, glm, glad, stb, tinygltf, ...).
# Override with:  cmake -DEXT_DIR=/path/to/external ..
# ---------------------------------------------------------------------------
set(EXT_DIR "" CACHE PATH "Folder with the lab dependencies. Auto-detected when empty.")
if(NOT EXT_DIR)
    foreach(candidate
            "${CMAKE_SOURCE_DIR}/external"
            "${CMAKE_SOURCE_DIR}/../external"
            "${CMAKE_SOURCE_DIR}/../../external")
        if(EXISTS "${candidate}/CMakeLists.txt")
            get_filename_component(candidate_abs "${candidate}" ABSOLUTE)
            set(EXT_DIR "${candidate_abs}" CACHE PATH "Folder with the lab dependencies." FORCE)
            break()
        endif()
    endforeach()
endif()

if(NOT EXT_DIR OR NOT EXISTS "${EXT_DIR}/CMakeLists.txt")
    message(FATAL_ERROR
            "Could not find the 'external' folder (looked next to and above ${CMAKE_SOURCE_DIR}).\n"
            "Pass it explicitly:  cmake -DEXT_DIR=<path to external> ..")
endif()
message(STATUS "Using external dependencies from: ${EXT_DIR}")

add_subdirectory("${EXT_DIR}" "${CMAKE_BINARY_DIR}/external_build")

# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------
add_executable(final_project
        src/main.cpp
        render/shader.cpp
        src/bot.h
        src/Player.h
        src/PostProcess.h
        src/ShaderUtil.h
)

target_include_directories(final_project PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        "${EXT_DIR}"
        "${EXT_DIR}/glfw-3.1.2/include"
        "${EXT_DIR}/glm-0.9.7.1"
        "${EXT_DIR}/glad-opengl-3.3/include"
        "${EXT_DIR}/tinygltf-2.9.3"
)

target_link_libraries(final_project PRIVATE OpenGL::GL glfw glad)

if(UNIX AND NOT APPLE)
    target_link_libraries(final_project PRIVATE dl pthread)
endif()

# ---------------------------------------------------------------------------
# Copy shaders/ and assets/ next to the executable.
# This is a separate target that runs on EVERY build. (A POST_BUILD step only runs when the exe is
# relinked, so editing a .frag or swapping a texture would silently keep using the stale copy.)
# ---------------------------------------------------------------------------
add_custom_target(copy_runtime_files ALL
        COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_SOURCE_DIR}/shaders" "${CMAKE_BINARY_DIR}/shaders"
        COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_SOURCE_DIR}/assets"  "${CMAKE_BINARY_DIR}/assets"
        COMMENT "Copying shaders and assets to ${CMAKE_BINARY_DIR}"
)
add_dependencies(final_project copy_runtime_files)