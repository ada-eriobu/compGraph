cmake_minimum_required(VERSION 3.10)
project(TracingTheUnboundedWorld LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenGL REQUIRED)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set(EXT_DIR "C:/Users/adaer/CLionProjects/compGraph/external") # or your discovery block

if(NOT EXISTS "${EXT_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "EXT_DIR is invalid or missing CMakeLists.txt: '${EXT_DIR}'")
endif()

string(SHA1 EXT_HASH "${EXT_DIR}")
string(SUBSTRING "${EXT_HASH}" 0 8 EXT_HASH_SHORT)
add_subdirectory("${EXT_DIR}" "${CMAKE_BINARY_DIR}/ext_${EXT_HASH_SHORT}")


add_executable(final_project
        src/main.cpp
        render/shader.cpp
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

add_custom_command(TARGET final_project POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_SOURCE_DIR}/shaders" "$<TARGET_FILE_DIR:final_project>/shaders"
        COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_SOURCE_DIR}/assets" "$<TARGET_FILE_DIR:final_project>/assets"
)