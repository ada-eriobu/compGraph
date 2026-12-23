cmake_minimum_required(VERSION 3.16)
project(TracingTheUnboundedWorld LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Optimization flags for Release builds (critical for CPU ray tracing at 1+ FPS)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Find OpenGL
find_package(OpenGL REQUIRED)

# If your lab starter pack has an `external/` folder (glad, glfw, glm, stb, tinygltf, render/shader.h),
# add it here. Adjust paths if `external/` sits one level up (e.g. ../external).
set(EXT_DIR "${CMAKE_SOURCE_DIR}/external")

# GLFW
if(EXISTS "${EXT_DIR}/glfw/CMakeLists.txt")
    add_subdirectory("${EXT_DIR}/glfw" EXCLUDE_FROM_ALL)
else()
    find_package(glfw3 REQUIRED)
endif()

# GLAD (compiled from source if provided in external/glad)
add_library(glad STATIC "${EXT_DIR}/glad/src/gl.c")
target_include_directories(glad PUBLIC "${EXT_DIR}/glad/include")

# Your project executable
add_executable(${PROJECT_NAME}
        src/main.cpp
        "${EXT_DIR}/render/shader.cpp"
)

target_include_directories(${PROJECT_NAME} PRIVATE
        "${CMAKE_SOURCE_DIR}/src"
        "${EXT_DIR}"
        "${EXT_DIR}/glm"
        "${EXT_DIR}/stb"
        "${EXT_DIR}/tinygltf"
)

target_link_libraries(${PROJECT_NAME} PRIVATE
        glad
        glfw
        OpenGL::GL
)

# Extra system libraries / compiler settings
if(APPLE)
    target_link_libraries(${PROJECT_NAME} PRIVATE
            "-framework Cocoa"
            "-framework IOKit"
            "-framework CoreVideo"
    )
elseif(WIN32)
    target_link_libraries(${PROJECT_NAME} PRIVATE opengl32)
elseif(UNIX)
    target_link_libraries(${PROJECT_NAME} PRIVATE dl pthread)
endif()

# Enable multithreading (std::thread / OpenMP later for CPU ray tracing)
find_package(Threads REQUIRED)
target_link_libraries(${PROJECT_NAME} PRIVATE Threads::Threads)

# Copy shaders and assets next to the built executable so relative paths always work
add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_SOURCE_DIR}/shaders" "$<TARGET_FILE_DIR:${PROJECT_NAME}>/shaders"
        COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_SOURCE_DIR}/assets"  "$<TARGET_FILE_DIR:${PROJECT_NAME}>/assets"
)