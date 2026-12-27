#pragma once
// ---------------------------------------------------------------------------
// Small helpers for loading shaders:
//   findFile                 - looks for a file in the working directory and a few parent folders
//   loadProgramWithIncludes  - like LoadShadersFromFile, but understands   #include "name.glsl"
//                              (GLSL has no #include of its own; we paste the file in before compiling).
// Used so the rasteriser (building.frag) and the ray tracer (rt_reflect.frag) share the SAME code for
// windows, walls, street and lighting, and the reflections can never drift out of sync with the real buildings.
// ---------------------------------------------------------------------------
#include <glad/gl.h>
#include <render/shader.h>

#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

// Looks for a file relative to the working directory and a few parent folders.
// CLion runs the exe from cmake-build-*/, where CMake copies "assets/" and "shaders/" next to the exe,
// so "assets/textures/facade0.jpg" is found directly. The "../" entries cover running from the source tree.
inline std::string findFile(const std::string& relPath) {
    const char* prefixes[] = { "", "./", "../", "../../", "../../../" };
    for (const char* p : prefixes) {
        std::string candidate = std::string(p) + relPath;
        std::ifstream f(candidate, std::ios::binary);
        if (f.good()) return candidate;
    }
    std::cerr << "Warning: could not find '" << relPath << "' (working dir has no such file)\n";
    return relPath;
}

// Reads a shader file and replaces every line   #include "name.glsl"   by the content of shaders/name.glsl
inline std::string readShaderWithIncludes(const std::string& path, int depth = 0) {
    std::ifstream f(path, std::ios::binary);
    if (!f.good()) { std::cerr << "Shader file not found: " << path << "\n"; return ""; }
    std::stringstream out;
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        size_t inc = line.find("#include");
        size_t a = line.find('"'), b = (a == std::string::npos) ? a : line.find('"', a + 1);
        if (inc != std::string::npos && b != std::string::npos && depth < 8) {
            out << readShaderWithIncludes(findFile("shaders/" + line.substr(a + 1, b - a - 1)), depth + 1) << "\n";
        } else {
            out << line << "\n";
        }
    }
    return out.str();
}

inline GLuint loadProgramWithIncludes(const std::string& vertPath, const std::string& fragPath) {
    return LoadShadersFromString(readShaderWithIncludes(vertPath), readShaderWithIncludes(fragPath));
}
