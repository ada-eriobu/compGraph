#pragma once
#include <glad/gl.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <vector>
#include <unordered_map>
#include <cstdint>
#include <cmath>

struct ChunkCoord {
    int x, z;
    bool operator==(const ChunkCoord& o) const { return x == o.x && z == o.z; }
};

struct ChunkCoordHash {
    size_t operator()(const ChunkCoord& c) const {
        uint64_t a = (uint32_t)c.x;
        uint64_t b = (uint32_t)c.z;
        uint64_t h = a * 0x9E3779B97F4A7C15ULL ^ (b + 0x9E3779B97F4A7C15ULL + (a << 6) + (a >> 2));
        return (size_t)h;
    }
};

// Deterministic 32-bit hash -> [0, 1)
inline uint32_t hashU32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

inline float hash01(int cx, int cz, int idx, uint32_t salt) {
    uint32_t h = hashU32((uint32_t)cx * 73856093u ^ (uint32_t)cz * 19349663u ^ (uint32_t)idx * 83492791u ^ salt);
    return (h & 0x00FFFFFFu) / float(0x01000000u);
}

struct BuildingInstance {
    glm::vec3 center;      // center in world space
    glm::vec3 halfExtents; // half-width, half-height, half-depth
    glm::vec3 aabbMin;
    glm::vec3 aabbMax;
    int texLayer;          // index into facade texture array (0..5)
    bool isGlass;          // flag for ray-traced mirror reflections later
};

struct CityChunk {
    ChunkCoord coord;
    std::vector<BuildingInstance> buildings;
};

struct CityManager {
    static constexpr float CHUNK_SIZE = 120.0f;
    static constexpr int GRID_PER_CHUNK = 3; // 3x3 blocks per chunk
    static constexpr int VIEW_RADIUS = 3;    // loads (2*R+1)^2 chunks around camera

    std::unordered_map<ChunkCoord, CityChunk, ChunkCoordHash> chunks;

    // Shared GPU box mesh (1 unit cube centered at origin)
    GLuint boxVAO = 0, boxVBO = 0, boxEBO = 0;

    void initSharedMesh() {
        // pos (3), normal (3), uv (2) — 24 vertices, proper UVs on all 6 faces
        static const float verts[] = {
            // Front (+Z)
            -1,-1, 1,  0, 0, 1,  0,0,   1,-1, 1,  0, 0, 1,  1,0,
             1, 1, 1,  0, 0, 1,  1,4,  -1, 1, 1,  0, 0, 1,  0,4,
            // Back (-Z)
             1,-1,-1,  0, 0,-1,  0,0,  -1,-1,-1,  0, 0,-1,  1,0,
            -1, 1,-1,  0, 0,-1,  1,4,   1, 1,-1,  0, 0,-1,  0,4,
            // Left (-X)
            -1,-1,-1, -1, 0, 0,  0,0,  -1,-1, 1, -1, 0, 0,  1,0,
            -1, 1, 1, -1, 0, 0,  1,4,  -1, 1,-1, -1, 0, 0,  0,4,
            // Right (+X)
             1,-1, 1,  1, 0, 0,  0,0,   1,-1,-1,  1, 0, 0,  1,0,
             1, 1,-1,  1, 0, 0,  1,4,   1, 1, 1,  1, 0, 0,  0,4,
            // Top (+Y) - proper [0,1] UVs for roof
            -1, 1, 1,  0, 1, 0,  0,0,   1, 1, 1,  0, 1, 0,  1,0,
             1, 1,-1,  0, 1, 0,  1,1,  -1, 1,-1,  0, 1, 0,  0,1,
            // Bottom (-Y)
            -1,-1,-1,  0,-1, 0,  0,0,   1,-1,-1,  0,-1, 0,  1,0,
             1,-1, 1,  0,-1, 0,  1,1,  -1,-1, 1,  0,-1, 0,  0,1,
        };
        static const GLuint idx[] = {
             0, 1, 2,  0, 2, 3,   4, 5, 6,  4, 6, 7,
             8, 9,10,  8,10,11,  12,13,14, 12,14,15,
            16,17,18, 16,18,19,  20,21,22, 20,22,23
        };

        glGenVertexArrays(1, &boxVAO);
        glGenBuffers(1, &boxVBO);
        glGenBuffers(1, &boxEBO);
        glBindVertexArray(boxVAO);

        glBindBuffer(GL_ARRAY_BUFFER, boxVBO);
        glBufferData(GL_ARRAY_BUFFER, sizeof(verts), verts, GL_STATIC_DRAW);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, boxEBO);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(idx), idx, GL_STATIC_DRAW);

        const GLsizei stride = 8 * sizeof(float);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, (void*)0);
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride, (void*)(3 * sizeof(float)));
        glEnableVertexAttribArray(2);
        glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, stride, (void*)(6 * sizeof(float)));

        glBindVertexArray(0);
    }

    CityChunk generateChunk(ChunkCoord c) const {
        CityChunk chunk;
        chunk.coord = c;
        float cell = CHUNK_SIZE / float(GRID_PER_CHUNK);
        float baseX = c.x * CHUNK_SIZE;
        float baseZ = c.z * CHUNK_SIZE;

        for (int gx = 0; gx < GRID_PER_CHUNK; ++gx) {
            for (int gz = 0; gz < GRID_PER_CHUNK; ++gz) {
                int id = gx * GRID_PER_CHUNK + gz;
                // Small chance of an open plaza/lot
                if (hash01(c.x, c.z, id, 1u) < 0.12f) continue;

                float halfW = 7.0f + hash01(c.x, c.z, id, 2u) * 7.0f;
                float halfD = 7.0f + hash01(c.x, c.z, id, 3u) * 7.0f;
                float halfH = 12.0f + hash01(c.x, c.z, id, 4u) * 48.0f;

                float cx = baseX + (gx + 0.5f) * cell;
                float cz = baseZ + (gz + 0.5f) * cell;

                BuildingInstance b;
                b.center = glm::vec3(cx, halfH, cz);
                b.halfExtents = glm::vec3(halfW, halfH, halfD);
                b.aabbMin = b.center - b.halfExtents;
                b.aabbMax = b.center + b.halfExtents;
                b.texLayer = int(hash01(c.x, c.z, id, 5u) * 6.0f) % 6;
                b.isGlass = (hash01(c.x, c.z, id, 6u) < 0.25f);
                chunk.buildings.push_back(b);
            }
        }
        return chunk;
    }

    void updateChunks(const glm::vec3& camPos) {
        int ccx = (int)std::floor(camPos.x / CHUNK_SIZE);
        int ccz = (int)std::floor(camPos.z / CHUNK_SIZE);

        // Unload far chunks
        for (auto it = chunks.begin(); it != chunks.end(); ) {
            if (std::abs(it->first.x - ccx) > VIEW_RADIUS + 1 ||
                std::abs(it->first.z - ccz) > VIEW_RADIUS + 1) {
                it = chunks.erase(it);
            } else {
                ++it;
            }
        }

        // Load needed chunks
        for (int dx = -VIEW_RADIUS; dx <= VIEW_RADIUS; ++dx) {
            for (int dz = -VIEW_RADIUS; dz <= VIEW_RADIUS; ++dz) {
                ChunkCoord key{ccx + dx, ccz + dz};
                if (chunks.find(key) == chunks.end()) {
                    chunks.emplace(key, generateChunk(key));
                }
            }
        }
    }

    void render(GLuint programID, GLint modelLoc, GLint texLayerLoc, GLint isGlassLoc) const {
        glUseProgram(programID);
        glBindVertexArray(boxVAO);
        for (const auto& [coord, chunk] : chunks) {
            for (const auto& b : chunk.buildings) {
                glm::mat4 model = glm::translate(glm::mat4(1.0f), b.center);
                model = glm::scale(model, b.halfExtents);
                glUniformMatrix4fv(modelLoc, 1, GL_FALSE, &model[0][0]);
                if (texLayerLoc >= 0) glUniform1i(texLayerLoc, b.texLayer);
                if (isGlassLoc  >= 0) glUniform1i(isGlassLoc,  b.isGlass ? 1 : 0);
                glDrawElements(GL_TRIANGLES, 36, GL_UNSIGNED_INT, nullptr);
            }
        }
        glBindVertexArray(0);
    }

    // ---------------------------------------------------------------------------------------------
    // Queries used by the player (and later by the ray tracer). They only look at the chunk the point
    // is in plus its 8 neighbours, which is plenty for short distances (a chunk is 120 units wide).
    // ---------------------------------------------------------------------------------------------
    template <typename Fn>
    void forNearbyBuildings(const glm::vec3& p, Fn&& fn) const {
        int ccx = (int)std::floor(p.x / CHUNK_SIZE);
        int ccz = (int)std::floor(p.z / CHUNK_SIZE);
        for (int dx = -1; dx <= 1; ++dx)
            for (int dz = -1; dz <= 1; ++dz) {
                auto it = chunks.find(ChunkCoord{ccx + dx, ccz + dz});
                if (it == chunks.end()) continue;
                for (const auto& b : it->second.buildings) fn(b);
            }
    }

    // Pushes a circle (centre p on the XZ plane) out of every building footprint. Returns true if it moved.
    bool resolveCircle(glm::vec2& p, float radius) const {
        bool moved = false;
        forNearbyBuildings(glm::vec3(p.x, 0.0f, p.y), [&](const BuildingInstance& b) {
            glm::vec2 mn(b.aabbMin.x, b.aabbMin.z), mx(b.aabbMax.x, b.aabbMax.z);
            glm::vec2 closest = glm::clamp(p, mn, mx);
            glm::vec2 diff = p - closest;
            float d2 = glm::dot(diff, diff);
            if (d2 >= radius * radius) return;
            if (d2 > 1e-8f) {
                p = closest + diff / std::sqrt(d2) * radius;          // outside the box: push along the normal
            } else {
                // centre is inside the box: leave through the nearest side
                float l = p.x - mn.x, r = mx.x - p.x, t = p.y - mn.y, bt = mx.y - p.y;
                float m = std::min(std::min(l, r), std::min(t, bt));
                if      (m == l)  p.x = mn.x - radius;
                else if (m == r)  p.x = mx.x + radius;
                else if (m == t)  p.y = mn.y - radius;
                else              p.y = mx.y + radius;
            }
            moved = true;
        });
        return moved;
    }

    // Distance along a ray to the first building box (slab test), or maxDist if nothing is hit.
    float rayHitDistance(const glm::vec3& o, const glm::vec3& dir, float maxDist) const {
        glm::vec3 d = dir;
        for (int i = 0; i < 3; ++i) if (std::abs(d[i]) < 1e-8f) d[i] = 1e-8f;
        glm::vec3 inv = 1.0f / d;
        float best = maxDist;
        forNearbyBuildings(o, [&](const BuildingInstance& b) {
            glm::vec3 t1 = (b.aabbMin - o) * inv, t2 = (b.aabbMax - o) * inv;
            glm::vec3 tn = glm::min(t1, t2), tf = glm::max(t1, t2);
            float tNear = std::max(std::max(tn.x, tn.y), tn.z);
            float tFar  = std::min(std::min(tf.x, tf.y), tf.z);
            if (tFar >= std::max(tNear, 0.0f) && tNear < best) best = std::max(tNear, 0.0f);
        });
        return best;
    }

    void cleanup() {
        glDeleteBuffers(1, &boxVBO);
        glDeleteBuffers(1, &boxEBO);
        glDeleteVertexArrays(1, &boxVAO);
    }
};