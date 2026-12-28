#pragma once
// ---------------------------------------------------------------------------
// Traffic: cars driving on the streets of the infinite city.
//
// There is no stored state. Every street line has two lanes, and a car of a lane sits at
//        p(n, t) = n * spacing + jitter(n) + direction * speed * t
// along the street, where spacing/jitter/speed/colour are hashes of (street, lane, n). So the traffic is a pure
// function of time: it exists on every street of the infinite city, and each frame we only generate the cars
// near the camera. (Same idea as the buildings in CityChunk.h.)
//
// All cars are rebuilt into ONE dynamic mesh every frame and drawn with a single draw call by the building shader
// (so they get moonlight, shadows, bloom, SSAO and reflections like everything else). Each car is made of boxes:
// body, cabin, four wheels, two headlights, two taillights. The vertex uv encodes the material:
//      uv.x = (paint colour index + 0.5) / 8        uv.y = part type  (0 paint, 1 glass, 2 headlight, 3 taillight, 4 tyre)
// The nearest cars are also exported as plain boxes for the ray tracer.
// ---------------------------------------------------------------------------
#include <glad/gl.h>
#include <glm/glm.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

struct Car {
    glm::vec3 pos;      // centre of the car on the road (y = 0)
    int   axis;         // 0: drives along X, 1: along Z
    float dir;          // +1 / -1 along that axis
    int   paint;        // index into the 8 paint colours
};

struct Traffic {
    static constexpr float kPitch   = 40.0f;    // street lines at multiples of 40 (matches CityChunk.h)
    static constexpr float kLane    = 2.6f;     // lane centre, distance from the street centre line
    static constexpr float kSpacing = 54.0f;    // average distance between cars of one lane
    static constexpr float kRadius  = 105.0f;   // cars are generated within this distance of the camera
    static constexpr int   kMaxRT   = 12;       // nearest cars handed to the ray tracer (2 boxes each)

    // paint palette in LINEAR colour: must match carPaint() in building.frag
    static glm::vec3 paintColor(int i) {
        static const glm::vec3 p[8] = {
            {0.80f, 0.02f, 0.02f}, {0.85f, 0.30f, 0.02f}, {0.80f, 0.65f, 0.03f}, {0.02f, 0.45f, 0.40f},
            {0.03f, 0.12f, 0.70f}, {0.70f, 0.70f, 0.72f}, {0.35f, 0.04f, 0.55f}, {0.02f, 0.02f, 0.03f} };
        return p[i & 7];
    }

    // ---- deterministic hashing ----
    static uint32_t hash32(uint32_t x) {
        x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x;
    }
    static float h01(int a, int b, int c, uint32_t salt) {
        uint32_t h = hash32(salt * 0x9E3779B9u ^ (uint32_t)a);
        h = hash32(h ^ ((uint32_t)b * 0x85ebca6bu));
        h = hash32(h ^ ((uint32_t)c * 0xc2b2ae35u));
        return (h & 0x00FFFFFFu) / float(0x01000000u);
    }

    // ---- GL objects ----
    GLuint vao = 0, vbo = 0, ebo = 0;
    GLsizei indexCount = 0;
    std::vector<Car> cars;                      // cars near the camera this frame
    std::vector<float> verts;                   // pos(3) normal(3) uv(2)
    std::vector<uint32_t> idx;
    size_t vpos = 0, ipos = 0;                  // write cursors: the buffers are sized once per frame (much faster in Debug builds)
    static constexpr int kBoxesPerCar = 10;

    void initialize() {
        glGenVertexArrays(1, &vao);
        glGenBuffers(1, &vbo);
        glGenBuffers(1, &ebo);
        glBindVertexArray(vao);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
        const GLsizei stride = 8 * sizeof(float);
        glEnableVertexAttribArray(0); glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, (void*)0);
        glEnableVertexAttribArray(1); glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride, (void*)(3 * sizeof(float)));
        glEnableVertexAttribArray(2); glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, stride, (void*)(6 * sizeof(float)));
        glBindVertexArray(0);
    }

    // The cars of every lane near 'centre' (x, z) at time t. Pure function of (centre, t).
    void generate(float t, const glm::vec2& centre, std::vector<Car>& out) const {
        out.clear();
        for (int axis = 0; axis < 2; ++axis) {
            // axis 0: cars drive along X on the streets z = k*40.   axis 1: cars drive along Z on the streets x = k*40.
            const float along = (axis == 0) ? centre.x : centre.y;
            const float cross = (axis == 0) ? centre.y : centre.x;
            const int k0 = (int)std::floor((cross - kRadius) / kPitch), k1 = (int)std::ceil((cross + kRadius) / kPitch);
            for (int k = k0; k <= k1; ++k) {
                const float line = k * kPitch;
                for (int lane = 0; lane < 2; ++lane) {
                    const float dir   = lane ? 1.0f : -1.0f;
                    const float speed = 6.0f + 6.0f * h01(axis, k, lane, 11);          // 6..12 units/s
                    const float crossPos = line + ((axis == 0) ? 1.0f : -1.0f) * dir * kLane;
                    const float lo = along - kRadius, hi = along + kRadius;
                    const float shift = dir * speed * t;
                    const int n0 = (int)std::floor((lo - shift - 14.0f) / kSpacing);
                    const int n1 = (int)std::ceil((hi - shift) / kSpacing);
                    for (int n = n0; n <= n1; ++n) {
                        const float p = n * kSpacing + 12.0f * h01(axis * 2 + lane, k, n, 21) + shift;
                        if (p < lo || p > hi) continue;
                        Car c;
                        c.pos   = (axis == 0) ? glm::vec3(p, 0.0f, crossPos) : glm::vec3(crossPos, 0.0f, p);
                        c.axis  = axis; c.dir = dir;
                        c.paint = (int)(h01(axis * 2 + lane, k, n, 31) * 8.0f) & 7;
                        out.push_back(c);
                    }
                }
            }
        }
    }

    // ---- mesh building ----
    // An axis-aligned box without its bottom face (5 faces = 20 vertices, 30 indices), written at the cursors.
    // 'type' goes to uv.y, 'paintU' to uv.x.
    void addBox(const glm::vec3& c, const glm::vec3& h, float paintU, float type) {
        struct Face { glm::vec3 n, u, v; };
        static const Face faces[5] = {
            {{0, 0, 1}, {1, 0, 0}, {0, 1, 0}}, {{0, 0, -1}, {-1, 0, 0}, {0, 1, 0}},
            {{1, 0, 0}, {0, 0, -1}, {0, 1, 0}}, {{-1, 0, 0}, {0, 0, 1}, {0, 1, 0}},
            {{0, 1, 0}, {1, 0, 0}, {0, 0, -1}} };
        static const float cu[4] = {-1, 1, 1, -1}, cv[4] = {-1, -1, 1, 1};
        float* v = &verts[vpos];
        uint32_t* ix = &idx[ipos];
        uint32_t base = (uint32_t)(vpos / 8);
        for (const Face& f : faces) {
            for (int k = 0; k < 4; ++k) {
                const glm::vec3 p = c + (f.n + cu[k] * f.u + cv[k] * f.v) * h;   // componentwise: the axes are unit vectors
                v[0] = p.x; v[1] = p.y; v[2] = p.z; v[3] = f.n.x; v[4] = f.n.y; v[5] = f.n.z; v[6] = paintU; v[7] = type;
                v += 8;
            }
            ix[0] = base; ix[1] = base + 1; ix[2] = base + 2; ix[3] = base; ix[4] = base + 2; ix[5] = base + 3;
            ix += 6; base += 4;
        }
        vpos += 160; ipos += 30;
    }

    // A box described in the car's own frame: fwd along the direction of travel, lat sideways, y up.
    void addCarPart(const Car& car, float fwd, float lat, float y0, float len, float wid, float ht, float type) {
        const glm::vec3 centreLocal(fwd * car.dir, y0 + 0.5f * ht, lat);        // (along travel, up, sideways)
        glm::vec3 c, h;
        if (car.axis == 0) { c = car.pos + glm::vec3(centreLocal.x, centreLocal.y, centreLocal.z); h = glm::vec3(0.5f * len, 0.5f * ht, 0.5f * wid); }
        else               { c = car.pos + glm::vec3(centreLocal.z, centreLocal.y, centreLocal.x); h = glm::vec3(0.5f * wid, 0.5f * ht, 0.5f * len); }
        addBox(c, h, (car.paint + 0.5f) / 8.0f, type);
    }

    // Regenerates the cars around 'centre' and uploads the mesh. Call once per frame, before drawing.
    void update(float t, const glm::vec3& centre) {
        generate(t, glm::vec2(centre.x, centre.z), cars);
        verts.resize(cars.size() * kBoxesPerCar * 160);      // 20 vertices x 8 floats per box
        idx.resize(cars.size() * kBoxesPerCar * 30);
        vpos = ipos = 0;
        for (const Car& c : cars) {
            addCarPart(c,  0.0f,  0.0f, 0.40f, 4.4f, 1.9f, 0.80f, 0);        // body
            addCarPart(c, -0.3f,  0.0f, 1.20f, 2.4f, 1.7f, 0.65f, 1);        // cabin (glass)
            for (int i = 0; i < 4; ++i)                                       // wheels
                addCarPart(c, (i & 1) ? 1.4f : -1.4f, (i & 2) ? 0.85f : -0.85f, 0.0f, 0.85f, 0.35f, 0.80f, 4);
            addCarPart(c,  2.22f,  0.60f, 0.75f, 0.10f, 0.40f, 0.20f, 2);    // headlights
            addCarPart(c,  2.22f, -0.60f, 0.75f, 0.10f, 0.40f, 0.20f, 2);
            addCarPart(c, -2.22f,  0.65f, 0.75f, 0.10f, 0.40f, 0.20f, 3);    // taillights
            addCarPart(c, -2.22f, -0.65f, 0.75f, 0.10f, 0.40f, 0.20f, 3);
        }
        indexCount = (GLsizei)ipos;
        glBindVertexArray(vao);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferData(GL_ARRAY_BUFFER, vpos * sizeof(float), verts.data(), GL_STREAM_DRAW);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, ipos * sizeof(uint32_t), idx.data(), GL_STREAM_DRAW);
        glBindVertexArray(0);
    }

    void draw() const {
        if (indexCount == 0) return;
        glBindVertexArray(vao);
        glDrawElements(GL_TRIANGLES, indexCount, GL_UNSIGNED_INT, nullptr);
        glBindVertexArray(0);
    }

    // The nearest cars as boxes for the ray tracer (body + cabin per car). boxH.w = travel direction (body) or 0 (cabin);
    // boxCol.rgb = colour, boxCol.w = 1 for glass.
    void rtBoxes(const glm::vec3& from, std::vector<glm::vec4>& boxC, std::vector<glm::vec4>& boxH, std::vector<glm::vec4>& boxCol) const {
        boxC.clear(); boxH.clear(); boxCol.clear();
        std::vector<const Car*> order;
        for (const Car& c : cars) order.push_back(&c);
        auto d2 = [&](const Car* c) { glm::vec2 d(c->pos.x - from.x, c->pos.z - from.z); return glm::dot(d, d); };
        const size_t n = std::min<size_t>(kMaxRT, order.size());
        std::partial_sort(order.begin(), order.begin() + n, order.end(), [&](const Car* a, const Car* b) { return d2(a) < d2(b); });
        for (size_t i = 0; i < n; ++i) {
            const Car& c = *order[i];
            auto box = [&](float fwd, float y0, float len, float wid, float ht, float dirTag, glm::vec4 col) {
                const glm::vec3 centre(fwd * c.dir, y0 + 0.5f * ht, 0.0f);
                glm::vec3 ctr, h;
                if (c.axis == 0) { ctr = c.pos + centre;                                h = glm::vec3(0.5f * len, 0.5f * ht, 0.5f * wid); }
                else             { ctr = c.pos + glm::vec3(centre.z, centre.y, centre.x); h = glm::vec3(0.5f * wid, 0.5f * ht, 0.5f * len); }
                boxC.push_back(glm::vec4(ctr, 0.0f));
                boxH.push_back(glm::vec4(h, dirTag));
                boxCol.push_back(col);
            };
            box( 0.0f, 0.40f, 4.4f, 1.9f, 0.80f, c.dir, glm::vec4(paintColor(c.paint), 0.0f));
            box(-0.3f, 1.20f, 2.4f, 1.7f, 0.65f, 0.0f,  glm::vec4(0.01f, 0.015f, 0.03f, 1.0f));
        }
    }

    void cleanup() {
        glDeleteBuffers(1, &vbo); glDeleteBuffers(1, &ebo); glDeleteVertexArrays(1, &vao);
    }
};
