// ===========================================================================================
// The city as a ray-tracing scene, on the GPU.
//
// Every building is a pure function of its grid cell: CityChunk.h derives size, height, texture and glass flag
// from a hash of (chunk, cell). This file repeats THE SAME hash, so the shader can rebuild any building on
// demand. Consequences:
//   * nothing has to be uploaded - the scene is the formula,
//   * the scene is infinite (rays can hit buildings far outside the chunks that are currently drawn),
//   * the city is a uniform grid with at most one building per 40x40 cell, so walking a ray cell by cell
//     (a 2D DDA, Amanatides & Woo) IS the acceleration structure: a ray only tests the few buildings it passes.
// Keep the constants and the hash in sync with CityChunk.h.
// ===========================================================================================

const float kCell          = 40.0;    // CHUNK_SIZE / GRID_PER_CHUNK
const int   kGridPerChunk  = 3;
const float kMaxBuildingY  = 120.0;   // tallest possible building: 2 * (12 + 48)

uint hashU32(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

float hash01(int cx, int cz, int idx, uint salt) {
    uint h = hashU32(uint(cx) * 73856093u ^ uint(cz) * 19349663u ^ uint(idx) * 83492791u ^ salt);
    return float(h & 0x00FFFFFFu) / 16777216.0;
}

// Integer division that rounds towards minus infinity (cells have negative coordinates west/north of the origin).
// NOTE: GLSL 3.30 leaves '%' undefined for negative operands, so this uses float maths (exact for small integers).
int floorDiv(int a, int b) {
    return int(floor(float(a) / float(b)));
}

// The building standing in global grid cell 'cell', if any (same rules as CityManager::generateChunk)
bool buildingAt(ivec2 cell, out vec3 center, out vec3 halfExt, out int layer, out bool tower) {
    int cx = floorDiv(cell.x, kGridPerChunk);
    int cz = floorDiv(cell.y, kGridPerChunk);
    int gx = cell.x - cx * kGridPerChunk;
    int gz = cell.y - cz * kGridPerChunk;
    int id = gx * kGridPerChunk + gz;

    center = vec3(0.0); halfExt = vec3(0.0); layer = 0; tower = false;
    if (hash01(cx, cz, id, 1u) < 0.12) return false;                      // empty lot / plaza

    float halfW = 7.0 + hash01(cx, cz, id, 2u) * 7.0;
    float halfD = 7.0 + hash01(cx, cz, id, 3u) * 7.0;
    float halfH = 12.0 + hash01(cx, cz, id, 4u) * 48.0;
    center  = vec3((float(cell.x) + 0.5) * kCell, halfH, (float(cell.y) + 0.5) * kCell);
    halfExt = vec3(halfW, halfH, halfD);
    layer   = int(hash01(cx, cz, id, 5u) * 6.0) % 6;
    tower   = hash01(cx, cz, id, 6u) < 0.25;
    return true;
}

struct CityHit {
    float t;
    vec3  N;
    vec3  center;
    vec3  halfExt;
    int   layer;
    bool  tower;
};

// Closest building hit by the ray ro + t*rd for 0 < t < tmax. Rays start outside buildings (callers offset
// the origin along the surface normal), so a box that already contains the origin is ignored.
bool traceCity(vec3 ro, vec3 rd, float tmax, out CityHit hit) {
    vec3 sd = vec3(abs(rd.x) < 1e-7 ? 1e-7 : rd.x, abs(rd.y) < 1e-7 ? 1e-7 : rd.y, abs(rd.z) < 1e-7 ? 1e-7 : rd.z);
    vec3 invD = 1.0 / sd;

    ivec2 cell  = ivec2(floor(ro.xz / kCell));
    ivec2 stepc = ivec2(sd.x > 0.0 ? 1 : -1, sd.z > 0.0 ? 1 : -1);
    vec2  tDelta = abs(kCell * invD.xz);                                   // t needed to cross one whole cell
    vec2  nextBoundary = (vec2(cell) + vec2(stepc.x > 0 ? 1.0 : 0.0, stepc.y > 0 ? 1.0 : 0.0)) * kCell;
    vec2  tNext = (nextBoundary - ro.xz) * invD.xz;                        // t at the first cell boundary on each axis

    hit.t = tmax; hit.N = vec3(0.0); hit.center = vec3(0.0); hit.halfExt = vec3(0.0); hit.layer = 0; hit.tower = false;

    for (int i = 0; i < 64; ++i) {
        vec3 c, h; int layer; bool tw;
        if (buildingAt(cell, c, h, layer, tw)) {
            vec3 t1 = (c - h - ro) * invD, t2 = (c + h - ro) * invD;       // slab test against the box
            vec3 tn = min(t1, t2), tf = max(t1, t2);
            float tNear = max(max(tn.x, tn.y), tn.z);
            float tFar  = min(min(tf.x, tf.y), tf.z);
            if (tFar >= tNear && tNear > 1e-4 && tNear < tmax) {
                vec3 n;
                if (tn.x >= tn.y && tn.x >= tn.z) n = vec3(-sign(sd.x), 0.0, 0.0);
                else if (tn.y >= tn.z)            n = vec3(0.0, -sign(sd.y), 0.0);
                else                              n = vec3(0.0, 0.0, -sign(sd.z));
                hit.t = tNear; hit.N = n; hit.center = c; hit.halfExt = h; hit.layer = layer; hit.tower = tw;
                return true;
            }
        }
        // leave this cell through the nearest boundary
        float tExit = min(tNext.x, tNext.y);
        if (tExit > tmax) break;
        if (sd.y > 0.0 && ro.y + sd.y * tExit > kMaxBuildingY + 1.0) break;   // already above every roof, going up
        if (tNext.x < tNext.y) { cell.x += stepc.x; tNext.x += tDelta.x; }
        else                   { cell.y += stepc.y; tNext.y += tDelta.y; }
    }
    return false;
}
