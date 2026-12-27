// ===========================================================================================
// Shared by building.frag (rasteriser) and rt_reflect.frag (ray tracer).
// The including shader must declare these BEFORE the #include:
//     uniform sampler2DArray facadeArray;
//     uniform int facadeStyle;      // 0 = night windows + facade detail, 1 = raw facade textures, 2 = windows only
// ===========================================================================================

const float kWindowGlow = 2.2;   // lit windows are HDR light sources (> 1.0), which is what makes them bloom
const float kTileSize   = 24.0;  // world units covered by one facade image
const float kStreetGap  = 40.0;  // must match CityManager: street centre lines at multiples of 40

// ---------- hashing (stable, no textures needed) ----------
float hash21(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}
float hash31(vec3 p3) {
    p3 = fract(p3 * 0.1031);
    p3 += dot(p3, p3.zyx + 31.32);
    return fract((p3.x + p3.y) * p3.z);
}
float valueNoise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash21(i), hash21(i + vec2(1.0, 0.0)), f.x),
               mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), f.x), f.y);
}

// What a surface looks like before lighting
struct Surface {
    vec3  albedo;
    vec3  emissive;     // light the surface gives off itself (lit windows)
    float specAmt;
    float shininess;
    float mirror;       // 0..1 how mirror-like the surface is (drives the ray-traced reflection weight)
};

// ---------- street slab: asphalt, kerb, sidewalk, lane dashes, wet patches ----------
vec3 groundAlbedo(vec2 p) {
    float dx = abs(fract(p.x / kStreetGap + 0.5) - 0.5) * kStreetGap;  // distance to nearest x = k*40 line
    float dz = abs(fract(p.y / kStreetGap + 0.5) - 0.5) * kStreetGap;
    float d  = min(dx, dz);
    vec3 col = (d < 5.0) ? vec3(0.030, 0.030, 0.036) : vec3(0.100, 0.104, 0.115);
    if (abs(d - 5.0) < 0.25) col = vec3(0.14);                           // kerb

    bool alongZ = dx < 0.18 && dz > 6.0;                                 // lane line of a street running along z
    bool alongX = dz < 0.18 && dx > 6.0;
    float dashZ = step(0.5, fract(p.y / 6.0));
    float dashX = step(0.5, fract(p.x / 6.0));
    if ((alongZ && dashZ > 0.5) || (alongX && dashX > 0.5)) col = vec3(0.45, 0.36, 0.08);
    return col;
}

// How wet / mirror-like the street is at p: the roadway is a patchwork of puddles, sidewalks are mostly dry
float groundWetness(vec2 p) {
    float dx = abs(fract(p.x / kStreetGap + 0.5) - 0.5) * kStreetGap;
    float dz = abs(fract(p.y / kStreetGap + 0.5) - 0.5) * kStreetGap;
    float road = 1.0 - smoothstep(4.6, 5.4, min(dx, dz));
    float n = valueNoise(p * 0.11) * 0.65 + valueNoise(p * 0.29 + 7.0) * 0.35;
    float wet = smoothstep(0.38, 0.60, n);
    return road * wet;
}

Surface groundSurface(vec2 p) {
    Surface s;
    float wet = groundWetness(p);
    s.albedo    = groundAlbedo(p);
    s.emissive  = vec3(0.0);
    s.specAmt   = mix(0.10, 0.45, wet);
    s.shininess = mix(64.0, 220.0, wet);
    s.mirror    = mix(0.10, 0.75, wet);
    return s;
}

Surface roofSurface(vec3 worldPos) {
    Surface s;
    float n = hash21(floor(worldPos.xz * 2.0));
    s.albedo    = vec3(0.045, 0.050, 0.062) * (0.8 + 0.4 * n);   // dark concrete with a little noise
    s.emissive  = vec3(0.0);
    s.specAmt   = 0.05;
    s.shininess = 32.0;
    s.mirror    = 0.0;
    return s;
}

// A building wall: stone relief from the facade photos + procedural lit windows on a regular grid in world units.
//   N          outward face normal (axis aligned)
//   center     building centre (y = half height, the building stands on y = 0),  halfExt = half sizes
//   footprint  approximate world size of one pixel here (used for window anti-aliasing and texture LOD)
Surface wallSurface(vec3 N, vec3 worldPos, vec3 center, vec3 halfExt, int texLayer, bool tower, float footprint) {
    Surface sf;
    vec3 rel = worldPos - center;
    float W, s;
    if (abs(N.x) > 0.5) { W = 2.0 * halfExt.z; s = rel.z + halfExt.z; }
    else                { W = 2.0 * halfExt.x; s = rel.x + halfExt.x; }
    float H = 2.0 * halfExt.y;
    float h = worldPos.y;

    float bseed = hash21(center.xz);

    // stone detail from the real facade photos (world-space UVs, so no stretching)
    vec2  uv  = vec2(s, h) / kTileSize + vec2(hash21(center.xz + 3.7), 0.0);
    float texSize = float(textureSize(facadeArray, 0).x);
    float lod = log2(max(footprint * texSize / kTileSize, 1.0));
    vec3  tex = textureLod(facadeArray, vec3(uv, float(texLayer)), lod).rgb;
    float lum = dot(tex, vec3(0.299, 0.587, 0.114));

    vec3 baseWall = tower ? vec3(0.012, 0.026, 0.050) : vec3(0.080, 0.090, 0.140);
    vec3 wall;
    if (facadeStyle == 1)      wall = tex * vec3(0.55, 0.60, 0.80);           // raw facades, moonlit
    else if (facadeStyle == 2) wall = baseWall;                               // plain
    else                       wall = baseWall * (tower ? 1.0 : (0.40 + 1.8 * lum));

    sf.albedo    = wall;
    sf.emissive  = vec3(0.0);
    sf.specAmt   = 0.05;
    sf.shininess = 32.0;
    sf.mirror    = 0.0;

    if (facadeStyle != 1) {
        float cellW = tower ? 2.6 : 5.0;
        float cellH = tower ? 3.6 : 4.2;
        float cols = max(1.0, floor(W / cellW + 0.5));
        float rows = max(1.0, floor(H / cellH + 0.5));
        vec2  g  = vec2(s / W * cols, h / H * rows);
        vec2  id = floor(g);
        vec2  f  = fract(g);

        vec2 lo = tower ? vec2(0.07, 0.10) : vec2(0.22, 0.26);
        vec2 hi = tower ? vec2(0.93, 0.90) : vec2(0.78, 0.76);
        vec2 aa = vec2(footprint / (W / cols), footprint / (H / rows)) * 0.75;   // one pixel, in window-cell units
        vec2 m  = smoothstep(lo - aa, lo + aa, f) * (1.0 - smoothstep(hi - aa, hi + aa, f));
        float win = m.x * m.y;

        float face = (N.x > 0.5) ? 1.0 : (N.x < -0.5) ? 2.0 : (N.z > 0.5) ? 3.0 : 4.0;
        float pLit = mix(0.15, 0.70, bseed) * (tower ? 1.2 : 1.0);
        float r    = hash31(vec3(id, face + bseed * 37.0));
        bool  lit  = r < pLit;
        if (hash21(vec2(id.y, bseed * 91.0 + face)) < 0.07) lit = true;      // an occasional fully lit floor

        float warm = step(0.80, hash21(id + bseed * 13.0));
        vec3 litCol = mix(vec3(1.0, 0.50, 0.18), vec3(0.42, 0.68, 1.0), warm);
        litCol *= mix(0.55, 1.15, hash21(id * 1.7 + bseed));

        vec3 glassDark = tower ? vec3(0.004, 0.010, 0.025) : vec3(0.006, 0.010, 0.022);
        sf.albedo = mix(sf.albedo, glassDark, win);
        if (lit) sf.emissive = litCol * win * kWindowGlow;
        sf.specAmt   = mix(0.05, 0.9, win);
        sf.shininess = mix(32.0, 180.0, win);
        sf.mirror    = win * (tower ? 0.9 : 0.35);
        if (tower) sf.mirror = max(sf.mirror, 0.25);                         // glass towers shine even between panes
    }
    return sf;
}

// Moon (directional) + city skyglow ambient. 'shadow' is the moon's visibility 0..1.
vec3 shadeSurface(Surface s, vec3 N, vec3 V, vec3 L, vec3 lightColor, float shadow, bool ground) {
    float ndl  = max(dot(N, L), 0.0);
    vec3  moon = lightColor * 0.45;
    // City skyglow: a lit city never gets truly dark. This is the light that ambient occlusion modulates.
    vec3  amb  = mix(vec3(0.040, 0.046, 0.075), vec3(0.100, 0.130, 0.220), N.y * 0.5 + 0.5);
    if (facadeStyle == 1 && !ground) amb *= 2.5;                             // raw facades need a bit more fill to be readable

    vec3  H2   = normalize(L + V);
    float spec = pow(max(dot(N, H2), 0.0), s.shininess) * s.specAmt * step(0.0, ndl);
    return s.albedo * (amb + moon * ndl * shadow) + moon * spec * shadow + s.emissive;
}
