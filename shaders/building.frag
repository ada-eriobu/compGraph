#version 330 core

in vec3 vWorld;
in vec3 vNormal;
in vec3 vViewNormal;
in vec4 vLightPos;
flat in vec3 vCenter;
flat in vec3 vHalf;

uniform sampler2DArray facadeArray;   // unit 0: facade0..5 (sRGB, mirrored repeat)
uniform sampler2D      shadowMap;     // unit 1: raw depth from the light, compared manually

uniform int   texLayer;       // which facade image this building uses
uniform int   isGlass;        // 1 = glass tower (dense curtain wall, mirror-like), 0 = stone building
uniform int   isGround;       // 1 = the street slab
uniform int   facadeStyle;    // 0 = night windows + facade detail, 1 = raw facade textures, 2 = windows only

uniform vec3  cameraPos;
uniform vec3  lightDir;       // unit vector pointing TOWARDS the light (moon)
uniform vec3  lightColor;
uniform vec3  fogColor;       // LINEAR colour, same as the clear colour of the HDR scene buffer
uniform float fogDensity;

layout(location = 0) out vec4 fragColor;     // linear HDR colour
layout(location = 1) out vec4 fragNormal;    // view-space normal (for SSAO)

const float kWindowGlow = 2.2;   // lit windows are HDR light sources (> 1.0), which is what makes them bloom
const float kTileSize  = 24.0;  // world units covered by one facade image
const float kStreetGap = 40.0;  // must match CityManager: street centre lines at multiples of 40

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

// ---------- shadow map lookup with 3x3 PCF ----------
float shadowFactor(vec3 N, vec3 L) {
    vec3 p = vLightPos.xyz / vLightPos.w * 0.5 + 0.5;
    if (p.z > 1.0) return 1.0;
    float bias = max(0.0020 * (1.0 - dot(N, L)), 0.0005);
    vec2 texel = 1.0 / vec2(textureSize(shadowMap, 0));
    float lit = 0.0;
    for (int x = -1; x <= 1; ++x)
    for (int y = -1; y <= 1; ++y) {
        float d = texture(shadowMap, p.xy + vec2(x, y) * texel).r;
        lit += (p.z - bias > d) ? 0.0 : 1.0;
    }
    return lit / 9.0;
}

// ---------- very cheap stand-in for a reflected night sky ----------
// (gets replaced by real ray-traced reflections later in the project)
vec3 fakeSky(vec3 r, vec3 L) {
    float h = clamp(r.y, 0.0, 1.0);
    vec3 sky = mix(vec3(0.05, 0.06, 0.11), vec3(0.01, 0.015, 0.04), sqrt(h));
    sky += vec3(1.2, 1.3, 1.6) * pow(max(dot(r, L), 0.0), 220.0);
    return sky;
}

// ---------- street slab: asphalt, kerb, sidewalk and lane dashes ----------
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

void main() {
    vec3 N = normalize(vNormal);
    vec3 L = normalize(lightDir);
    vec3 V = normalize(cameraPos - vWorld);

    vec3  albedo   = vec3(0.1);
    vec3  emissive = vec3(0.0);
    float specAmt  = 0.05;
    float shininess = 32.0;
    float mirror   = 0.0;       // how much of the fake sky reflection to add

    if (isGround == 1) {
        albedo = groundAlbedo(vWorld.xz);
        specAmt = 0.10; shininess = 64.0;
        mirror = 0.10;
    } else if (N.y > 0.5) {
        // roofs: dark concrete with a little noise
        float n = hash21(floor(vWorld.xz * 2.0));
        albedo = vec3(0.045, 0.050, 0.062) * (0.8 + 0.4 * n);
    } else {
        // ---- face-local coordinates: s runs along the wall, h is height above the street ----
        vec3 rel = vWorld - vCenter;
        float W, s;
        if (abs(N.x) > 0.5) { W = 2.0 * vHalf.z; s = rel.z + vHalf.z; }
        else                { W = 2.0 * vHalf.x; s = rel.x + vHalf.x; }
        float H = 2.0 * vHalf.y;
        float h = vWorld.y;

        bool  tower   = (isGlass == 1);
        float bseed   = hash21(vCenter.xz);

        // ---- stone detail from the real facade photos (world-space UVs, so no stretching) ----
        vec2 uv = vec2(s, h) / kTileSize + vec2(hash21(vCenter.xz + 3.7), 0.0);
        vec3 tex = texture(facadeArray, vec3(uv, float(texLayer))).rgb;
        float lum = dot(tex, vec3(0.299, 0.587, 0.114));

        vec3 baseWall = tower ? vec3(0.012, 0.026, 0.050) : vec3(0.080, 0.090, 0.140);
        vec3 wall;
        if (facadeStyle == 1)      wall = tex * vec3(0.55, 0.60, 0.80);           // raw facades, moonlit
        else if (facadeStyle == 2) wall = baseWall;                               // plain
        else                       wall = baseWall * (tower ? 1.0 : (0.40 + 1.8 * lum));

        albedo = wall;

        // ---- procedural windows on a regular grid in world units ----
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
            vec2 aa = fwidth(g) * 0.75;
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
            albedo = mix(albedo, glassDark, win);
            if (lit) emissive = litCol * win * kWindowGlow;
            specAmt   = mix(0.05, 0.9, win);
            shininess = mix(32.0, 180.0, win);
            mirror    = win * (tower ? 0.9 : 0.35);
            if (tower) mirror = max(mirror, 0.25);                               // glass towers shine even between panes
        }
    }

    // ---- lighting: moon (directional, shadowed) + dim hemispheric ambient ----
    float sh   = shadowFactor(N, L);
    float ndl  = max(dot(N, L), 0.0);
    vec3  moon = lightColor * 0.45;
    // City skyglow: a lit city never gets truly dark. This is the light that ambient occlusion modulates.
    vec3  amb  = mix(vec3(0.040, 0.046, 0.075), vec3(0.100, 0.130, 0.220), N.y * 0.5 + 0.5);
    if (facadeStyle == 1 && isGround == 0) amb *= 2.5;                           // raw facades need a bit more fill to be readable

    vec3 H2   = normalize(L + V);
    float spec = pow(max(dot(N, H2), 0.0), shininess) * specAmt * step(0.0, ndl);

    vec3 col = albedo * (amb + moon * ndl * sh) + moon * spec * sh + emissive;

    float fres = 0.04 + 0.96 * pow(1.0 - max(dot(N, V), 0.0), 5.0);
    col += fakeSky(reflect(-V, N), L) * fres * mirror * 3.0;

    // ---- exponential-squared fog toward the clear colour. The output stays LINEAR and unclamped (HDR):
    //      exposure, tone mapping and gamma are applied once, in post_composite.frag ----
    float d   = distance(cameraPos, vWorld);
    float fog = 1.0 - exp(-pow(d * fogDensity, 2.0));
    fragColor  = vec4(mix(col, fogColor, clamp(fog, 0.0, 1.0)), 1.0);
    fragNormal = vec4(normalize(vViewNormal), 1.0);
}