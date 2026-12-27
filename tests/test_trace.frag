#version 330 core
#include "city_grid.glsl"
uniform sampler2D uIn0;
uniform sampler2D uIn1;
uniform int uMode;
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    if (uMode == 0) {                       // building query for one grid cell
        vec4 q = texelFetch(uIn0, p, 0);
        vec3 c, h; int l; bool t;
        bool ex = buildingAt(ivec2(q.xy), c, h, l, t);
        o0 = vec4(ex ? 1.0 : 0.0, c);
        o1 = vec4(h, float(l) + (t ? 0.5 : 0.0));
    } else {                                // one ray per pixel
        vec4 ro = texelFetch(uIn0, p, 0);
        vec4 rd = texelFetch(uIn1, p, 0);
        CityHit ch;
        bool hit = traceCity(ro.xyz, rd.xyz, ro.w, ch);
        o0 = vec4(hit ? 1.0 : 0.0, ch.t, float(ch.layer), ch.tower ? 1.0 : 0.0);
        o1 = vec4(ch.N, 0.0);
    }
}
