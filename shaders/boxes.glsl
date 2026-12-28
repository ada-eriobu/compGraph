// Ray tests for the cars handed to the ray tracer as boxes (shared by rt_reflect.frag and rt_shadow.frag).
// The including shader must declare BEFORE the #include:
//     uniform int  uBoxCount;
//     uniform vec4 uBoxC[24];     // xyz = centre
//     uniform vec4 uBoxH[24];     // xyz = half size, w = travel direction (+1/-1) on a car body, 0 on a cabin
//     uniform vec4 uBoxCol[24];   // rgb = colour, w = 1 for glass

// Entry distance of the ray into an axis-aligned box, or -1. A ray that starts INSIDE the box reports no hit
// (so a pixel on a wheel, which sits partly inside the body box, is never shadowed by its own car).
float rayBox(vec3 ro, vec3 rd, vec3 c, vec3 h, out vec3 n) {
    vec3 sd = vec3(abs(rd.x) < 1e-7 ? 1e-7 : rd.x, abs(rd.y) < 1e-7 ? 1e-7 : rd.y, abs(rd.z) < 1e-7 ? 1e-7 : rd.z);
    vec3 invD = 1.0 / sd;
    vec3 t1 = (c - h - ro) * invD, t2 = (c + h - ro) * invD;
    vec3 tn = min(t1, t2), tf = max(t1, t2);
    float tNear = max(max(tn.x, tn.y), tn.z), tFar = min(min(tf.x, tf.y), tf.z);
    n = vec3(0.0);
    if (tFar < tNear || tNear <= 1e-4) return -1.0;
    if (tn.x >= tn.y && tn.x >= tn.z) n = vec3(-sign(sd.x), 0.0, 0.0);
    else if (tn.y >= tn.z)            n = vec3(0.0, -sign(sd.y), 0.0);
    else                              n = vec3(0.0, 0.0, -sign(sd.z));
    return tNear;
}
