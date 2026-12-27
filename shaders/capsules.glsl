// Ray tests for the bot proxy (shared by rt_reflect.frag and rt_shadow.frag)
// ---------------------------------------------------------------------------------------------
// Bot proxy: capsules (a segment swept by a sphere). Ray vs capsule = finite cylinder + the two end spheres.
// ---------------------------------------------------------------------------------------------
float raySphere(vec3 ro, vec3 rd, vec3 c, float r) {
    vec3 oc = ro - c;
    float b = dot(oc, rd), cc = dot(oc, oc) - r * r;
    float h = b * b - cc;
    if (h < 0.0) return -1.0;
    h = sqrt(h);
    float t = -b - h;
    if (t > 1e-4) return t;
    t = -b + h;
    return t > 1e-4 ? t : -1.0;
}

float rayCapsule(vec3 ro, vec3 rd, vec3 a, vec3 b, float r) {
    vec3 ab = b - a;
    float len = length(ab);
    if (len < 1e-4) return raySphere(ro, rd, a, r);
    vec3 u  = ab / len;
    vec3 oa = ro - a;
    vec3 dp = rd - u * dot(rd, u);       // ray direction / origin with the axis component removed
    vec3 op = oa - u * dot(oa, u);
    float qa = dot(dp, dp), qb = dot(op, dp), qc = dot(op, op) - r * r;
    float best = -1.0;
    if (qa > 1e-8) {
        float h = qb * qb - qa * qc;
        if (h >= 0.0) {
            float t = (-qb - sqrt(h)) / qa;
            float y = dot(oa + rd * t, u);                      // position along the axis
            if (t > 1e-4 && y >= 0.0 && y <= len) best = t;     // hit on the cylinder part
        }
    }
    float ta = raySphere(ro, rd, a, r), tb = raySphere(ro, rd, b, r);
    if (ta > 0.0 && (best < 0.0 || ta < best)) best = ta;
    if (tb > 0.0 && (best < 0.0 || tb < best)) best = tb;
    return best;
}

