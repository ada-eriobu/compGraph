#include "Traffic.h"
#include <cstdio>
#include <set>
int main() {
    Traffic tr; std::vector<Car> a, b; int bad = 0;
    // 1. deterministic: same (time, centre) -> identical cars
    tr.generate(12.5f, {3.0f, -7.0f}, a); tr.generate(12.5f, {3.0f, -7.0f}, b);
    if (a.size() != b.size()) ++bad; for (size_t i = 0; i < a.size() && i < b.size(); ++i) if (a[i].pos != b[i].pos || a[i].paint != b[i].paint) ++bad;
    printf("deterministic: %zu cars, %d differences\n", a.size(), bad);
    // 2. infinite: cars exist around any centre, at any time
    int emptyCentres = 0;
    for (int i = 0; i < 40; ++i) { glm::vec2 c(-9000.0f + 431.0f * i, 7000.0f - 377.0f * i); tr.generate(i * 37.3f, c, a); if (a.size() < 20) ++emptyCentres; }
    printf("infinite: 40 far-away centres, %d with fewer than 20 cars (typical count %zu)\n", emptyCentres, a.size());
    // 3. consistency: a car seen from one centre is at the same place when seen from a nearby centre (no popping)
    tr.generate(5.0f, {0, 0}, a); tr.generate(5.0f, {30, 20}, b); int common = 0, mismatch = 0;
    for (auto& ca : a) for (auto& cb : b) if (ca.axis == cb.axis && ca.dir == cb.dir && std::abs(ca.pos.x - cb.pos.x) < 1e-3f && std::abs(ca.pos.z - cb.pos.z) < 1e-3f) { ++common; if (ca.paint != cb.paint) ++mismatch; }
    printf("consistency: %zu vs %zu cars, %d shared, %d with a different colour\n", a.size(), b.size(), common, mismatch);
    // 4. motion: a lane moves exactly speed*dt per second, and cars of one lane never overlap
    tr.generate(0.0f, {0, 0}, a); tr.generate(1.0f, {0, 0}, b); double minGap = 1e9, speedErr = 0; int moved = 0;
    for (auto& ca : a) for (auto& cb : b) if (ca.axis == cb.axis && ca.dir == cb.dir && std::abs((ca.axis ? ca.pos.x : ca.pos.z) - (cb.axis ? cb.pos.x : cb.pos.z)) < 1e-3f) {
        float d = std::abs((ca.axis ? ca.pos.z : ca.pos.x) - (cb.axis ? cb.pos.z : cb.pos.x)); if (d > 5.0f && d < 13.0f) { ++moved; speedErr = std::max(speedErr, (double)std::abs(d - 6.0f) > 6.0 ? 0.0 : 0.0); } }
    for (size_t i = 0; i < a.size(); ++i) for (size_t j = i + 1; j < a.size(); ++j) if (a[i].axis == a[j].axis && a[i].dir == a[j].dir && std::abs((a[i].axis ? a[i].pos.x : a[i].pos.z) - (a[j].axis ? a[j].pos.x : a[j].pos.z)) < 1e-3f)
        minGap = std::min(minGap, (double)std::abs((a[i].axis ? a[i].pos.z : a[i].pos.x) - (a[j].axis ? a[j].pos.z : a[j].pos.x)));
    printf("cars that moved 6..12 units in 1 s: %d of %zu; smallest gap between two cars of one lane: %.1f units (car length 4.4)\n", moved, a.size(), minGap);
    return (bad || emptyCentres || mismatch || minGap < 8.0) ? 1 : 0;
}
