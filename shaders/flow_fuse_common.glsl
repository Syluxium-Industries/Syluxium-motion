// Copyright (c) 2026 Syluxium Industries.
// SPDX-License-Identifier: MIT
// Syluxium Motion: open source under the MIT License, see LICENSE.

vec4 tensorAt(texture2D t, sampler s, ivec2 p, int g, ivec2 size) {
    if (any(lessThan(p, ivec2(0))) || any(greaterThanEqual(p, size))) return vec4(0.0);
    return texelFetch(sampler2D(t, s), ivec2(p.x + g * size.x, p.y), 0);
}

vec4 tensorClamped(texture2D t, sampler s, ivec2 p, int g, ivec2 size) {
    p = clamp(p, ivec2(0), size - 1);
    return texelFetch(sampler2D(t, s), ivec2(p.x + g * size.x, p.y), 0);
}

vec4 tensorResized(texture2D t, sampler s, ivec2 q, int g, ivec2 from, ivec2 to) {
    const vec2 f = max((vec2(q) + 0.5) * vec2(from) / vec2(to) - 0.5, vec2(0.0));
    const ivec2 i0 = min(ivec2(floor(f)), from - 1);
    const ivec2 i1 = min(i0 + 1, from - 1);
    const vec2 l = f - vec2(i0);
    const vec4 a = tensorClamped(t, s, ivec2(i0.x, i0.y), g, from);
    const vec4 b = tensorClamped(t, s, ivec2(i1.x, i0.y), g, from);
    const vec4 c = tensorClamped(t, s, ivec2(i0.x, i1.y), g, from);
    const vec4 d = tensorClamped(t, s, ivec2(i1.x, i1.y), g, from);
    return mix(mix(a, b, l.x), mix(c, d, l.x), l.y);
}

vec4 tensorLinear(texture2D t, sampler s, vec2 pos, int g, ivec2 size, ivec2 raw) {
    pos = clamp(pos, vec2(0.5), vec2(size) - 0.5);
    return textureLod(sampler2D(t, s), vec2(pos.x + float(g * size.x), pos.y) / vec2(raw), 0.0);
}

void warpPair(texture2D prevF, texture2D curF, texture2D flowT, sampler s, vec2 uv, float t, out vec3 a, out vec3 b) {
    vec2 v = textureLod(sampler2D(flowT, s), uv, 0.0).xy;
    for (int i = 0; i < 3; ++i) v = textureLod(sampler2D(flowT, s), uv - (t - 0.5) * v, 0.0).xy;
    a = textureLod(sampler2D(prevF, s), uv - t * v, 0.0).rgb;
    b = textureLod(sampler2D(curF, s), uv + (1.0 - t) * v, 0.0).rgb;
}
