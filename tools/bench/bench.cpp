// Copyright (c) 2026 Syluxium Industries.
// SPDX-License-Identifier: MIT
#include "syluxium_motion/context.hpp"
#include "syluxium_motion/device.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace sm = syluxium::motion;

namespace {

uint32_t hash(uint32_t x, uint32_t y) {
    uint32_t h = x * 374761393u + y * 668265263u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return h ^ (h >> 16);
}

float noise(float x, float y) {
    const float fx = std::floor(x), fy = std::floor(y);
    const uint32_t ix = uint32_t(int32_t(fx)), iy = uint32_t(int32_t(fy));
    const float tx = x - fx, ty = y - fy;
    auto v = [&](uint32_t a, uint32_t b) { return float(hash(a, b) & 0xffff) / 65535.0f; };
    const float a = v(ix, iy), b = v(ix + 1, iy), c = v(ix, iy + 1), d = v(ix + 1, iy + 1);
    return (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty;
}

void texture(float x, float y, float* c) {
    const float n1 = noise(x / 37.0f, y / 37.0f), n2 = noise(x / 9.0f + 50, y / 9.0f), n3 = noise(x / 3.0f, y / 3.0f + 90);
    c[0] = 0.15f + 0.5f * n1 + 0.25f * n2;
    c[1] = 0.1f + 0.45f * n2 + 0.3f * n3;
    c[2] = 0.2f + 0.4f * n1 + 0.3f * n3;
}

std::vector<uint8_t> render(uint32_t w, uint32_t h, double t, float speed) {
    std::vector<uint8_t> px(size_t(w) * h * 4);
    const float bx = speed * float(t), by = 0.25f * speed * float(t);
    const float ox = 0.2f * w + 1.5f * speed * float(std::fmod(t, 16.0)), oy = 0.35f * h, os = 0.22f * h;
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) {
            float c[3];
            if (x >= ox && x < ox + os && y >= oy && y < oy + os) {
                texture((x - ox) * 1.7f + 900, (y - oy) * 1.7f, c);
                c[0] = 1.0f - c[0];
            } else {
                texture(x + bx, y + by, c);
            }
            uint8_t* p = &px[(size_t(y) * w + x) * 4];
            for (int i = 0; i < 3; ++i) p[i] = uint8_t(std::clamp(c[i], 0.0f, 1.0f) * 255.0f + 0.5f);
            p[3] = 255;
        }
    return px;
}

double psnr(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    double se = 0;
    size_t n = 0;
    for (size_t i = 0; i + 3 < a.size(); i += 4)
        for (int c = 0; c < 3; ++c, ++n) {
            const double d = double(a[i + c]) - double(b[i + c]);
            se += d * d;
        }
    const double mse = se / double(n);
    return mse <= 0 ? 99.0 : 10.0 * std::log10(255.0 * 255.0 / mse);
}

}

int main(int argc, char** argv) {
    uint32_t w = 1280, h = 720, mult = 2, bench = 200, tight = 0;
    uint64_t frames = 10;
    float flow = 1.0f, speed = 10.0f;
    bool perf = false, stats = false, noInterp = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--size") std::sscanf(next(), "%ux%u", &w, &h);
        else if (a == "-m") mult = uint32_t(std::clamp(std::atoi(next()), 2, 8));
        else if (a == "--bench") bench = uint32_t(std::max(0, std::atoi(next())));
        else if (a == "--tight") tight = uint32_t(std::max(0, std::atoi(next())));
        else if (a == "--frames") frames = uint64_t(std::max(4, std::atoi(next())));
        else if (a == "--flow") flow = float(std::atof(next()));
        else if (a == "--speed") speed = float(std::atof(next()));
        else if (a == "--perf") perf = true;
        else if (a == "--stats") stats = true;
        else if (a == "--no-interp") noInterp = true;
    }
    try {
        sm::Device dev({.performance = perf, .interop = false});
        std::printf("GPU %s, Vulkan %u.%u, sync2 %s, fp16 %s, motion %s\n", dev.name().c_str(), VK_API_VERSION_MAJOR(dev.apiVersion()),
                    VK_API_VERSION_MINOR(dev.apiVersion()), dev.sync2Mode() == 0 ? "core" : dev.sync2Mode() == 1 ? "extension" : "translated",
                    dev.float16() ? "yes" : "no", dev.flow16() ? "16-bit" : "32-bit");
        const uint32_t G = mult - 1;
        sm::Context ctx(dev, {.extent = {w, h}, .hdr = false, .flowScale = flow, .generated = G, .exportable = false});
        std::printf("%ux%u, %ux, flow %.2f, %s mode, %zu dispatches per frame\n", w, h, mult, flow, perf ? "performance" : "quality",
                    ctx.dispatchCount());

        std::vector<uint8_t> prev, cur;
        double gen = 0, blend = 0;
        int n = 0;
        for (uint64_t k = 0; k < frames; ++k) {
            prev = std::move(cur);
            cur = render(w, h, double(k), speed);
            ctx.testUpload(k, cur);
            ctx.submit(k);
            if (k == 0) { ctx.testConsumed(k); continue; }
            for (uint32_t p = 0; p < G; ++p) {
                const double t = double(p + 1) / double(G + 1);
                const auto out = ctx.testDownload(k, p);
                if (k >= 3) {
                    const auto truth = render(w, h, double(k - 1) + t, speed);
                    std::vector<uint8_t> mix(truth.size());
                    for (size_t i = 0; i < mix.size(); ++i) mix[i] = uint8_t(double(prev[i]) * (1 - t) + double(cur[i]) * t + 0.5);
                    gen += psnr(out, truth);
                    blend += psnr(mix, truth);
                    ++n;
                }
            }
            ctx.testConsumed(k);
        }
        if (n) std::printf("quality: generated %.2f dB, plain blend %.2f dB\n", gen / n, blend / n);

        std::vector<double> ms;
        for (uint64_t k = frames; k < frames + bench; ++k) {
            ctx.testUpload(k, (k - frames) % 2 ? cur : prev);
            ctx.submit(k);
            ctx.testDownload(k, G - 1);
            ctx.testConsumed(k);
            if (ctx.lastGpuMs() > 0 && k >= frames + 8) ms.push_back(ctx.lastGpuMs());
        }
        if (!ms.empty()) {
            std::sort(ms.begin(), ms.end());
            std::printf("GPU time: %.2f ms per real frame (median of %zu; min %.2f, 90%% %.2f)\n", ms[ms.size() / 2], ms.size(),
                        ms.front(), ms[ms.size() * 9 / 10]);
        }
        if (tight) {
            const auto& vk = dev.vk();
            const VkSemaphore tl = ctx.timelineSemaphore(), cons = ctx.consumedSemaphore();
            auto wait = [&](uint64_t v) {
                VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
                wi.semaphoreCount = 1;
                wi.pSemaphores = &tl;
                wi.pValues = &v;
                vk.vkWaitSemaphores(dev.handle(), &wi, 5'000'000'000ull);
            };
            auto signal = [&](VkSemaphore s, uint64_t v) {
                VkSemaphoreSignalInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO};
                si.semaphore = s;
                si.value = v;
                vk.vkSignalSemaphore(dev.handle(), &si);
            };
            uint64_t k = frames + bench;
            wait(ctx.generated(k - 1, G - 1));
            std::vector<double> gms;
            std::chrono::steady_clock::time_point t0;
            const uint32_t warm = tight * 3 / 4;
            for (uint32_t i = 0; i < tight; ++i, ++k) {
                if (i == warm) t0 = std::chrono::steady_clock::now();
                signal(tl, ctx.inputReady(k));
                if (noInterp) ctx.submit(k, 0, nullptr);
                else ctx.submit(k);
                wait(ctx.generated(k, G - 1));
                signal(cons, k + 1);
                if (i >= warm && ctx.lastGpuMs() > 0) gms.push_back(ctx.lastGpuMs());
            }
            const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / double(tight - warm);
            std::sort(gms.begin(), gms.end());
            std::printf("back to back: %.2f ms per real frame wall clock, GPU %.2f ms median (min %.2f)\n", wall,
                        gms.empty() ? 0.0 : gms[gms.size() / 2], gms.empty() ? 0.0 : gms.front());
        }
        if (stats)
            for (const auto& l : ctx.debugStats()) std::printf("  %s\n", l.c_str());
    } catch (const std::exception& e) {
        std::printf("failed: %s\n", e.what());
        return 1;
    }
    return 0;
}
