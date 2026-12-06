// --probe-window: presents 300 frames of a cycling clear colour through vk_present_image, reads the swapchain image back
// and compares every pixel, measures the vsync rate, flips the focus state and drives the cursor release with synthetic
// window events (the window back end's wsys_probe_*, gfx_wsys.h) and resizes the window. Then the present's scaler for a
// picture larger than the window on an axis (vk_fsr.c, shaders/downscale.comp): a noise picture shown over the whole
// window and every pixel compared with the same filter computed here (scaler_check). Run with AC_VK_VALIDATION=1
// to count validation errors.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "gfx.h"
#include "gfx_wsys.h"
#include "input.h"
#include "ui/menu.h"
#include "vk.h"
#include "platform/platform.h"

#define SRC_W 640
#define SRC_H 360
#define FRAMES 300

typedef struct {
    VkImage img;
    VmaAllocation alloc;
    VkCommandPool pool;
    VkCommandBuffer cb;
    VkFence fence;
} Source;

static int fail(const char *what) {
    printf("probe-window: FAILED (%s)\n", what);
    return 1;
}

static void barrier(VkCommandBuffer cb, VkImage img, VkImageLayout from, VkImageLayout to, VkPipelineStageFlags2 s0,
                    VkAccessFlags2 a0, VkPipelineStageFlags2 s1, VkAccessFlags2 a1) {
    VkImageMemoryBarrier2 b = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = s0, .srcAccessMask = a0,
                               .dstStageMask = s1, .dstAccessMask = a1, .oldLayout = from, .newLayout = to,
                               .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                               .image = img, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VkDependencyInfo d = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b};
    vkCmdPipelineBarrier2(cb, &d);
}

static int source_create(Source *s) {
    VkCtx *c = vk_ctx();
    VkImageCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
                            .format = VK_FORMAT_R8G8B8A8_UNORM, .extent = {SRC_W, SRC_H, 1}, .mipLevels = 1, .arrayLayers = 1,
                            .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (vmaCreateImage(c->vma, &ii, &ai, &s->img, &s->alloc, NULL) != VK_SUCCESS) return 0;
    VkCommandPoolCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                  .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = c->gfx_family};
    if (vkCreateCommandPool(c->device, &pi, NULL, &s->pool) != VK_SUCCESS) return 0;
    VkCommandBufferAllocateInfo ba = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = s->pool,
                                      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    if (vkAllocateCommandBuffers(c->device, &ba, &s->cb) != VK_SUCCESS) return 0;
    VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    return vkCreateFence(c->device, &fi, NULL, &s->fence) == VK_SUCCESS;
}

static void source_destroy(Source *s) {
    VkCtx *c = vk_ctx();
    if (s->fence) vkDestroyFence(c->device, s->fence, NULL);
    if (s->pool) vkDestroyCommandPool(c->device, s->pool, NULL);
    if (s->img) vmaDestroyImage(c->vma, s->img, s->alloc);
}

// Clears the source to rgba and leaves it in TRANSFER_SRC_OPTIMAL; the GPU work is waited for here, which is stricter
// than the vk_present_image contract needs.
static int source_clear(Source *s, int first, const float rgba[4]) {
    VkCtx *c = vk_ctx();
    vkResetCommandBuffer(s->cb, 0);
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                   .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    vkBeginCommandBuffer(s->cb, &bi);
    barrier(s->cb, s->img, first ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT, first ? 0 : VK_ACCESS_2_TRANSFER_READ_BIT,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkClearColorValue cv;
    memcpy(cv.float32, rgba, sizeof cv.float32);
    VkImageSubresourceRange rng = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(s->cb, s->img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &rng);
    barrier(s->cb, s->img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            VK_ACCESS_2_TRANSFER_READ_BIT);
    vkEndCommandBuffer(s->cb);
    VkCommandBufferSubmitInfo cbi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = s->cb};
    VkSubmitInfo2 si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .commandBufferInfoCount = 1, .pCommandBufferInfos = &cbi};
    vk_queue_lock();
    VkResult r = vkQueueSubmit2(c->gfx_queue, 1, &si, s->fence);
    vk_queue_unlock();
    if (r != VK_SUCCESS) return 0;
    r = vkWaitForFences(c->device, 1, &s->fence, VK_TRUE, 5000000000ull);
    vkResetFences(c->device, 1, &s->fence);
    return r == VK_SUCCESS;
}

static uint8_t to_byte(float f) { return (uint8_t)(f * 255.0f + 0.5f); }

// Presents one colour and checks every pixel of the readback. Returns 0 when it matches.
static int present_and_check(Source *s, int first, int i, int *w_out, int *h_out) {
    float rgba[4] = {(float)((i * 7) & 255) / 255.0f, (float)((i * 13) & 255) / 255.0f, (float)((i * 29) & 255) / 255.0f, 1.0f};
    if (!source_clear(s, first, rgba)) return 1;
    vk_present_image(s->img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_FORMAT_R8G8B8A8_UNORM, SRC_W, SRC_H, NULL);
    const uint8_t *px;
    int w, h;
    VkFormat fmt;
    if (!vk_present_captured(&px, &w, &h, &fmt)) { printf("probe-window: frame %d was not presented\n", i); return 2; }
    uint8_t rgb[3] = {to_byte(rgba[0]), to_byte(rgba[1]), to_byte(rgba[2])};
    uint8_t want[4];
    if (fmt == VK_FORMAT_B8G8R8A8_UNORM) { want[0] = rgb[2]; want[1] = rgb[1]; want[2] = rgb[0]; }
    else if (fmt == VK_FORMAT_R8G8B8A8_UNORM) { want[0] = rgb[0]; want[1] = rgb[1]; want[2] = rgb[2]; }
    else { printf("probe-window: swapchain format %d is not UNORM RGBA/BGRA\n", (int)fmt); return 3; }
    want[3] = 255;
    uint32_t wv, black = 0xff000000u;   // opaque black in both byte orders
    memcpy(&wv, want, 4);
    int r[4];   // the picture's rectangle; bars of black around it when the window's shape differs
    gfx_fit_rect(SRC_W, SRC_H, w, h, r);
    const uint32_t *p = (const uint32_t *)px;
    for (long k = 0, n = (long)w * h; k < n; k++) {
        int x = (int)(k % w), y = (int)(k / w);
        uint32_t e = x >= r[0] && x < r[0] + r[2] && y >= r[1] && y < r[1] + r[3] ? wv : black;
        if (p[k] != e) {
            printf("probe-window: frame %d pixel %ld (%d, %d) is %08x, expected %08x\n", i, k, x, y, p[k], e);
            return 4;
        }
    }
    *w_out = w;
    *h_out = h;
    return 0;
}

// ---- The present's scaler for a picture larger than the window on an axis (vk_fsr.c, shaders/downscale.comp). A noise
// picture (every texel its own value, so every weight counts) in a GENERAL image is shown over the whole window with
// RCAS off, and every pixel of the readback is compared with the filter computed here, the shader's arithmetic in C:
// an axis that is reduced takes the area average of the texels under the pixel, one that is enlarged Lanczos 2 over
// four texels, kept between the two the pixel's centre lies between. Three crops, each starting off the image's
// corner (the texels beside the crop must not be read): 3/4 of the window's width and 3/2 of its height (3840x2160 on
// a 5120x1440 screen: enlarged across, reduced down), 3/2 of both (2160p on a 1440p screen), 3/2 and 3/4. The window
// has whatever size the desktop gave it, so the ratios are not round numbers; where a pixel's span ends within a
// rounding error of a texel's edge, the GPU may take one texel more or less than this code, with a weight next to
// nothing, so the comparison stands.
#define SCALE_TAPS 8

static float lanczos2(float d) {
    float d2 = d * d < 4.0f ? d * d : 4.0f;
    float a = 0.4f * d2 - 1.0f, b = 0.25f * d2 - 1.0f;
    return (1.5625f * a * a - 0.5625f) * b * b;
}

static int scale_taps(float p, float ratio, float org, int *lo, float w[SCALE_TAPS], int keep[2]) {
    if (ratio >= 1.0f) {
        float a = org + p * ratio, b = a + ratio;
        *lo = (int)floorf(a);
        int n = (int)ceilf(b) - *lo;
        if (n > SCALE_TAPS) n = SCALE_TAPS;
        for (int i = 0; i < n; i++) {
            float l = (float)(*lo + i), h = l + 1.0f;
            w[i] = (b < h ? b : h) - (a > l ? a : l);
        }
        keep[0] = 0, keep[1] = n - 1;
        return n;
    }
    float c = org + (p + 0.5f) * ratio;
    *lo = (int)floorf(c - 0.5f) - 1;
    for (int i = 0; i < 4; i++) w[i] = lanczos2((float)(*lo + i) + 0.5f - c);
    keep[0] = 1, keep[1] = 2;
    return 4;
}

static uint8_t noise(uint32_t x, uint32_t y, uint32_t ch) {
    uint32_t v = x * 0x9e3779b1u ^ y * 0x85ebca6bu ^ ch * 0xc2b2ae35u;
    v ^= v >> 15, v *= 0x2c1b3c6du, v ^= v >> 12, v *= 0x297a2d39u, v ^= v >> 15;
    return (uint8_t)v;
}

// One crop of the iw x ih picture tex shown over the w x h window: the largest difference from the filter, in 8-bit
// steps, or -1 when the present did not come back at the window's size.
static float scaler_case(VkImage img, const uint8_t *tex, int iw, int ih, const int crop[4], int w, int h) {
    vk_present_image(img, VK_IMAGE_LAYOUT_GENERAL, VK_FORMAT_R8G8B8A8_UNORM, iw, ih, crop);
    const uint8_t *px;
    int pw, ph;
    VkFormat fmt;
    if (!vk_present_captured(&px, &pw, &ph, &fmt) || pw != w || ph != h) return -1.0f;
    int bgra = fmt == VK_FORMAT_B8G8R8A8_UNORM;
    float rx = (float)crop[2] / (float)w, ry = (float)crop[3] / (float)h, worst = 0;
    int enlarged = rx < 1.0f || ry < 1.0f;
    int x1 = crop[0] + crop[2] - 1, y1 = crop[1] + crop[3] - 1;
    for (int y = 0; y < h; y++) {
        float wy[SCALE_TAPS];
        int ly, ky[2], ny = scale_taps((float)y, ry, (float)crop[1], &ly, wy, ky);
        for (int x = 0; x < w; x++) {
            float wx[SCALE_TAPS];
            int lx, kx[2], nx = scale_taps((float)x, rx, (float)crop[0], &lx, wx, kx);
            float sum[3] = {0, 0, 0}, total = 0, least[3] = {1e30f, 1e30f, 1e30f}, most[3] = {-1e30f, -1e30f, -1e30f};
            for (int j = 0; j < ny; j++)
                for (int i = 0; i < nx; i++) {
                    int tx = lx + i, ty = ly + j;
                    tx = tx < crop[0] ? crop[0] : tx > x1 ? x1 : tx;
                    ty = ty < crop[1] ? crop[1] : ty > y1 ? y1 : ty;
                    const uint8_t *t = tex + ((size_t)ty * (size_t)iw + (size_t)tx) * 4;
                    float wt = wx[i] * wy[j];
                    total += wt;
                    int kept = enlarged && j >= ky[0] && j <= ky[1] && i >= kx[0] && i <= kx[1];
                    for (int k = 0; k < 3; k++) {
                        float v = (float)t[k] / 255.0f;
                        sum[k] += wt * v;
                        if (kept && v < least[k]) least[k] = v;
                        if (kept && v > most[k]) most[k] = v;
                    }
                }
            const uint8_t *o = px + ((size_t)y * (size_t)w + (size_t)x) * 4;
            for (int k = 0; k < 3; k++) {
                float e = sum[k] / (total > 1e-6f ? total : 1e-6f);
                if (enlarged) e = e < least[k] ? least[k] : e > most[k] ? most[k] : e;
                float d = fabsf((float)o[bgra ? 2 - k : k] - e * 255.0f);
                if (d > worst) worst = d;
            }
        }
    }
    return worst;
}

static int scaler_check(Source *s, int w, int h) {
    VkCtx *c = vk_ctx();
    cfg_set("AC_UPSCALER", "fsr");
    cfg_set("AC_SHARPNESS", "0");
    if (strcmp(cfg_value("AC_UPSCALER"), "fsr") || cfg_int("AC_SHARPNESS")) {
        printf("probe-window: AC_UPSCALER or AC_SHARPNESS is set in the environment: the scaler check needs fsr and 0\n");
        return 0;
    }
    int iw = w * 3 / 2 + 16, ih = h * 3 / 2 + 16;
    size_t n = (size_t)iw * (size_t)ih * 4;
    uint8_t *tex = malloc(n);
    if (!tex) return 0;
    for (int y = 0; y < ih; y++)
        for (int x = 0; x < iw; x++) {
            uint8_t *t = tex + ((size_t)y * (size_t)iw + (size_t)x) * 4;
            for (uint32_t k = 0; k < 3; k++) t[k] = noise((uint32_t)x, (uint32_t)y, k);
            t[3] = 255;
        }
    VkImage img = VK_NULL_HANDLE;
    VmaAllocation ia = NULL, ba = NULL;
    VkBuffer buf = VK_NULL_HANDLE;
    VkImageCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
                            .format = VK_FORMAT_R8G8B8A8_UNORM, .extent = {(uint32_t)iw, (uint32_t)ih, 1}, .mipLevels = 1,
                            .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                     VK_IMAGE_USAGE_TRANSFER_DST_BIT};
    VmaAllocationCreateInfo iai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = n,
                             .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT};
    VmaAllocationCreateInfo bai = {.usage = VMA_MEMORY_USAGE_AUTO,
                                   .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                                            VMA_ALLOCATION_CREATE_MAPPED_BIT};
    VmaAllocationInfo info;
    int ok = vmaCreateImage(c->vma, &ii, &iai, &img, &ia, NULL) == VK_SUCCESS &&
             vmaCreateBuffer(c->vma, &bi, &bai, &buf, &ba, &info) == VK_SUCCESS && info.pMappedData;
    if (ok) {
        memcpy(info.pMappedData, tex, n);
        vmaFlushAllocation(c->vma, ba, 0, VK_WHOLE_SIZE);
        vkResetCommandBuffer(s->cb, 0);
        VkCommandBufferBeginInfo cbi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        vkBeginCommandBuffer(s->cb, &cbi);
        barrier(s->cb, img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                0, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        VkBufferImageCopy bc = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                                .imageExtent = {(uint32_t)iw, (uint32_t)ih, 1}};
        vkCmdCopyBufferToImage(s->cb, buf, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bc);
        barrier(s->cb, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
        vkEndCommandBuffer(s->cb);
        VkCommandBufferSubmitInfo csi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = s->cb};
        VkSubmitInfo2 si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .commandBufferInfoCount = 1,
                            .pCommandBufferInfos = &csi};
        vk_queue_lock();
        ok = vkQueueSubmit2(c->gfx_queue, 1, &si, s->fence) == VK_SUCCESS;
        vk_queue_unlock();
        ok = ok && vkWaitForFences(c->device, 1, &s->fence, VK_TRUE, 5000000000ull) == VK_SUCCESS;
        vkResetFences(c->device, 1, &s->fence);
    }
    static const struct { int wn, hn; const char *what; } cases[3] = {
        {3, 6, "enlarged across, reduced down"}, {6, 6, "reduced both ways"}, {6, 3, "reduced across, enlarged down"}};
    vk_present_shape_set((float)w / (float)h);   // the picture over the whole window, whatever the crop's shape
    for (int i = 0; ok && i < 3; i++) {
        int crop[4] = {5, 7, w * cases[i].wn / 4, h * cases[i].hn / 4};
        float worst = scaler_case(img, tex, iw, ih, crop, w, h);
        // the pass writes 16-bit floats and the copy to the window rounds them to 8 bits: within one step
        printf("probe-window: scaler %dx%d to %dx%d (%s): largest difference %.3f of 255\n", crop[2], crop[3], w, h,
               cases[i].what, (double)worst);
        ok = worst >= 0 && worst <= 1.0f;
    }
    vk_present_shape_set(0);
    vk_queue_lock();
    vkDeviceWaitIdle(c->device);   // the last present read the image
    vk_queue_unlock();
    if (buf) vmaDestroyBuffer(c->vma, buf, ba);
    if (img) vmaDestroyImage(c->vma, img, ia);
    free(tex);
    return ok;
}

#ifdef _WIN32
// A foreground display test. Hold one colour while switching modes, and require actual driver
// ownership before counting an exclusive transition. All overrides last only for this process.
static int check_window_mode(Source *s, int fullscreen, int exclusive, const char *step) {
    uint64_t deadline = plat_now_ns() + 3000000000ull;
    do {
        vk_present_image(s->img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_FORMAT_R8G8B8A8_UNORM,
                         SRC_W, SRC_H, NULL);
        if (gfx_window_is_fullscreen() == fullscreen && gfx_window_exclusive_active() == exclusive) {
            const uint8_t *pixels;
            int w, h, client_w, client_h;
            VkFormat fmt;
            wsys_client_size(&client_w, &client_h);
            if (vk_present_captured(&pixels, &w, &h, &fmt) && w > 0 && h > 0 &&
                w == client_w && h == client_h &&
                (fmt == VK_FORMAT_B8G8R8A8_UNORM || fmt == VK_FORMAT_R8G8B8A8_UNORM)) {
                const uint8_t *center = pixels + 4 * ((size_t)(h / 2) * w + w / 2);
                if (center[0] == 24 && center[1] == 36 && center[2] == 24) {
                    printf("probe-window-modes: %s (%dx%d, exclusive=%d)\n", step, w, h, exclusive);
                    return 1;
                }
            }
        }
        plat_sleep_ms(16);
    } while (plat_now_ns() < deadline);
    int client_w = 0, client_h = 0;
    wsys_client_size(&client_w, &client_h);
    fprintf(stderr, "probe-window-modes: failed at %s (setting=%d, focused=%d, foreground=%d, "
                    "target=%p, fullscreen=%d, exclusive=%d, client=%dx%d)\n",
            step, cfg_int("AC_FULLSCREEN"), gfx_window_focused(), wsys_foreground(),
            wsys_exclusive_monitor(), gfx_window_is_fullscreen(), gfx_window_exclusive_active(),
            client_w, client_h);
    return 0;
}

int probe_window_modes(void) {
    if (cfg_from_env("AC_FULLSCREEN")) return fail("unset AC_FULLSCREEN so the probe can change modes");
    cfg_set("AC_FULLSCREEN", "0");
    gfx_window_start();
    if (!vk_ctx()) return fail("no Vulkan device");
    Source s = {0};
    if (!source_create(&s)) return fail("source image");
    const float color[4] = {24.0f / 255, 36.0f / 255, 24.0f / 255, 1.0f};
    vk_present_capture(1);
    int ok = source_clear(&s, 1, color) && check_window_mode(&s, 0, 0, "Windowed");
    if (ok) {
        cfg_set("AC_FULLSCREEN", "1");
        ok = check_window_mode(&s, 1, 0, "Windowed fullscreen");
    }
    if (ok) {
        cfg_set("AC_FULLSCREEN", "2");
        ok = check_window_mode(&s, 1, 1, "Exclusive fullscreen");
    }
    if (ok) {
        wsys_probe_focus(0);
        ok = check_window_mode(&s, 1, 0, "focus lost");
        wsys_probe_focus(1);
        if (ok) ok = check_window_mode(&s, 1, 1, "focus restored");
    }
    cfg_set("AC_FULLSCREEN", "0");
    ok = check_window_mode(&s, 0, 0, "back to Windowed") && ok;
    vk_present_capture(0);
    vk_queue_lock();
    vkDeviceWaitIdle(vk_ctx()->device);
    vk_queue_unlock();
    source_destroy(&s);
    vk_mem_shutdown();
    vk_shutdown();
    return !ok || vk_validation_errors_total() != 0;
}
#endif

int probe_window(void) {
    vk_hdr_off();   // the checks read 8-bit swapchain pixels
    if (!menu_font_check()) return fail("the menu's font check takes a damaged font or refuses a good one");
    gfx_window_start();
    VkCtx *c = vk_ctx();
    if (!c) return fail("no Vulkan device");
    vk_present_capture(1);
    Source s = {0};
    if (!source_create(&s)) return fail("source image");

    int w = 0, h = 0;
    for (int i = 0; i < FRAMES; i++)
        if (present_and_check(&s, i == 0, i, &w, &h)) return fail("presented pixels differ");
    printf("probe-window: %d presents, readback %dx%d exact\n", FRAMES, w, h);

    // Focus: synthetic focus loss and gain, delivered synchronously on the window thread.
    unsigned m0 = gfx_window_focus_messages();
    wsys_probe_focus(0);
    int off = gfx_window_focused();
    wsys_probe_focus(1);
    int on = gfx_window_focused();
    unsigned m1 = gfx_window_focus_messages();
    if (off != 0 || on != 1 || m1 - m0 != 2) {
        printf("probe-window: focus off=%d on=%d messages=%u\n", off, on, m1 - m0);
        return fail("focus");
    }
    printf("probe-window: focus off/on pushed 2 messages (15)\n");

    // Cursor release: Esc releases, a client click recaptures, a title bar activation releases (where the window system
    // reports one). The probe window may not be the foreground window, so this checks the release flag, not the capture.
    wsys_probe_escape();
    int esc = input_cursor_released();
    wsys_probe_click(0);
    int click = input_cursor_released();
    wsys_probe_click(1);
    int client = input_cursor_released();
    int caption = wsys_probe_click(2) ? input_cursor_released() : 1;
    wsys_probe_focus(0);
    wsys_probe_focus(1);
    int back = input_cursor_released();
    if (menu_is_open()) menu_toggle();   // Esc opened the menu: the presents below compare the bare game image
    if (!esc || click || client || !caption || back) {
        printf("probe-window: released esc=%d click=%d client=%d caption=%d reactivated=%d\n", esc, click, client, caption, back);
        return fail("cursor release");
    }
    printf("probe-window: cursor released by Esc and title bar activation, recaptured by a click\n");

    // Resize: the client area changes, the swapchain follows, presenting still reads back exact.
    gfx_window_resize(1280, 720);
    int cw = 0, ch = 0;
    wsys_client_size(&cw, &ch);
    for (int i = 0; i < 10; i++)
        if (present_and_check(&s, 0, FRAMES + i, &w, &h)) return fail("presents after resize");
    if (w != cw || h != ch) {
        printf("probe-window: readback %dx%d, client area %dx%d\n", w, h, cw, ch);
        return fail("swapchain size after resize");
    }
    printf("probe-window: resized to %dx%d, presents still exact\n", w, h);
    if (!scaler_check(&s, w, h)) return fail("the present's scaler differs from its filter");
    vk_present_capture(0);

    // Vsync: count ticks between two tick edges about 5 s apart.
    static volatile int32_t ticks;
    gfx_vsync_bind_counter(&ticks);
    long a = ticks;
    while (ticks == a) plat_sleep_ms(1);
    uint64_t t0 = plat_now_ns();
    long n0 = ticks;
    plat_sleep_ms(5000);
    long b = ticks;
    while (ticks == b) plat_sleep_ms(1);
    uint64_t t1 = plat_now_ns();
    long n1 = ticks;
    double rate = (double)(n1 - n0) * 1e9 / (double)(t1 - t0);
    printf("probe-window: vsync %ld ticks in %.3f s = %.3f Hz\n", n1 - n0, (double)(t1 - t0) / 1e9, rate);
    if (rate < 60.0 * 0.995 || rate > 60.0 * 1.005) return fail("vsync rate");

    source_destroy(&s);
    vk_shutdown();
    long errors = vk_validation_errors_total();
    if (errors) {
        printf("probe-window: FAILED (%ld validation errors)\n", errors);
        return 1;
    }
    printf("probe-window: passed (%d frames, %ld validation errors, vsync %.1f Hz)\n", FRAMES, errors, rate);
    return 0;
}
