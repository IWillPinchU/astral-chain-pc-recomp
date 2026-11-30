// Frame generation (AC_FRAME_GENERATION = off, auto, 2x, 3x, 4x; astralchain.ini frame_generation, live once what it
// needs was set up at start): NVIDIA DLSS Frame Generation (NGX's NVSDK_NGX_Feature_FrameGeneration, one to three
// frames) or AMD FSR 3 frame generation (vk_ffxfg.c, one to three frames) makes frames between two of the game's, and
// the present thread shows them between the game's presents (the two methods: below).
//
// The inputs, per game frame (vk_backend.c present_image, on the replay thread, the frame's images still holding it):
// - the picture the game presents, with its HUD: its window texture (RGBA8);
// - the same picture without the HUD: the window texture copied when the game's last scene pass (SMAA's blend, which
//   vk_hdr.c finds: vk_hdr_draw) has drawn it and before the first HUD draw (vk_hdr_before_draw, vk_dlssg_capture);
//   NGX compares the two to tell the HUD from the scene, so the HUD is not moved along with the scene. The float scene
//   that pass reads is from before its blend: NGX took every edge the blend changed for HUD and held it still;
// - the scene depth and the motion vectors of the temporal upscaler (vk_dlaa.c vk_dlaa_fg_inputs: render pixels, the
//   camera's and the objects' own), the camera's matrices and the jitter. So frame generation needs a temporal
//   upscaler running (DLSS, FSR 3, FSR 4, in any mode): without one the frame has no motion vectors and is shown alone.
// NGX keeps the previous frame itself and makes the frames between it and this one, each in its own evaluation
// (MultiFrameIndex 1..MultiFrameCount), recorded by the present thread at the start of the command buffer of the blit
// that shows the first of them (gfx_present.c vk_present_pre_record): that submission comes before the next frame's
// work (vk_present_drain), so the depth, the motion vectors and the scene still hold this frame there. The same
// command buffer copies the window texture, so the game frame can be shown last, after the game drew into the window
// texture again. A full-screen movie (rt_movie_showing) is shown without generated frames: its picture does not move
// with the scene's motion vectors.
//
// Pacing (vk_backend.c present_main): the game frame due at its display time T is shown n/(n+1) of a frame period
// later, and the n generated frames before it at even steps from T on; a frame without generated frames (no motion
// vectors, a new history) is shown at the same delayed time, so the game's frames keep even intervals when frame
// generation starts and stops. The delay is what frame generation costs in latency: 8.3 ms at 60 fps with 2x, 12.5 ms
// with 4x. Under FIFO a fixed multiplier is capped at the pictures the display shows in a game frame (6x at 60 fps on
// 240 Hz: 4x; at least 2x): FIFO shows one per refresh, and more would queue up behind it.
//
// NGX also gets each game frame's number (DLSSG.BackbufferFrameID; a gap is a new history here too) and a buffer it
// marks when it sees a scene change between the two frames (DLSSG.OutputDisableInterpolation): the generated frames of
// such a set are replaced by the game's frame on the GPU (shaders/dlssg_hold.comp), and the log counts them. A set NGX
// refuses shows the game's frame alone, and a second in a row remakes its feature; five in a row, or three failed
// creations, turn frame generation off for the run.
//
// With HDR output (an HDR10 swapchain): the present shows the window texture's PQ encode (vk_hdr.c vk_hdr_encode: the
// scene's pixels from the float scene, highlights and all, the HUD's at the HUD's white). NGX gets that encode instead
// of the 8-bit pictures: the window texture and the HUD-less picture are copied into images of ours and each encoded
// with the frame's scene (vk_hdr_encode_fg) into an A2B10G10R10 image of PQ code values, what the present would show of
// it. The HUD-less one's pixels are all scene, so the two differ only under the HUD, as in SDR. NGX is told the
// pictures are HDR (DLSSG.ColorBuffersHDR) and writes its frames in the same format, and the present sends them and the
// game's frame to the swapchain without encoding them again (vk_dlssg_encoded).
//
// Two methods make the frames between (frame_generation_method = auto, dlss, fsr3): NVIDIA DLSS Frame Generation
// through NGX (vk_dlaa.c vk_ngx_fg_*: one to five frames, RTX 40 or newer), or AMD FSR 3.1.4 frame generation, AMD's
// optical flow and frame interpolation passes run by our own host (vk_ffxfg.c: one to three frames, up to 4x, on any
// GPU with the subgroup operations and formats it needs). Automatic takes DLSS where NGX offers it and FSR 3
// elsewhere; a method that fails turns off for the run, and automatic then goes on with the other. Everything around
// them is shared: the inputs, the HUD-less picture, the HDR10 encode before them, the pacing, the overlay. FSR 3 makes
// its own scene change detection (its optical flow), so the scene change hold below is NGX's alone.
//
// Every change of what frame generation does is logged once (vk_dlssg_begin, log_state): the setting and the method in
// use, running and at which multiplier, or why not (off, not offered here, a full-screen movie, no temporal upscaler
// this frame, no HUD-less picture, the display's refresh holding no frame between, a format), and the method falling
// back after a failure.
//
// Not here, tried in the contribution this comes from and left for later: NGX's UI recomposition (DLSSG.UIAlpha, the
// HUD's coverage made by changing the HUD draws' alpha blend), which keeps the scene moving under the see-through
// dialogue box, still to be checked against the rest of the game's UI.
#include "vk_dlssg.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "dlssg_hold_spv.h"
#include "gfx.h"
#include "host.h"
#include "vk_dlaa.h"
#include "vk_ffxfg.h"
#include "platform/platform.h"

#define MAX_GEN 5   // generated frames per game frame: NGX's MultiFrameCountMax on the RTX 50 series
_Static_assert(MAX_GEN <= FFXFG_MAX_GEN, "FFXFG_MAX_GEN");
#define HDR_FMT VK_FORMAT_A2B10G10R10_UNORM_PACK32   // the pictures with an HDR10 swapchain: PQ code values
#define HINTS 8     // NGX's "do not show" buffers, a ring: one is read back HINTS - 1 sets after it was written, when
                    // its blit (8 in flight at most, gfx_present.c) has long finished
#define EVAL_FAILS_OFF 5     // sets in a row NGX refused: off for the run (every second one remakes the feature)
#define CREATE_FAILS_OFF 3   // failed feature creations in a row: off for the run

typedef struct { VkImage img; VmaAllocation mem; VkImageView view; } Img;

enum { M_NONE, M_DLSS, M_FSR };   // the method making the frames between
static const char *const METHOD_NAME[] = {"none", "NVIDIA DLSS Frame Generation", "AMD FSR 3 frame generation"};

static struct {
    // replay thread
    int last_on;              // the previous frame had what frame generation needs
    // present thread
    void *feat;               // NGX's feature, for:
    uint32_t w, h, rw, rh;    // the picture's size and the scene's
    VkFormat fmt;             // the pictures NGX reads and writes: the window texture's, HDR_FMT with HDR output
    VkFormat wfmt;            // the window texture's
    int hdr;                  // this job's swapchain is HDR10: the pictures are encoded before NGX (vk_hdr_encode_fg)
    VkFormat img_fmt, img_wfmt;   // the formats the images below were made in
    Img gen[MAX_GEN], hud, real;
    Img sdr, hud8;            // HDR output: the window texture and the HUD-less picture in its format (encode input)
    int fmt_ok;               // -1 not checked, else for ok_wfmt and ok_hdr
    VkFormat ok_wfmt;
    int ok_hdr;
    int armed, made, n, sub_k; // this job: the hook is set, generated frames made, asked for, next subframe index
    int evaluated;            // this job: NGX evaluated the frame (its history now ends with it)
    int prev_shown;           // the previous job showed frame generation's frames: its history follows on
    uint64_t last_id;         // the game frame NGX last evaluated (VkFgFrame.frame_id): a gap starts a new history
    int eval_fails, create_fails;   // in a row (EVAL_FAILS_OFF, CREATE_FAILS_OFF)
    int drop_feat;            // a set was refused: the feature is remade at the next job, once its blit is done
    int capped;               // the multiplier last capped to under FIFO (logged on a change), 0 none
    int auto_m, fit_m;        // hysteresis state for auto multiplier and FIFO fit clamp
    int meth;                 // this job's method (M_*)
    int img_meth;             // the method the images and the feature were made for
    int state, state_n, state_meth;   // what frame generation did at the last job (log_state), for logging a change
    unsigned state_logs;      // state changes logged so far
    struct { VkBuffer buf; VmaAllocation mem; void *map; int pending; } hint[HINTS];
    uint64_t sets, held;      // sets evaluated, and of those read back, the ones NGX said not to show (logged)
    VkFgFrame fr;             // this job's inputs
    VkImage win;              // and its window texture, of pw x ph
    uint32_t pw, ph;
    uint64_t period_ns;       // this job's frame period (FSR 3's time step)
    // any thread
    volatile int32_t failed[3];   // per method: off for the run (image creation, the method failing again and again)
    volatile int32_t shown;   // the multiplier last shown, 0 none
    uint64_t shown_ns;        // when (plat_now_ns)
    volatile int32_t pace_reflex_input;  // the host paces input during 60 FPS gameplay with 2x FSR in FIFO
    volatile int32_t fifo_want_m;   // requested FG multiplier (2..max) while active, 0 when off/paused
    uint64_t fifo_period_ns;        // active FIFO VRR base period in ns (0 when inactive)
    int fifo_cap_logged_m;          // game thread: last VRR cap logged
    uint64_t fifo_cap_logged_ns;
} G = {.fmt_ok = -1};

// The settings, read on every draw of the scene pass and every blit, so kept with the settings' version (cfg_version)
// they were read at: bits 8 and up the version, bit 7 set once read, the value below. A change is logged.
static int cached(uint64_t *cache, const char *key, int (*parse)(const char *)) {
    uint64_t c = __atomic_load_n(cache, __ATOMIC_RELAXED);
    unsigned ver = cfg_version();
    if ((c & 0x80) && (unsigned)(c >> 8) == ver) return (int)(c & 0x7f);
    const char *v = cfg_value(key);
    int m = parse(v);
    if (!(c & 0x80) || (int)(c & 0x7f) != m) rt_log("dlssg: setting %s = %s", key + 3, v);
    __atomic_store_n(cache, (uint64_t)ver << 8 | 0x80 | (unsigned)m, __ATOMIC_RELAXED);
    return m;
}

static int parse_setting(const char *v) {   // 0 off, 1 auto, else the multiplier (2..6)
    if (!strcmp(v, "auto")) return 1;
    return v[0] >= '2' && v[0] <= '6' && v[1] == 'x' && !v[2] ? v[0] - '0' : 0;
}
static int parse_method(const char *v) { return !strcmp(v, "dlss") ? M_DLSS : !strcmp(v, "fsr3") ? M_FSR : M_NONE; }

static int setting(void) {
    static uint64_t cache;
    return cached(&cache, "AC_FRAME_GENERATION", parse_setting);
}
static int method_setting(void) {   // the method asked for, M_NONE: automatic
    static uint64_t cache;
    return cached(&cache, "AC_FRAME_GENERATION_METHOD", parse_method);
}

static int method_ok(int m) {
    unsigned max;
    if (plat_cas32(&G.failed[m], 0, 0)) return 0;
    if (m == M_DLSS) return vk_ngx_fg_caps(&max) && max;
    return m == M_FSR && vk_ffxfg_supported() && !vk_ffxfg_failed();
}

// The method frame generation uses now: the one asked for where it can run, automatic DLSS before FSR 3
static int method(void) {
    int want = method_setting();
    if (want) return method_ok(want) ? want : M_NONE;
    return method_ok(M_DLSS) ? M_DLSS : method_ok(M_FSR) ? M_FSR : M_NONE;
}

static int max_of(int m) {
    unsigned max = 0;
    if (m == M_FSR) return 4;   // FSR 3.1.4 generates up to three frames between two (4x)
    if (m != M_DLSS || !vk_ngx_fg_caps(&max) || !max) return 0;
    return max >= MAX_GEN ? MAX_GEN + 1 : (int)max + 1;
}

int vk_dlssg_max_multiplier(void) { return max_of(method()); }

int vk_dlssg_method_offered(int m) { return m >= M_DLSS && m <= M_FSR && method_ok(m); }
int vk_dlssg_method_in_use(void) { return method(); }

void vk_dlssg_init(void) {
    int s = setting();
    if (!s) return;
#ifdef _WIN32
    const char *model = "nvngx_dlssg.dll 310.4.0 or newer next to astralchain.exe";
#else
    const char *model = "libnvidia-ngx-dlssg.so.<version> next to astralchain";
#endif
    int dlss = max_of(M_DLSS), fsr = vk_ffxfg_supported(), m = method();
    rt_log("dlssg: frame generation %s, method %s; here NVIDIA DLSS Frame Generation %s%s%s, AMD FSR 3 frame generation "
           "%s; %s%s", cfg_value("AC_FRAME_GENERATION"), cfg_value("AC_FRAME_GENERATION_METHOD"),
           dlss ? "up to " : "not offered (an NVIDIA RTX 40 or newer GPU, a recent driver and ",
           dlss ? (dlss == 2 ? "2x" : dlss == 3 ? "3x" : dlss == 4 ? "4x" : dlss == 5 ? "5x" : "6x") : model,
           dlss ? "" : ")", fsr ? "up to 4x" : "not offered (vk_ffxfg.c logged why)",
           m ? "using " : "frame generation off: no method runs here", m ? METHOD_NAME[m] : "");
    if (!m) vk_lowlat_fg_unavailable();
    rt_log("dlssg: it needs a temporal upscaler running (upscaling)");
}

int vk_dlssg_set_at_start(void) {
    static int on = -1;
    if (on < 0) on = setting() != 0;
    return on;
}

int vk_dlssg_scene_wanted(void) { return setting() && method(); }

void vk_dlssg_collect(VkFgFrame *f) {
    f->on = 0;
    if (!setting()) {
        f->why = FG_WHY_OFF;
        G.last_on = 0;
        return;
    }
    if (!method()) {
        f->why = FG_WHY_NO_METHOD;
        G.last_on = 0;
        return;
    }
    if (!vk_lowlat_fg_ok()) {   // set after the start: NVIDIA Reflex and frame generation's present queue are not up
        f->why = FG_WHY_RESTART;
        G.last_on = 0;
        return;
    }
    f->why = rt_movie_showing() ? FG_WHY_MOVIE
             : !f->depth || !f->mv || !f->rw || !f->rh ? FG_WHY_NO_UPSCALER
             : !f->hudless || !f->hw || !f->hh ? FG_WHY_NO_HUDLESS
                                               : FG_WHY_RUNS;
    f->on = f->why == FG_WHY_RUNS;
    if (f->on && !G.last_on) f->reset = 1;   // after frames without it: the history NGX holds is from another moment
    G.last_on = f->on;
}

// ---------------------------------------------------------------- the present thread

static int has_features(VkFormat f, VkFormatFeatureFlags need) {
    VkFormatProperties fp;
    vkGetPhysicalDeviceFormatProperties(vk_ctx()->phys, f, &fp);
    return (fp.optimalTilingFeatures & need) == need;
}

// The window texture's format wf, and with HDR output the HDR10 pictures', usable for frame generation's images.
static int format_ok(VkFormat wf, int hdr) {
    if (wf != VK_FORMAT_R8G8B8A8_UNORM && wf != VK_FORMAT_B8G8R8A8_UNORM) return 0;
    if (G.fmt_ok < 0 || G.ok_wfmt != wf || G.ok_hdr != hdr) {
        VkFormatFeatureFlags need = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                                    VK_FORMAT_FEATURE_BLIT_DST_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        G.ok_wfmt = wf, G.ok_hdr = hdr;
        G.fmt_ok = has_features(wf, need);
        if (!G.fmt_ok) rt_log("dlssg: the window texture's format %d cannot be a storage image here: off", (int)wf);
        else if (hdr && !(G.fmt_ok = has_features(HDR_FMT, need | VK_FORMAT_FEATURE_BLIT_SRC_BIT)))
            rt_log("dlssg: HDR10 pictures (format %d) cannot be storage images here: off with HDR output",
                   (int)HDR_FMT);
    }
    return G.fmt_ok;
}

static void img_free(Img *i) {
    const VkCtx *c = vk_ctx();
    if (i->view) vkDestroyImageView(c->device, i->view, NULL);
    if (i->img) vmaDestroyImage(c->vma, i->img, i->mem);
    memset(i, 0, sizeof *i);
}

static int img_make(VkCommandBuffer cb, Img *i, uint32_t w, uint32_t h, VkFormat f) {
    const VkCtx *c = vk_ctx();
    VkImageCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = f,
                            .extent = {w, h, 1}, .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
                            .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (vmaCreateImage(c->vma, &ii, &ai, &i->img, &i->mem, NULL) != VK_SUCCESS) return i->img = VK_NULL_HANDLE, 0;
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = i->img,
                                .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = f,
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (vkCreateImageView(c->device, &vi, NULL, &i->view) != VK_SUCCESS) {
        img_free(i);
        return 0;
    }
    VkImageMemoryBarrier2 b = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                               .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
                               .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                               .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                               .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                               .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                               .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = i->img,
                               .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1,
                           .pImageMemoryBarriers = &b};
    vkCmdPipelineBarrier2(cb, &di);
    return 1;
}

static void barrier(VkCommandBuffer cb) {
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                           .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
                           .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &di);
}

// ---------------------------------------------------------------- the HUD-less picture (the replay thread)
// The window texture as the game's last scene pass left it, before the first HUD draw (vk_hdr.c vk_hdr_before_draw):
// the scene exactly as the picture shows it, anti-aliased, without the HUD. The float scene that pass read is from
// before its SMAA blend; NGX took every edge the blend changed for HUD and held it still (a fence smeared at any
// multiplier). The copy is read by the present of the same frame, which is queued before the next frame's work, as the
// float scene was.
static struct {
    VkImage img;
    VmaAllocation mem;
    uint32_t w, h;
    VkFormat fmt;
} CAP;

int vk_dlssg_capture(VkCommandBuffer cb, VkImage win, VkFormat fmt, uint32_t w, uint32_t h) {
    const VkCtx *c = vk_ctx();
    if (CAP.img && (CAP.w != w || CAP.h != h || CAP.fmt != fmt)) {   // a new game resolution: rare
        vk_queue_lock();
        vkDeviceWaitIdle(c->device);
        vk_queue_unlock();
        vmaDestroyImage(c->vma, CAP.img, CAP.mem);
        CAP.img = VK_NULL_HANDLE;
    }
    if (!CAP.img) {
        VkImageCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
                                .format = fmt, .extent = {w, h, 1}, .mipLevels = 1, .arrayLayers = 1,
                                .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                                .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                         VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
        if (vmaCreateImage(c->vma, &ii, &ai, &CAP.img, &CAP.mem, NULL) != VK_SUCCESS) {
            CAP.img = VK_NULL_HANDLE;
            static int logged;
            if (!logged)
                logged = 1, rt_log("dlssg: the HUD-less picture's image could not be made: the float scene instead");
            return 0;
        }
        CAP.w = w, CAP.h = h, CAP.fmt = fmt;
        VkImageMemoryBarrier2 b = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                                   .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                   .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                                   .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                                   .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                   .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = CAP.img,
                                   .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1,
                               .pImageMemoryBarriers = &b};
        vkCmdPipelineBarrier2(cb, &di);
        rt_log("dlssg: the HUD-less picture is the window texture before the HUD (%ux%u, format %d)", w, h, (int)fmt);
    }
    barrier(cb);   // the scene pass's writes, and the present before still reading last frame's copy
    VkImageCopy cp = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .extent = {w, h, 1}};
    vkCmdCopyImage(cb, win, VK_IMAGE_LAYOUT_GENERAL, CAP.img, VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
    barrier(cb);   // before the HUD draws write the window texture again
    return 1;
}

VkImage vk_dlssg_capture_image(void) { return CAP.img; }

static void capture_free(void) {
    if (CAP.img) vmaDestroyImage(vk_ctx()->vma, CAP.img, CAP.mem);
    memset(&CAP, 0, sizeof CAP);
}

// Everything goes: the GPU may still read the images and NGX's feature (a resize, the release), so the device is
// waited for first. Rare: a change of the game resolution or the scene's size.
static void free_all(int wait) {
    if (wait && (G.feat || G.real.img)) {
        vk_queue_lock();   // vkDeviceWaitIdle needs every queue externally synchronised
        vkDeviceWaitIdle(vk_ctx()->device);
        vk_queue_unlock();
    }
    if (G.feat) vk_ngx_fg_release(G.feat);
    G.feat = NULL;
    vk_ffxfg_release();
    for (int i = 0; i < MAX_GEN; i++) img_free(&G.gen[i]);
    img_free(&G.hud), img_free(&G.real), img_free(&G.sdr), img_free(&G.hud8);
    G.w = G.h = G.rw = G.rh = 0;
}

// This job's method fails for the rest of the run; automatic goes on with the other one where it runs here
static void fail(const char *what) {
    plat_xchg32(&G.failed[G.meth], 1);
    int next = method();
    rt_log("dlssg: %s failed: %s off for this run%s%s", what, METHOD_NAME[G.meth],
           next ? "; frame generation goes on with " : "", next ? METHOD_NAME[next] : "");
}

// NGX's "do not show this set" byte (DLSSG.OutputDisableInterpolation): a small host-visible buffer per set, from a
// ring. The set's own frames hear of it on the GPU (shaders/dlssg_hold.comp); the CPU reads it HINTS - 1 sets later,
// only for the log.
static VkBuffer hint_take(VkCommandBuffer cb) {
    const VkCtx *c = vk_ctx();
    unsigned i = (unsigned)(G.sets % HINTS), old = (unsigned)((G.sets + 1) % HINTS);
    if (G.hint[old].pending) {
        vmaInvalidateAllocation(c->vma, G.hint[old].mem, 0, VK_WHOLE_SIZE);
        G.held += ((const uint8_t *)G.hint[old].map)[0] != 0;
        G.hint[old].pending = 0;
    }
    if (G.sets && G.sets % 600 == 0) {
        if (G.held)
            rt_log("dlssg: NGX asked not to show %llu of the last 600 sets (a scene change): the game's frame went out "
                   "in their place", (unsigned long long)G.held);
        G.held = 0;
    }
    if (!G.hint[i].buf) {
        VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = 16,
                                 .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO,
                                      .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
                                               VMA_ALLOCATION_CREATE_MAPPED_BIT};
        VmaAllocationInfo info;
        if (vmaCreateBuffer(c->vma, &bi, &ai, &G.hint[i].buf, &G.hint[i].mem, &info) != VK_SUCCESS)
            return G.hint[i].buf = VK_NULL_HANDLE;
        G.hint[i].map = info.pMappedData;
    }
    vkCmdFillBuffer(cb, G.hint[i].buf, 0, 16, 0);
    G.hint[i].pending = 1;
    return G.hint[i].buf;
}

static void hints_free(void) {
    for (int i = 0; i < HINTS; i++)
        if (G.hint[i].buf) vmaDestroyBuffer(vk_ctx()->vma, G.hint[i].buf, G.hint[i].mem);
    memset(G.hint, 0, sizeof G.hint);
}

// Waits for the device, then lets NGX's feature go (a refused set's, which the GPU may still be running)
static void feat_drop(void) {
    vk_queue_lock();
    vkDeviceWaitIdle(vk_ctx()->device);
    vk_queue_unlock();
    if (G.feat) vk_ngx_fg_release(G.feat);
    G.feat = NULL;
    G.drop_feat = 0;
}

// The images and the feature for this job's sizes, made in cb when missing. 1: ready; *fresh: a new feature (its
// history starts with this frame).
static int ensure(VkCommandBuffer cb, int *fresh) {
    const VkFgFrame *f = &G.fr;
    *fresh = 0;
    // another size, HDR output turned on or off (the pictures' format, and NGX's feature made for it), another method
    if (G.real.img && (G.w != G.pw || G.h != G.ph || G.rw != f->rw || G.rh != f->rh || G.img_fmt != G.fmt ||
                       G.img_wfmt != G.wfmt || G.img_meth != G.meth))
        free_all(1);
    if (!G.real.img) {
        G.w = G.pw, G.h = G.ph, G.rw = f->rw, G.rh = f->rh, G.img_fmt = G.fmt, G.img_wfmt = G.wfmt, G.img_meth = G.meth;
        *fresh = 1;
        if (!img_make(cb, &G.real, G.w, G.h, G.fmt) || !img_make(cb, &G.hud, G.w, G.h, G.fmt)) {
            free_all(0);
            fail("image creation");
            return 0;
        }
    }
    if (G.hdr && !G.sdr.img &&
        (!img_make(cb, &G.sdr, G.w, G.h, G.wfmt) || !img_make(cb, &G.hud8, G.w, G.h, G.wfmt))) {
        free_all(0);
        fail("image creation");
        return 0;
    }
    for (int i = 0; i < G.n; i++)
        if (!G.gen[i].img && !img_make(cb, &G.gen[i], G.w, G.h, G.fmt)) {
            free_all(0);
            fail("image creation");
            return 0;
        }
    if (G.meth != M_DLSS) {   // FSR 3: vk_ffxfg.c makes its own images at its first evaluation
        barrier(cb);
        return 1;
    }
    if (G.drop_feat) feat_drop();
    if (!G.feat) {
        barrier(cb);   // the new images' layouts before NGX records anything
        if (!vk_ngx_fg_create(cb, G.w, G.h, G.fmt, G.rw, G.rh, &G.feat)) {
            G.feat = NULL;
            if (++G.create_fails >= CREATE_FAILS_OFF) fail("NGX's feature creation, three times in a row,");
            return 0;   // tried again at the next frame
        }
        G.create_fails = 0;
        *fresh = 1;
    }
    return 1;
}

// ---------------------------------------------------------------- the scene change hold
// A set NGX said not to show (its byte in hint): the game's frame goes into each generated frame on the GPU
// (shaders/dlssg_hold.comp), a compute pass with push descriptors.
static struct {
    int tried, ok;
    PFN_vkCmdPushDescriptorSetKHR push;
    VkSampler nearest;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkPipeline pipe;
} HP;

static int hold_init(void) {
    if (HP.tried) return HP.ok;
    HP.tried = 1;
    const VkCtx *c = vk_ctx();
    HP.push = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(c->device, "vkCmdPushDescriptorSetKHR");
    VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_NEAREST,
                              .minFilter = VK_FILTER_NEAREST, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                              .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxLod = 0};
    VkDescriptorSetLayoutBinding b[3] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}};
    VkDescriptorSetLayoutCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                           .bindingCount = 3, .pBindings = b};
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 8};
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                   .codeSize = sizeof dlssg_hold_spv, .pCode = dlssg_hold_spv};
    VkShaderModule m = VK_NULL_HANDLE;
    VkResult r = VK_ERROR_INITIALIZATION_FAILED;
    if (HP.push && vkCreateSampler(c->device, &si, NULL, &HP.nearest) == VK_SUCCESS &&
        vkCreateDescriptorSetLayout(c->device, &dci, NULL, &HP.dsl) == VK_SUCCESS) {
        VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                         .pSetLayouts = &HP.dsl, .pushConstantRangeCount = 1,
                                         .pPushConstantRanges = &pr};
        if (vkCreatePipelineLayout(c->device, &li, NULL, &HP.layout) == VK_SUCCESS &&
            vkCreateShaderModule(c->device, &mi, NULL, &m) == VK_SUCCESS) {
            VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                              .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                        .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m,
                                                        .pName = "main"},
                                              .layout = HP.layout};
            r = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci, NULL, &HP.pipe);
            vkDestroyShaderModule(c->device, m, NULL);
        }
    }
    HP.ok = r == VK_SUCCESS;
    if (!HP.ok) rt_log("dlssg: the scene change hold pass could not be created: NGX's scene changes are shown");
    return HP.ok;
}

static void hold_release(void) {
    const VkCtx *c = vk_ctx();
    if (HP.pipe) vkDestroyPipeline(c->device, HP.pipe, NULL);
    if (HP.layout) vkDestroyPipelineLayout(c->device, HP.layout, NULL);
    if (HP.dsl) vkDestroyDescriptorSetLayout(c->device, HP.dsl, NULL);
    if (HP.nearest) vkDestroySampler(c->device, HP.nearest, NULL);
    memset(&HP, 0, sizeof HP);
}

static void hold(VkCommandBuffer cb, VkBuffer hint) {
    if (!hold_init()) return;
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, HP.pipe);
    int32_t pc[2] = {(int32_t)G.w, (int32_t)G.h};
    vkCmdPushConstants(cb, HP.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
    for (int k = 0; k < G.n; k++) {
        VkDescriptorImageInfo ri = {HP.nearest, G.real.view, VK_IMAGE_LAYOUT_GENERAL},
                              oi = {VK_NULL_HANDLE, G.gen[k].view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorBufferInfo bi = {hint, 0, 16};
        VkWriteDescriptorSet wr[3] = {
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
             .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ri},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &oi},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi}};
        rec_push(HP.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, HP.layout, 0, 3, wr);
        vkCmdDispatch(cb, (G.w + 7) / 8, (G.h + 7) / 8, 1);
    }
    barrier(cb);
}

// vk_present_pre_record's hook: at the start of the blit's command buffer, before anything reads src. Returns the
// image the blit shows: the first generated frame, or src when none was made.
static VkImage record(VkCommandBuffer cb, VkImage src, unsigned slot, VkFormat *fmt) {
    if (!G.armed || src != G.win) return src;
    G.armed = 0;
    int fresh = 0;
    if (!ensure(cb, &fresh)) return src;
    const VkFgFrame *f = &G.fr;
    barrier(cb);   // the game's writes to the window texture, its scene, depth and motion vectors
    // the HUD-less scene in the window texture's format and size (a blit converts the float and scales a smaller scene
    // of the picture's shape), and the picture itself, kept for its own present after the generated ones. With HDR
    // output both go into 8-bit images of ours first and are encoded from there, with the frame's scene, into the HDR10
    // pictures NGX reads (vk_hdr.c vk_hdr_encode_fg: what the present would show of each).
    VkImageCopy cp = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .extent = {G.w, G.h, 1}};
    vkCmdCopyImage(cb, src, VK_IMAGE_LAYOUT_GENERAL, G.hdr ? G.sdr.img : G.real.img, VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
    barrier(cb);
    VkImageBlit b = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                     .srcOffsets = {{0, 0, 0}, {(int32_t)f->hw, (int32_t)f->hh, 1}},
                     .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                     .dstOffsets = {{0, 0, 0}, {(int32_t)G.w, (int32_t)G.h, 1}}};
    vkCmdBlitImage(cb, f->hudless, VK_IMAGE_LAYOUT_GENERAL, G.hdr ? G.hud8.img : G.hud.img, VK_IMAGE_LAYOUT_GENERAL, 1,
                   &b, VK_FILTER_LINEAR);
    barrier(cb);
    if (G.hdr) {
        VkImageView in[2] = {G.sdr.view, G.hud8.view}, out[2] = {G.real.view, G.hud.view};
        if (!vk_hdr_encode_fg(cb, slot, in, out, 2, G.wfmt, G.w, G.h)) return src;   // the present's encode fails too
        barrier(cb);
    }
    int reset = f->reset || fresh || !G.prev_shown || f->frame_id != G.last_id + 1;
    if (G.meth == M_FSR) {   // AMD FSR 3: Blit 1 runs optical flow and subframe 1; subframes 2..n run in Blits 2..n
        FfxFgEval e = {.back = G.real.img, .back_view = G.real.view, .hudless = G.hud.img, .hudless_view = G.hud.view,
                       .out = G.gen[0].img, .out_view = G.gen[0].view,
                       .count = (uint32_t)G.n, .format = G.fmt, .w = G.w, .h = G.h,
                       .depth = f->depth_view, .mv = f->mv_view, .rw = f->rw, .rh = f->rh,
                       .jitter = {f->jitter[0], f->jitter[1]}, .near_z = f->near_z, .far_z = f->far_z,
                       .fov_y = f->fov_y, .dt_ms = (float)G.period_ns / 1e6f, .reset = reset, .frame_id = f->frame_id,
                       .pq = G.hdr, .peak_nits = (float)cfg_double("AC_HDR_PEAK_NITS")};
        if (!vk_ffxfg_evaluate(cb, &e)) {
            fail("AMD FSR 3 frame generation");
            return src;
        }
        G.last_id = f->frame_id;
        G.sets++;
        G.evaluated = 1;
        *fmt = G.fmt;
        if (reset) return G.real.img;
        G.made = G.n;
        return G.gen[0].img;
    }
    VkBuffer hint = hint_take(cb);
    if (hint) barrier(cb);   // its fill before NGX writes it
    for (int k = 1; k <= G.n; k++) {
        VkFgEval e = {.back = G.real.img, .back_view = G.real.view, .hudless = G.hud.img, .hudless_view = G.hud.view,
                      .out = G.gen[k - 1].img, .out_view = G.gen[k - 1].view, .format = G.fmt, .w = G.w, .h = G.h,
                      .f = f, .count = (uint32_t)G.n, .index = (uint32_t)k, .reset = reset && k == 1,
                      .hdr = G.hdr, .no_interp = hint, .no_interp_bytes = 16};
        int r = vk_ngx_fg_evaluate(cb, G.feat, &e);
        if (!r || ((unsigned)r & 0xFFF00000u) == 0xBAD00000u) {   // NVSDK_NGX_Result: 1 success, 0xBAD0xxxx failures
            // The set is not shown and the next one starts a new history. The feature is kept for one more try, since
            // NGX sets a refused feature up again itself ("Re-initializing DLSS-FG from recoverable error state",
            // AC_NGX_LOG=1); a second refusal in a row remakes it (feat_drop, at the next job, which waits for the
            // device), and only a run of refused sets turns frame generation off.
            static int logged;
            if (logged++ < 8)
                rt_log("dlssg: NGX refused frame %d of %d (%08x): the game's frame alone", k, G.n, (unsigned)r);
            if (k > 1) barrier(cb);   // the frames NGX did write, before the blit reads src
            if (++G.eval_fails >= EVAL_FAILS_OFF) fail("NGX's evaluation, five sets in a row,");
            else if (G.eval_fails % 2 == 0) G.drop_feat = 1;
            return src;
        }
    }
    barrier(cb);
    if (hint) {   // NGX's byte, for the CPU's read HINTS - 1 sets later (after the blit's fence)
        VkMemoryBarrier2 hb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                               .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                               .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
                               .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
                               .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT};
        VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1,
                               .pMemoryBarriers = &hb};
        vkCmdPipelineBarrier2(cb, &di);
    }
    G.eval_fails = 0;
    G.last_id = f->frame_id;
    G.sets++;
    G.evaluated = 1;
    if (hint && !reset) hold(cb, hint);
    *fmt = G.fmt;
    // a new history gives no frame between the last one and this: only the game's frame is shown, at its delayed time
    if (reset) return G.real.img;
    G.made = G.n;
    return G.gen[0].img;
}

// What frame generation does at this job, logged when it changes (at most STATE_LOGS lines a run)
#define STATE_LOGS 500u
static void log_state(int why, int n, int meth, const char *detail) {
    if (why == G.state && n == G.state_n && meth == G.state_meth) return;
    G.state = why, G.state_n = n, G.state_meth = meth;
    if (G.state_logs >= STATE_LOGS) return;
    if (++G.state_logs == STATE_LOGS) {
        rt_log("dlssg: %u state changes logged: the next ones are not", STATE_LOGS);
        return;
    }
    static const char *const WHY[] = {
        [FG_WHY_RUNS] = "runs", [FG_WHY_OFF] = "off (the setting)",
        [FG_WHY_NO_METHOD] = "off: no method runs here (frame_generation_method, or a method that failed)",
        [FG_WHY_RESTART] = "waits for a restart (switched on after the start: NVIDIA Reflex and its present queue)",
        [FG_WHY_MOVIE] = "paused: a full-screen movie plays",
        [FG_WHY_NO_UPSCALER] = "paused: no temporal upscaler resolved this frame (upscaling off, a 2D screen, a load)",
        [FG_WHY_NO_HUDLESS] = "paused: no HUD-less picture this frame",
        [FG_WHY_FORMAT] = "off: the pictures' format cannot be a storage image here",
        [FG_WHY_NO_ROOM] = "paused: the display shows no frame between at this frame rate",
        [FG_WHY_REPEAT] = "paused: the game gave no new frame (its last one is shown again: the menu, a pause)",
    };
    if (why == FG_WHY_RUNS) rt_log("dlssg: frame generation runs, %dx, %s%s", n + 1, METHOD_NAME[meth], detail);
    else rt_log("dlssg: frame generation %s%s", WHY[why], detail);
}

static VkImage record_subframe(VkCommandBuffer cb, VkImage src, unsigned slot, VkFormat *fmt) {
    (void)slot;
    int k = G.sub_k;
    G.sub_k = 0;
    if (G.meth != M_FSR || k < 2 || k > G.n) return src;
    if (!vk_ffxfg_subframe(cb, (uint32_t)k, G.gen[k - 1].img, G.gen[k - 1].view)) {
        fail("AMD FSR 3 frame generation");
        *fmt = G.fmt;
        return G.real.img;
    }
    *fmt = G.fmt;
    return G.gen[k - 1].img;
}

void vk_dlssg_prepare_subframe(int k) {
    if (G.meth == M_FSR && k >= 2 && k <= G.n) {
        G.sub_k = k;
        vk_present_pre_record(record_subframe);
    } else {
        G.sub_k = 0;
        vk_present_pre_record(NULL);
    }
}

// VRR effective ceiling with ~1.1 ms scanout-jitter margin so FIFO FG stays clear of max-refresh V-Sync bounces
// (60 -> 56.3, 120 -> 106.0, 144 -> 124.3, 165 -> 139.6, 240 -> 190.0 Hz).
static double vrr_eff_hz(double hz) {
    if (hz <= 0.0) return 0.0;
    double eff = 1000.0 / (1000.0 / hz + 1.1);
    return eff > hz * 0.5 ? eff : hz * 0.5;
}

// Largest multiplier m >= 1 fitting in slots, with hysteresis (up at k - 0.03, down at k - 0.10) so fractional
// rates (119.88/60 = 1.998 -> 2x) hold steady while 165/60 = 2.75 never chatters up to 3x.
static int fit_with_hysteresis(double slots, int prev) {
    int up = (int)(slots + 0.03);
    if (up < 1) up = 1;
    if (prev < 1) return up;
    if (up > prev) return up;
    int down = (int)(slots + 0.10);
    if (down < 1) down = 1;
    return down < prev ? down : prev;
}

// Whether the FIFO VRR cap can pace gameplay for multiplier m without dropping below the base FPS floor.
static int fifo_vrr_can_cap(int m, double hz, double limit_hz) {
    if (m < 2 || hz <= 0.0) return 0;
    double floor_fps = (limit_hz > 0.0 && limit_hz < 40.0) ? 28.0 : 30.0;
    return vrr_eff_hz(hz) / (double)m >= floor_fps;
}

int vk_dlssg_begin(const VkFgFrame *f, VkImage win, VkFormat fmt, uint32_t w, uint32_t h, uint64_t period_ns) {
    G.armed = 0, G.made = 0, G.evaluated = 0, G.sub_k = 0;
    G.meth = f->on ? method() : M_NONE;
    int s = G.meth ? setting() : 0;
    int max = s ? max_of(G.meth) : 0, hdr = vk_hdr_active();
    if (!s || !max || !format_ok(fmt, hdr)) {
        G.prev_shown = 0, G.auto_m = 0, G.fit_m = 0, G.capped = 0;
        plat_xchg32(&G.pace_reflex_input, 0);
        plat_xchg32(&G.fifo_want_m, 0);
        vk_present_pre_record(NULL);
        log_state(!f->on ? f->why : !s ? FG_WHY_OFF : !max ? FG_WHY_NO_METHOD : FG_WHY_FORMAT, 0, 0, "");
        return 0;
    }
    int m = s;
    double hz = gfx_window_refresh_hz(), limit_hz = frame_step_limit_hz();
    double slots = hz > 0.0 ? hz * (double)period_ns / 1e9 : 0.0;
    int fifo = !strcmp(gfx_window_present_mode(), "fifo");
    if (s == 1) {   // auto: largest multiplier cleanly inside refresh at the configured frame rate
        double eff_limit = (limit_hz > 0.0 && limit_hz < 1000.0 && !(limit_hz > 60.0 && frame_step_in_cutscene()))
                               ? limit_hz : 0.0;
        double auto_slots = hz > 0.0 ? (eff_limit > 0.0 ? hz / eff_limit : slots) : 0.0;
        m = auto_slots > 0.0 ? fit_with_hysteresis(auto_slots, G.auto_m) : 2;
        G.auto_m = m;
    } else {
        G.auto_m = 0;
    }
    if (m > max) m = max;
    if (m < 2) {
        G.prev_shown = 0, G.fit_m = 0, G.capped = 0;
        plat_xchg32(&G.pace_reflex_input, 0);
        plat_xchg32(&G.fifo_want_m, 0);
        vk_present_pre_record(NULL);
        char d[96];
        snprintf(d, sizeof d, " (%.0f Hz at %.1f fps)", hz, 1e9 / (double)period_ns);
        log_state(FG_WHY_NO_ROOM, 0, 0, d);
        return 0;
    }
    plat_xchg32(&G.fifo_want_m, m);
    int vrr_managed = fifo && !frame_step_in_cutscene() && fifo_vrr_can_cap(m, hz, limit_hz);
    if (fifo && slots > 0.0 && !vrr_managed) {
        // FIFO shows one picture per refresh: during cutscenes or when VRR capping would drop below the base FPS
        // floor, clamp to the fit multiplier so frames do not queue up behind V-Sync.
        int fit = fit_with_hysteresis(slots, G.fit_m);
        G.fit_m = fit;
        if (fit < m) {
            int clamped = fit < 2 ? 2 : fit;
            if (G.capped != clamped)
                rt_log("dlssg: %dx is more than the display shows at this frame rate under V-Sync (%.0f Hz, %.1f fps): %dx",
                       m, hz, 1e9 / (double)period_ns, clamped);
            G.capped = clamped;
            m = clamped;
        } else {
            G.capped = 0;
        }
    } else {
        G.capped = 0;
        G.fit_m = m;
    }
    int pace_input = G.meth == M_FSR && m == 2 && fifo && limit_hz == 60.0 && !frame_step_in_cutscene();
    plat_xchg32(&G.pace_reflex_input, pace_input);
    log_state(FG_WHY_RUNS, m - 1, G.meth, hdr ? ", HDR10" : "");
    G.period_ns = period_ns;
    G.fr = *f, G.win = win, G.wfmt = fmt, G.hdr = hdr, G.fmt = hdr ? HDR_FMT : fmt, G.n = m - 1, G.pw = w, G.ph = h;
    G.armed = 1;
    vk_present_pre_record(record);
    return G.n;
}

int vk_dlssg_end(void) {
    vk_present_pre_record(NULL);
    int made = G.armed ? -1 : G.made;   // still armed: the blit did not record (no swapchain image)
    G.armed = 0;
    G.prev_shown = G.evaluated;
    if (made > 0) {
        plat_xchg32(&G.shown, made + 1);
        __atomic_store_n(&G.shown_ns, plat_now_ns(), __ATOMIC_RELAXED);
    }
    return made;
}

VkImage vk_dlssg_image(int k) { return k <= 0 ? G.real.img : k <= G.n ? G.gen[k - 1].img : VK_NULL_HANDLE; }
VkFormat vk_dlssg_format(void) { return G.fmt; }

int vk_dlssg_encoded(VkImage img) {
    if (!G.hdr || !img) return 0;
    int hit = img == G.real.img;
    for (int i = 0; i < MAX_GEN; i++) hit |= img == G.gen[i].img;
    return hit;
}

uint64_t gfx_fg_fifo_period_ns(uint64_t base_ns, int in_cutscene) {
    uint64_t out = 0;
    int m = plat_cas32(&G.fifo_want_m, 0, 0);
    const char *ve = cfg_get("AC_FG_VRR_HZ");
    double ov = ve && *ve ? strtod(ve, NULL) : 0.0;
    const char *pm = gfx_window_present_mode();
    int use_cap = !in_cutscene && m >= 2 &&
                  (!strcmp(pm, "fifo") || (ov > 0.0 && !strcmp(pm, "immediate")));
    double hz = use_cap ? gfx_window_refresh_hz() : 0.0;
    if (hz > 0.0) {
        double h_eff = (ov >= 60.0 && ov < hz) ? ov : vrr_eff_hz(hz);
        double base_fps = h_eff / (double)m;
        double floor_fps = base_ns > 25000000ull ? 28.0 : 30.0;
        if (base_fps >= floor_fps) {
            uint64_t period_ns = (uint64_t)(1e9 / base_fps + 0.5);
            if (period_ns > base_ns) {
                out = period_ns;
                if (G.fifo_cap_logged_m != m || G.fifo_cap_logged_ns != out) {
                    G.fifo_cap_logged_m = m;
                    G.fifo_cap_logged_ns = out;
                    rt_log("dlssg: V-Sync VRR cap for %dx on %.1f Hz: %.1f fps (%.1f Hz output)",
                           m, hz, base_fps, h_eff);
                }
            }
        }
    }
    if (!out) G.fifo_cap_logged_m = 0, G.fifo_cap_logged_ns = 0;
    __atomic_store_n(&G.fifo_period_ns, out, __ATOMIC_RELAXED);
    return out;
}

uint64_t vk_dlssg_fifo_period_ns(void) {
    return __atomic_load_n(&G.fifo_period_ns, __ATOMIC_RELAXED);
}

int vk_dlssg_paces_reflex_input(void) {
    return plat_cas32(&G.pace_reflex_input, 0, 0);
}

void vk_dlssg_release(void) {
    plat_xchg32(&G.pace_reflex_input, 0);
    plat_xchg32(&G.fifo_want_m, 0);
    __atomic_store_n(&G.fifo_period_ns, 0, __ATOMIC_RELAXED);
    free_all(0);
    hints_free();
    capture_free();
    hold_release();
    vk_ffxfg_shutdown();
}

// ---------------------------------------------------------------- the menu and the overlay
const char *vk_dlssg_running(void) {
    static const char *const names[] = {"", "", "2x", "3x", "4x", "5x", "6x"};
    int m = plat_cas32(&G.shown, 0, 0);
    uint64_t at = __atomic_load_n(&G.shown_ns, __ATOMIC_RELAXED);
    if (m < 2 || m > 6 || !at || plat_now_ns() - at > 250000000ull) return NULL;
    return names[m];
}

int vk_dlssg_choice_state(void) {
    if (!setting()) return 0;
    if (method_setting() == M_DLSS && !vk_dlaa_wanted()) return 1;   // NGX was not loaded at start
    if (!method()) return 2;
    if (!vk_lowlat_fg_ok()) return 1;   // NVIDIA Reflex and frame generation's present queue: made at the next start
    if (!vk_dlaa_running()) return 3;
    return 0;
}
