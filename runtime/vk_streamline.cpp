#include "vk_streamline.h"
#ifdef _WIN32
extern "C" {
#include "cfg.h"
#include "host.h"
}
#include "vk_dlssg.h"
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <algorithm>
#include <cstring>
#include <cwchar>
#include "third_party/streamline/sl_dlss_g.h"
#include "third_party/streamline/sl_reflex.h"
#endif

static constexpr VkPresenterDispatch loader_wsi{
    vkGetInstanceProcAddr, vkCreateInstance, vkEnumeratePhysicalDevices, vkCreateDevice, vkCreateSwapchainKHR,
    vkDestroySwapchainKHR, vkGetSwapchainImagesKHR, vkAcquireNextImageKHR, vkQueuePresentKHR
};
VkPresenterDispatch vk_wsi = loader_wsi;
#ifdef _WIN32
static HMODULE library;
static bool active;
static int maximum, reflex_mode, requested = -1;
static uint32_t minimum_extent;
static uint64_t generated_total;   // reported extra presents, monotonic for the lifetime of the overlay
static bool resources_in_use, backbuffer_cropped;
static const sl::ViewportHandle viewport(0);
// Keep proc addresses together so a failed load or a shutdown clears every
// pointer before the interposer DLL is unloaded.
static struct {
    PFun_slGetFeatureFunction *feature;
    PFun_slGetFeatureRequirements *requirements;
    PFun_slReflexSetOptions *set_reflex;
    PFun_slGetNewFrameToken *new_token;
    PFun_slSetConstants *constants;
    PFun_slSetTagForFrame *tag;
    PFun_slShutdown *shutdown;
    PFun_slFreeResources *free_resources;
    PFun_slDLSSGGetState *get_state;
    PFun_slDLSSGSetOptions *set_options;
    PFun_slPCLSetMarker *set_marker;
    PFun_slReflexSleep *sleep;
} sl_api;

template <typename T> static bool entry(T *&fn, const char *name) {
    fn = reinterpret_cast<T *>(GetProcAddress(library, name));
    if (!fn) rt_log("streamline: missing %s", name);
    return fn != nullptr;
}
template <typename T> static bool plugin(sl::Feature id, const char *name, T *&fn) {
    void *addr = nullptr;
    auto result = sl_api.feature(id, name, addr);
    fn = result == sl::Result::eOk ? reinterpret_cast<T *>(addr) : nullptr;
    if (!fn) rt_log("streamline: %s unavailable (%d)", name, (int)result);
    return fn != nullptr;
}

void vk_sl_init() {
    if (active) return;
    const char *enable = cfg_get("AC_STREAMLINE_FG");
    if (!enable || strcmp(enable, "1")) return;
    wchar_t path[32768];
    DWORD len = GetModuleFileNameW(nullptr, path, 32768);
    auto slash = len && len < 32768 ? wcsrchr(path, L'\\') : nullptr;
    if (!slash || slash - path + 20 >= 32768) return;
    wcscpy(slash + 1, L"sl.interposer.dll");
    library = LoadLibraryExW(path, nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!library) {
        rt_log("streamline: could not load sl.interposer.dll beside the executable (%lu)", GetLastError());
        return;
    }
    VkPresenterDispatch wsi{};
    PFun_slInit *init = nullptr;
    if (!entry(init, "slInit") || !entry(sl_api.shutdown, "slShutdown") ||
        !entry(sl_api.feature, "slGetFeatureFunction") || !entry(sl_api.new_token, "slGetNewFrameToken") ||
        !entry(sl_api.constants, "slSetConstants") || !entry(sl_api.tag, "slSetTagForFrame") ||
        !entry(sl_api.free_resources, "slFreeResources") ||
        !entry(wsi.GetInstanceProcAddr, "vkGetInstanceProcAddr") ||
        !entry(wsi.CreateInstance, "vkCreateInstance") ||
        !entry(wsi.EnumeratePhysicalDevices, "vkEnumeratePhysicalDevices") ||
        !entry(wsi.CreateDevice, "vkCreateDevice") ||
        !entry(wsi.CreateSwapchainKHR, "vkCreateSwapchainKHR") ||
        !entry(wsi.DestroySwapchainKHR, "vkDestroySwapchainKHR") ||
        !entry(wsi.GetSwapchainImagesKHR, "vkGetSwapchainImagesKHR") ||
        !entry(wsi.AcquireNextImageKHR, "vkAcquireNextImageKHR") ||
        !entry(wsi.QueuePresentKHR, "vkQueuePresentKHR")) {
        vk_sl_shutdown();
        return;
    }
    const sl::Feature features[] = {sl::kFeatureDLSS_G, sl::kFeatureReflex, sl::kFeaturePCL};
    sl::Preferences p{};
    p.renderAPI = sl::RenderAPI::eVulkan;
    p.projectId = "321b0dbc-b788-44dc-a1be-51c8737e6bdf";
    p.engineVersion = "1.0";
    p.flags |= sl::PreferenceFlags::eUseFrameBasedResourceTagging;
    p.logMessageCallback = [](sl::LogType type, const char *msg) {
        if (type != sl::LogType::eInfo) rt_log("streamline: %s", msg);
    };
    p.featuresToLoad = features;
    p.numFeaturesToLoad = 3;
    auto result = init(p, sl::kSDKVersion);
    if (result != sl::Result::eOk) {
        rt_log("streamline: initialization failed (%d)", (int)result);
        vk_sl_shutdown();
        return;
    }
    entry(sl_api.requirements, "slGetFeatureRequirements");
    vk_wsi = wsi;
    active = true;
}

uint32_t vk_sl_reserved_queues() {
    if (!active) return 0;
    sl::FeatureRequirements req{};
    if (!sl_api.requirements || sl_api.requirements(sl::kFeatureDLSS_G, req) != sl::Result::eOk)
        return 0;
    // A graphics family may also be the compute family chosen by the interposer.
    return req.vkNumGraphicsQueuesRequired + req.vkNumComputeQueuesRequired;
}

void vk_sl_device(int mode) {
    if (!active || !mode) return;
    PFun_slReflexGetState *get_reflex = nullptr;
    sl::ReflexState latency{};
    sl::ReflexOptions reflex{};
    reflex.mode = mode == 2 ? sl::ReflexMode::eLowLatencyWithBoost : sl::ReflexMode::eLowLatency;
    if (plugin(sl::kFeatureReflex, "slReflexGetState", get_reflex) &&
        plugin(sl::kFeatureReflex, "slReflexSetOptions", sl_api.set_reflex) &&
        plugin(sl::kFeatureReflex, "slReflexSleep", sl_api.sleep) &&
        plugin(sl::kFeaturePCL, "slPCLSetMarker", sl_api.set_marker) &&
        get_reflex(latency) == sl::Result::eOk && latency.lowLatencyAvailable &&
        sl_api.set_reflex(reflex) == sl::Result::eOk)
        reflex_mode = mode;
    rt_log("streamline: Reflex %s", reflex_mode == 2 ? "on + boost" : reflex_mode ? "on" : "unavailable");

    // DLSS-G requires active Reflex. Reflex can still run if the FG plugin or its state is unavailable.
    if (!reflex_mode || !plugin(sl::kFeatureDLSS_G, "slDLSSGGetState", sl_api.get_state) ||
        !plugin(sl::kFeatureDLSS_G, "slDLSSGSetOptions", sl_api.set_options)) return;
    sl::DLSSGState state{};
    auto result = sl_api.get_state(viewport, state, nullptr);
    if (result == sl::Result::eOk && state.numFramesToGenerateMax) {
        maximum = (int)std::min<uint32_t>(VK_FG_MAX_MULTIPLIER - 1, state.numFramesToGenerateMax) + 1;
        minimum_extent = state.minWidthOrHeight;
    }
    rt_log("streamline: DLSS-G maximum multiplier %d, minimum display dimension %u (result %d)",
           maximum, minimum_extent, (int)result);
}

uint64_t vk_sl_generated_total() { return generated_total; }
int vk_sl_reflex() { return reflex_mode; }
void vk_sl_disable_reflex() {
    if (!reflex_mode) return;
    sl::ReflexOptions options{};
    options.mode = sl::ReflexMode::eOff;
    if (sl_api.set_reflex(options) == sl::Result::eOk) reflex_mode = 0;
}
int vk_sl_extent_supported(VkExtent2D extent) {
    return extent.width >= minimum_extent && extent.height >= minimum_extent;
}
int vk_sl_active() { return active; }
int vk_sl_max() { return maximum; }

void vk_sl_shutdown() {
    if (active) sl_api.shutdown();
    active = false;
    maximum = reflex_mode = 0;
    minimum_extent = 0;
    requested = -1;
    resources_in_use = false;
    backbuffer_cropped = false;
    vk_wsi = loader_wsi;
    sl_api = {};
    if (library) FreeLibrary(library);
    library = nullptr;
}

static sl::FrameToken *token(uint64_t id) {
    uint32_t index = (uint32_t)id;
    sl::FrameToken *t = nullptr;
    return id && sl_api.new_token(t, &index) == sl::Result::eOk ? t : nullptr;
}
void vk_sl_marker(VkLatencyMarkerNV marker, uint64_t id) {
    if (!sl_api.set_marker || (unsigned)marker > VK_LATENCY_MARKER_PRESENT_END_NV) return;
    if (auto t = token(id)) sl_api.set_marker(static_cast<sl::PCLMarker>(marker), *t);
}
void vk_sl_sleep(uint64_t id) {
    if (!sl_api.sleep) return;
    if (auto t = token(id)) sl_api.sleep(*t);
}

static sl::Resource resource(VkImage image, VkImageView view, VkFormat format, uint32_t w, uint32_t h) {
    sl::Resource r{sl::ResourceType::eTex2d, image, nullptr, view, VK_IMAGE_LAYOUT_GENERAL};
    r.width = w;
    r.height = h;
    r.nativeFormat = format;
    r.mipLevels = r.arrayLayers = 1;
    r.flags = 0;
    r.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    return r;
}

static sl::Result tag_frame(const VkFgFrame &frame, VkImageView hud_view, const sl::FrameToken &token) {
    sl::Constants c{};
    memcpy(&c.cameraViewToClip, frame.view_to_clip, sizeof(frame.view_to_clip));
    memcpy(&c.clipToCameraView, frame.clip_to_view, sizeof(frame.clip_to_view));
    memcpy(&c.clipToPrevClip, frame.clip_to_prev, sizeof(frame.clip_to_prev));
    memcpy(&c.prevClipToClip, frame.prev_to_clip, sizeof(frame.prev_to_clip));
    memcpy(&c.cameraPos, frame.cam_pos, sizeof(frame.cam_pos));
    memcpy(&c.cameraFwd, frame.cam_fwd, sizeof(frame.cam_fwd));
    memcpy(&c.cameraRight, frame.cam_right, sizeof(frame.cam_right));
    memcpy(&c.cameraUp, frame.cam_up, sizeof(frame.cam_up));
    c.cameraNear = frame.near_z;
    c.cameraFar = frame.far_z;
    c.cameraFOV = frame.fov_y;
    c.cameraAspectRatio = (float)frame.rw / frame.rh;
    c.mvecScale = {1.f / frame.rw, 1.f / frame.rh};
    c.jitterOffset = {frame.jitter[0], frame.jitter[1]};
    c.cameraPinholeOffset = {0, 0};
    c.depthInverted = sl::eFalse;
    c.cameraMotionIncluded = sl::eTrue;
    c.motionVectors3D = sl::eFalse;
    c.reset = frame.reset || requested <= 0 ? sl::eTrue : sl::eFalse;
    auto result = sl_api.constants(c, token, viewport);
    if (result != sl::Result::eOk) return result;

    auto depth = resource(frame.depth, frame.depth_view, frame.depth_format, frame.rw, frame.rh);
    auto motion = resource(frame.mv, frame.mv_view, VK_FORMAT_R16G16_SFLOAT, frame.rw, frame.rh);
    auto hudless = resource(frame.hudless, hud_view, frame.hudless_format, frame.hw, frame.hh);
    hudless.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    const auto &src = frame.input_rect;
    const auto &dst = frame.display_rect;
    const sl::Extent input{src[1], src[0], src[2], src[3]};
    const sl::Extent display{dst[1], dst[0], dst[2], dst[3]};
    const bool cropped = display.width != frame.hw || display.height != frame.hh;
    constexpr auto life = sl::ResourceLifecycle::eValidUntilPresent;
    sl::ResourceTag tags[] = {
        {&depth, sl::kBufferTypeDepth, life, &input},
        {&motion, sl::kBufferTypeMotionVectors, life, &input},
        {&hudless, sl::kBufferTypeHUDLessColor, life, &display},
        {nullptr, sl::kBufferTypeBackbuffer, life, &display},
    };
    // Restore the full backbuffer once when leaving a subrect.
    result = sl_api.tag(token, viewport, tags, cropped || backbuffer_cropped ? 4 : 3, nullptr);
    if (result == sl::Result::eOk) backbuffer_cropped = cropped;
    return result;
}

void vk_sl_options(const VkFgFrame *frame, VkImageView hud_view, int multiplier, uint64_t id, int fg_enabled) {
    if (!maximum) return;
    if (!fg_enabled) multiplier = 0;
    auto t = multiplier ? token(id) : nullptr;
    if (!t || !hud_view) {
        multiplier = 0;
    } else {
        auto result = tag_frame(*frame, hud_view, *t);
        if (result != sl::Result::eOk) {
            if (requested != 0) rt_log("streamline: frame inputs rejected (%d)", (int)result);
            multiplier = 0;
        }
    }
    if (multiplier != requested) {
        sl::DLSSGOptions options{};
        options.mode = multiplier ? sl::DLSSGMode::eOn : sl::DLSSGMode::eOff;
        options.flags = sl::DLSSGFlags::eRetainResourcesWhenOff;
        options.numFramesToGenerate = multiplier ? multiplier - 1 : 1;
        auto result = sl_api.set_options(viewport, options);
        rt_log("streamline: requested multiplier %d, set options result %d", multiplier, (int)result);
        requested = result == sl::Result::eOk ? multiplier : -1;
        if (requested < 0) return;
        if (requested > 0) resources_in_use = true;
    }
    // The user can turn FG off while an input gap already has the plugin suspended.
    if (!fg_enabled && resources_in_use) {
        auto result = sl_api.free_resources(sl::kFeatureDLSS_G, viewport);
        if (result == sl::Result::eOk) resources_in_use = false;
        else rt_log("streamline: could not release DLSS-G resources (%d)", (int)result);
    }
}

// Called after device idle, before the interposer sees a replacement swapchain or destroys this one.
int vk_sl_release_swapchain() {
    if (resources_in_use) {
        vk_sl_options(nullptr, VK_NULL_HANDLE, 0, 0, 0);
        if (resources_in_use) return 0;
        rt_log("streamline: released DLSS-G resources before swapchain teardown");
    }
    requested = -1;            // reapply options and reset temporal history on the first valid frame
    backbuffer_cropped = true; // send the first destination extent even if the new chain fills the window
    return 1;
}

void vk_sl_refresh_options() { requested = -1; }
int vk_sl_presented() {
    if (!maximum) return 0;
    sl::DLSSGState state{};
    auto result = sl_api.get_state(viewport, state, nullptr);
    static unsigned samples;
    if (requested > 0 && samples++ % 120 == 0 &&
        ((rt_trace & RT_TRACE_PRESENT) || result != sl::Result::eOk || state.status != sl::DLSSGStatus::eOk))
        rt_log("streamline: requested %dx, actually presented %u, status %#x, result %d", requested,
               state.numFramesActuallyPresented, (unsigned)state.status, (int)result);
    if (result != sl::Result::eOk || state.status != sl::DLSSGStatus::eOk ||
        state.numFramesActuallyPresented > VK_FG_MAX_MULTIPLIER) return 0;
    int shown = (int)state.numFramesActuallyPresented;
    if (shown > 1) generated_total += (unsigned)(shown - 1);
    return requested > 0 || shown > 1 ? shown : 0;
}
#else
void vk_sl_init() {}
void vk_sl_device(int) {}
uint64_t vk_sl_generated_total() { return 0; }
uint32_t vk_sl_reserved_queues() { return 0; }
int vk_sl_reflex() { return 0; }
void vk_sl_disable_reflex() {}
int vk_sl_extent_supported(VkExtent2D) { return 0; }
void vk_sl_shutdown() {}
int vk_sl_active() { return 0; }
int vk_sl_max() { return 0; }
void vk_sl_marker(VkLatencyMarkerNV, uint64_t) {}
void vk_sl_sleep(uint64_t) {}
void vk_sl_options(const VkFgFrame *, VkImageView, int, uint64_t, int) {}
int vk_sl_release_swapchain() { return 1; }
void vk_sl_refresh_options() {}
int vk_sl_presented() { return 0; }
#endif
