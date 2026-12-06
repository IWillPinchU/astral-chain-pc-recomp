// Optional Streamline presenter. The dispatch uses the Vulkan loader until slInit succeeds.
#pragma once
#include <vulkan/vulkan.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    PFN_vkGetInstanceProcAddr GetInstanceProcAddr;
    PFN_vkCreateInstance CreateInstance;
    PFN_vkEnumeratePhysicalDevices EnumeratePhysicalDevices;
    PFN_vkCreateDevice CreateDevice;
    PFN_vkCreateSwapchainKHR CreateSwapchainKHR;
    PFN_vkDestroySwapchainKHR DestroySwapchainKHR;
    PFN_vkGetSwapchainImagesKHR GetSwapchainImagesKHR;
    PFN_vkAcquireNextImageKHR AcquireNextImageKHR;
    PFN_vkQueuePresentKHR QueuePresentKHR;
} VkPresenterDispatch;
extern VkPresenterDispatch vk_wsi;

struct VkFgFrame;
void vk_sl_init(void);
void vk_sl_device(int reflex_mode);
uint32_t vk_sl_reserved_queues(void);   // reserve room for the interposer before requesting a second host queue
void vk_sl_shutdown(void);
int vk_sl_active(void);   // WSI dispatch installed, independent of feature availability
uint64_t vk_sl_generated_total(void);   // actual extra pictures, read under the present lock
int vk_sl_reflex(void);   // applied mode: 0 off/unavailable, 1 On, 2 On + Boost
void vk_sl_disable_reflex(void);
int vk_sl_extent_supported(VkExtent2D extent);
int vk_sl_max(void);   // Maximum total frames per rendered frame, including the rendered frame. Zero if unavailable.
void vk_sl_options(const struct VkFgFrame *frame, VkImageView hud_view, int multiplier, uint64_t id, int fg_enabled);
int vk_sl_release_swapchain(void);    // with the device idle and the old swapchain still live
void vk_sl_refresh_options(void);   // reapply on the next present without releasing the feature
int vk_sl_presented(void);         // the SDK's actual count since the previous present
void vk_sl_marker(VkLatencyMarkerNV marker, uint64_t id);
void vk_sl_sleep(uint64_t id);
#ifdef __cplusplus
}
#endif
