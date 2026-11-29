# Frame Generation & Display Pacing Architecture

Final-state reference for FSR 3 multi-frame generation (`2x`–`4x`) and decoupled VRR display pacing on branch `fg-pacer-thread`.

## Branch Status

| Branch | Head | Purpose |
| :--- | :--- | :--- |
| **`fg-pacer-thread`** | Final commit (this doc) | Full `2x`–`4x` FSR 3 frame generation, decoupled `pacer_main`, async compute present queue family, and VRR `FIFO` pacing |
| **`custom-motion`** | `521202d5` | Upstream `2x` FSR 3 baseline (swapchain cleanup on `WM_CLOSE`) |

---

## Implemented Architecture (`fg-pacer-thread`)

| Component | Scope | Primary Files |
| :--- | :--- | :--- |
| **Off-grid simulation stepping** | `frame_paced_ms` hysteresis (`> 5%` off-grid, `< 2.5%` on-grid) | `runtime/frame_rate.c` |
| **Per-blit FSR 3 multi-FG** | `2x`–`4x` FSR 3.1.4 interpolation at `t = k / (n + 1)` | `tools/ffx_sdk.py`, `runtime/vk_ffxfg.c`, `runtime/vk_ffxfg.h`, `runtime/vk_dlssg.c` |
| **Decoupled FG pacer thread** | Producer/consumer split, median `frame_period()`, smooth catch-up | `runtime/vk_backend.c`, `runtime/gfx_present.c`, `runtime/vk_sync.c` |
| **Async compute present family** | Dedicated non-graphics present family + `VK_SHARING_MODE_CONCURRENT` | `runtime/vk.h`, `runtime/vk_device.c`, `runtime/gfx_present.c` |
| **VRR-safe `FIFO` refresh cap** | `H_eff` cap with `+1.1 ms` margin and `auto` multiplier hysteresis | `runtime/vk_dlssg.c`, `runtime/nvn_api_obj.c` |
| **Menu-driven low latency** | Reflex strictly follows `AC_LOW_LATENCY = off\|on\|boost` | `runtime/vk_lowlat.c`, `runtime/vk_device.c` |

### 1. Off-Grid Frame-Time Stepping (`runtime/frame_rate.c`)
- `frame_paced_ms(double dt_ms)` preserves exact whole-period snapping when frames run on the `fps_hz` grid.
- When smoothed frame time (`g_fps_avg_ms = 0.875 * avg + 0.125 * dt_ms`) stays beyond `5%` of a whole period (hysteresis back below `2.5%`), it switches to direct `dt_ms` pass-through so VRR-capped `FIFO`, `mailbox`, or GPU-bound gameplay steps smoothly without periodic `2x` carry steps.

### 2. Per-Blit FSR 3 Multi-Frame Generation (`tools/ffx_sdk.py`, `runtime/vk_ffxfg.c`, `runtime/vk_dlssg.c`)
- `tools/ffx_sdk.py` applies compile-time header patches so `cbFI._pad1` supplies per-subframe interpolation factor `t = k / (n + 1)` for `2x`–`4x` while keeping `toolchain/ffx-sdk` unmodified and SHA-256 verified.
- **Blit 1 (`k = 1`):** Runs `reconstruct_and_dilate`, `optical_flow`, `FG_FI_SETUP`, `ffxfg_check.comp`, and subframe `1`.
- **Blits `2..n` (`k = 2..n`):** Execute only subframe `k` with `COUNTER_SPD`-only clearing (`I_PREV_SRC` copies `G.hud` on the final subframe or on `reset`).
- **Preblit queueing:** `present_main` submits Blits `1..n` and `real` to `gfx_queue` before clearing `busy = 0`, ensuring Frame `N + 1`'s 3D draw commands never queue ahead of Frame `N`'s real present.

### 3. Decoupled FG Pacer Thread (`runtime/vk_backend.c`, `runtime/gfx_present.c`, `runtime/vk_sync.c`)
- **Producer (`present_main`):** Evaluates FSR 3, records all blits into an 8-image swapchain ring (`count += 5` when FG is wanted), and pushes a `PacerItem` (`PACER_CAP = 2`). Calls `pacer_drain()` when `n == 0`.
- **Consumer (`pacer_main`, `PLAT_PRIO_HIGHEST`):** Synchronizes on GPU readiness via `vk_sync_wait_gpu()` and executes timed flips via `vk_present_flip_tag()` under dedicated `g_flip_lock` (lock order `g_pl -> g_flip_lock -> vk_queue_lock`).
- **`frame_period()`:** Uses a 16-sample per-frame interval median that snaps within `±3%` to the nominal target (`cap_ns` or `1e9 / frame_step_limit_hz()`), keeping period estimates immune to single-frame hitches.
- **Smooth hitch catch-up:** When `fg_last_flip + step > base`, `pacer_main` catches up uniformly using `step - step / 32` per flip (`~0.6 s` recovery after a heavy wave-spawn CPU spike).

### 4. Async Compute Present Queue Family (`runtime/vk.h`, `runtime/vk_device.c`, `runtime/gfx_present.c`)
- `vk_present_family()` selects a non-graphics presentable queue family when available (RTX 3060 Queue Family `2`, `VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT`, `flags 0xe`) for both `vk_oob_present_queue()` and `vk_present_queue()`.
- `create_swapchain()` checks `vkGetPhysicalDeviceSurfaceSupportKHR()` and enables `VK_SHARING_MODE_CONCURRENT` across graphics (`0`) and present (`2`) families, falling back automatically to graphics-family queues when unavailable.

### 5. VRR-Safe `FIFO` Refresh Cap (`runtime/vk_dlssg.c`, `runtime/nvn_api_obj.c`)
- **`vrr_eff_hz(hz)`:** Computes the effective VRR target ceiling with a `+1.1 ms` scanout-jitter margin:
  $$H_{\text{eff}} = \frac{1000}{\frac{1000}{H} + 1.1}$$
  Examples: `120 Hz → 106.0 Hz`, `144 Hz → 124.3 Hz`, `165 Hz → 139.6 Hz`, `240 Hz → 190.0 Hz`.
- **Scoped activation:** Active only during `fifo` gameplay (`!frame_step_in_cutscene()`) when `H_eff / M >= 30 fps` (`28 fps` under a 30 fps limit). Keeps `2x` at full `60 → 120 Hz` on `144/165/240 Hz` displays and paces `3x`/`4x` within `H_eff` (`139.6 Hz` on `165 Hz`).
- **`auto` multiplier:** Uses `hz / frame_step_limit_hz()` with `+0.03 / +0.10` hysteresis (`165.003 / 60 = 2.75` holds `2x`; `119.88 / 60 = 1.998` selects `2x`).

### 6. Low-Latency Menu Behavior (`runtime/vk_lowlat.c`, `runtime/vk_device.c`)
- `vk_lowlat_wants_reflex()` strictly follows the menu `AC_LOW_LATENCY` setting (`off | on | boost`, takes effect on restart).
- When Reflex is active (`on` / `boost`), `create_device()` allocates an out-of-band present queue (`PID_STRIDE = 8`, `OUT_OF_BAND_PRESENT_START_NV` / `END_NV`) so live `FRAME_GENERATION` toggles work without restart; when `off`, FG runs directly without Reflex.

---

## Opt-In Diagnostic Environment Variables (All Off by Default)

| Variable | Behavior when set |
| :--- | :--- |
| `AC_TRACE=present` | Enables `VK_KHR_present_id` + `VK_KHR_present_wait` `hw-scanout:` observer (`cpu_dt`, `hw_dt`, `lag`) with or without Reflex |
| `AC_FG_VRR_HZ` | Manual VRR output ceiling override in Hz |
| `AC_VK_PRESENT_FAMILY=gfx` | Forces present queues onto the graphics queue family |
| `AC_FG_NO_OOB=1` | Routes generated flips through the in-band present queue |
| `AC_VK_FSE=1\|allowed\|exclusive` | Opt-in Win32 `VK_EXT_full_screen_exclusive` swapchain mode |

---

## Verified Live G-Sync Results (RTX 3060 + 165.003 Hz Monitor, NVCP `Auto`, `LOW_LATENCY=off`)

- **`FIFO 2x` (`120 Hz`):** `cpu_dt p50 = 8.33 ms`, `hw_dt p5/50/95 = 7.37 / 8.28 / 9.25 ms` (`spread 1.88 ms`, `min = 6.08 ms` — zero hits on `165 Hz` across 2,000 bike-combat flips); monitor OSD steady at `117–122 Hz` through enemies and obstacle hits.
- **`FIFO 3x` (`140 Hz`):** `cpu_dt p50 = 7.14 ms`, `hw_dt p50 = 7.11 ms` (`140.6 Hz`), `lag p50 = 1.42 ms`; steady outside brief game-CPU wave-spawn/collision spikes (recovers smoothly in `~0.6 s`).

---

## Known Limitations

- **World-space HUD markers:** Overhead markers are drawn in the HUD pass after `vk_dlssg_capture` copies the HUD-less scene, so both FSR 3 and DLSS-G stamp HUD pixels from `t = 1.0` onto generated subframes.
