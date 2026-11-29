# Frame Generation & Display Pacing Plan

Detailed design tracker for three independent fixes covering off-grid simulation timing, GPU-anchored subframe presentation, and VRR-safe `FIFO` refresh capping on `custom-motion`.

## Status

| Fix | Scope | Primary Files | Status |
| :--- | :--- | :--- | :--- |
| **Fix 1** | Off-grid frame-time stepping (`frame_paced_ms`) | `runtime/frame_rate.c` | **Committed** |
| **Fix 2** | Per-blit FSR 3 subframe recording + GPU-anchored pacing | `runtime/vk_ffxfg.h`, `runtime/vk_ffxfg.c`, `runtime/vk_dlssg.h`, `runtime/vk_dlssg.c`, `runtime/vk.h`, `runtime/vk_sync.c`, `runtime/gfx_present.c`, `runtime/vk_backend.c` | **Committed** |
| **Fix 3** | Reflex VRR refresh-cap adjustment under `FIFO` + `auto` hysteresis + trace-proven pacing & queue fixes | `runtime/host.h`, `runtime/gfx.h`, `runtime/frame_rate.c`, `runtime/nvn_api_obj.c`, `runtime/vk_dlssg.h`, `runtime/vk_dlssg.c`, `runtime/vk_backend.c`, `runtime/vk.h`, `runtime/vk_device.c`, `runtime/gfx_present.c` | **Committed** |
| **Branch Test (Planned)** | Closed-loop FG pacer thread + `VK_KHR_present_wait` (separate branch `fg-pacer-thread`) | `runtime/vk_device.c`, `runtime/vk_lowlat.c`, `runtime/gfx_present.c`, `runtime/vk_backend.c` | **Planned (separate branch)** |

---

## Baseline Observations (RTX 3060 + 165 Hz G-Sync Monitor, 1920x1080)

From live runs with NVIDIA Control Panel **Vulkan/OpenGL present method = Prefer layered on DXGI swapchain** and G-Sync set to **windowed and full screen**:

1. **VRR engages on `2x`/menu:** 60 fps menu holds `58–62 Hz` on the monitor OSD.
2. **`2x` FG subframe limp (`165 / 93 / 87 Hz` OSD):** Instead of locking flat near `120 Hz` (`8.33 ms / 8.33 ms`), pairs alternate between ~`5 ms` (`>= 165 Hz` clamped) and ~`11.5 ms` (`87–93 Hz`).
3. **FSR 3 compute cost (commit `564f5ac`):**
   - `2x`: ~`2.4–2.9 ms` (`~1.11 ms` prepare + optical flow, `~1.3–1.8 ms` 1 subframe)
   - `3x`: ~`3.1–4.7 ms` (`~1.1–1.3 ms` prepare + optical flow, `~2.0–3.3 ms` 2 subframes)
   - `4x`: ~`4.6–5.6 ms` (`~1.13 ms` prepare + optical flow, `~3.4–4.4 ms` 3 subframes; `~1.15–1.47 ms` per subframe)
4. **`mailbox` under DXGI Flip Model @ 165 Hz:** Zero `1000 ms` queue timeouts; DXGI backpressure naturally paces output to `165 Hz`, holding base FPS at **`~55 fps` (`3x`)** and **`~41.25 fps` (`4x`)**.
5. **`fifo` (V-Sync) @ 165 Hz:** `vk_dlssg.c` computes `fit = (int)(slots + 0.25)`, where `165 / 60 = 2.75` yields `2.75 + 0.25 = 3.00`. Tiny frame-rate jitter flips `fit` between `2x` and `3x` constantly, saturating the 6-image swapchain across `gfx_queue` + `vk_oob_present_queue` and hitting the `1000 ms` `vkAcquireNextImageKHR` timeout.
6. **Known limitation — World-space HUD markers:** Overhead markers are drawn in the HUD pass after `vk_dlssg_capture` copies the HUD-less scene, so both FSR 3 and DLSS-G stamp HUD pixels from `t = 1.0` onto every generated subframe (`t = k / (n + 1)`). At lower base FPS + `4x`, markers snap forward while 3D geometry interpolates underneath; solving this requires separating world markers before the HUD capture barrier (out of scope here).

---

## Fix 1 — Off-Grid Frame-Time Stepping (`runtime/frame_rate.c`)

### Root Cause
`frame_paced_ms(double dt_ms)` currently quantizes every gameplay frame time inside `[0.25 * period, 4.5 * period]` to an integer multiple `n * period` (`period = 1000.0 / fps_hz`, i.e., `16.67 ms` at 60 fps) and accumulates the remainder in `g_fps_debt_ms`.

Whenever gameplay runs cleanly at a non-60 Hz cadence—such as **55 fps (`18.2 ms`)** in `mailbox` 3x on 165 Hz, **41.25 fps (`24.2 ms`)** in `mailbox` 4x on 165 Hz, GPU-bound sub-60 fps, or future Fix 3 VRR caps—`g_fps_debt_ms` crosses `+0.5 * period` regularly and emits a **`2 * period = 33.33 ms` double-step**:
- At `55 fps`: 10 steps of `16.67 ms`, then a `33.33 ms` spike on frame ~11.
- At `41.25 fps`: alternates `16.67 ms` and `33.33 ms` nearly every other frame.

This creates artificial `1x ↔ 2x` velocity and motion-vector surges during steady gameplay.

### Design
Keep exact whole-period snapping when frames are locked to `fps_hz`, and fall back to smooth `dt_ms` pass-through when frames run steadily off-grid:

1. Maintain two game-thread-only variables alongside `g_fps_debt_ms`:
   - `g_fps_avg_ms`: exponential moving average `0.875 * avg + 0.125 * dt_ms`.
   - `g_fps_on_grid`: starts at `1`.
2. Measure relative distance from the nearest whole period:
   - `nearest = max(1.0, floor(g_fps_avg_ms / period + 0.5))`
   - `err = fabs(g_fps_avg_ms - nearest * period) / period`
3. Apply hysteresis so normal ±1–2 ms jitter near `60 fps` stays locked on-grid while steady off-grid rates (`55 fps` has `err ≈ 0.09`, `41 fps` has `err ≈ 0.45`) switch smoothly:
   - Switch **off-grid** (`g_fps_on_grid = 0`, `g_fps_debt_ms = 0`) when `g_fps_on_grid && err > 0.05`.
   - Switch **on-grid** (`g_fps_on_grid = 1`, `g_fps_debt_ms = 0`) when `!g_fps_on_grid && err < 0.025`.
4. While `!g_fps_on_grid`, return `dt_ms` directly.
5. Reset `g_fps_avg_ms = 0` and `g_fps_on_grid = 1` whenever `g_fps_debt_ms` resets (out-of-range gaps such as loads/menus, cutscene frames, `fps_switches`, and `rt_fps_timer_first`).

### Verification
- Probes: `--probe-cfg`, `--probe-window`, `--probe-services`.
- Locked 60 fps (`immediate` 2x, `err ≈ 0`) remains 100% unchanged on the whole-period grid.
- `mailbox` `3x` (`55 fps`) and `4x` (`41.25 fps`) lose the periodic `1x ↔ 2x` simulation/motion-vector surges.

---

## Fix 2 — Per-Blit FSR 3 Subframe Recording + GPU-Anchored Subframe Pacing

### Root Cause
Two issues inside `vk_backend.c:present_main` and `vk_ffxfg.c` limit subframe smoothness even when G-Sync is active:

1. **Pre-GPU flip bunching:** `present_main` submits `cb_0` (which carries the frame's 3D render work plus FSR 3 compute) and immediately flips `gen[0]` at CPU target `base` **before GPU work completes**. If `cb_0` completes at `base + ~4 ms`, `gen[0]` actually scans out at `base + ~4 ms`, while `real` (a tiny `0.1 ms` blit) flips on CPU schedule at `base + 8.33 ms`, causing a `~4.3 ms / ~12.3 ms` limp (`165 / 93 / 87 Hz` on G-Sync OSD).
2. **All-subframes-in-Blit-1 latency:** Recording all `n` subframes into `cb_0` delays `gen[0]` by `prepare + optical_flow + n * interp` (`~5.6 ms` at `4x` vs `4.17 ms` subframe step at `60 fps`), so relying on a `base + step` clamp alone is a band-aid when uncapped at `4x @ 60 fps`.

### Design

#### Part A: Split FSR 3 Work Across Blits (`vk_ffxfg.h`, `vk_ffxfg.c`, `vk_dlssg.c`)
- **Blit 1 (`k = 1`):** Records `reconstruct_and_dilate`, `optical_flow` (`~1.15 ms`), `FG_FI_SETUP`, `ffxfg_check.comp`, and **only subframe `s = 1`** (`~1.4–1.5 ms`), outputting `G.gen[0]` (`~2.6–3.0 ms` total regardless of `2x`/`3x`/`4x`).
- **Blits `k = 2..n`:** Record a lightweight hook (`vk_ffxfg_subframe` / stage flag) that clears `I_GMV_*`, `I_OFMV_*`, `I_DISOCC`, `I_RECON_INTERP`, zeroes only `COUNTER_SPD` (`vkCmdFillBuffer(X.counters, 0, 4, 0)`), and runs **only subframe `s = k`** (`~1.4–1.5 ms`) into `G.gen[k - 1]`.
- **Last subframe (`s == n`) or `reset` frame:** Copies `G.hud -> I_PREV_SRC` after reading the previous frame.
- **Safety with async replay (`busy = 0` after Blit 1):** Subframes `s >= 2` **only** read `vk_ffxfg.c`'s private internal images (`I_DMV_CHECKED`, `I_DDEPTH_FIELD`, `I_DDEPTH`, `I_RECON_PREV`, `I_OF_VECTOR`, `I_OF_SCD`, `I_PREV_SRC`) and `vk_dlssg.c`'s private copies (`G.real`, `G.hud`), which Blit 1 already finalized on `c->gfx_queue`. Replay of frame `N + 1` never touches these buffers until the next `vk_dlssg_begin` after `vk_present_drain()`. (Same lifecycle guarantee already used by `G.real` and `G.gen[0..n-1]`.)

#### Part B: Direct GPU Wait, Preblit Queueing & Anchored Schedule (`vk.h`, `vk_sync.c`, `gfx_present.c`, `vk_backend.c`)
1. Add `int vk_sync_wait_gpu(uint64_t value, uint64_t timeout_ns)` in `vk_sync.c` calling `vkWaitSemaphores` directly on `c->timeline` for `value` (no `PERF_FENCE` accounting, no CPU completion callback dependency).
2. Add a multi-entry deferred flip FIFO (`g_flip_q[FRAMES]`) and `vk_present_swapchain_images()` in `gfx_present.c` (with `count += 4` swapchain images under FG) so `present_main` can submit `gen[1..n]` and `real` blits onto `gfx_queue` **before** releasing `busy = 0`, preventing Frame `N + 1`'s 3D replay from queuing ahead of `real(N)`.
3. In `vk_backend.c:present_main` inside the `made >= 0` (FG active) branch:
   - Compute `base = j.at ? j.at : t0`, `step = period / (uint64_t)(n + 1)`, `max_wait = max(base, t0) + step`.
   - Call `vk_sync_wait_gpu(f, max_wait - t0)` bounded by `max_wait`, then read `t_ready = kern_now_ns()`.
   - Compute `anchor`:
     - Start at `base`.
     - If `fg_last` (previous set's final `real` flip timestamp) gives `fg_last + step > anchor` **and** the frame is on-target (`j.at && j.at > t0`) at the same multiplier (`n == fg_prev_n`), pull `anchor` toward `fg_last + step` minus a `0.25 ms` per-frame bleed-back (capped at `base + step`) so inter-set spacing stays even without latching into backpressured drift across `4x → 3x` switches.
     - Raise `anchor = max(anchor, t_ready)` and clamp `anchor <= max_wait`.
   - Flip `gen[0..n-1]` and `real` in FIFO order against `anchor + (k - 1) * step` and `anchor + n * step`, storing `fg_last = t1` and `fg_prev_n = n`. Clear `fg_last = 0, fg_prev_n = 0` whenever `made < 0`.

### Verification
- Build & probes (`--probe-cfg`, `--probe-window`, `--probe-services`).
- On `2x` (`immediate`/`mailbox`/`fifo` with G-Sync): monitor OSD should settle steadily near **`120 Hz`** (`~8.33 ms / ~8.33 ms`) instead of alternating `165 / 93 / 87 Hz`.
- Verify `ffxfg` per-subframe timing with `3x` / `4x` in `immediate` mode (even 4x Blit 1 at `~2.7 ms` fits cleanly inside `step = 4.17 ms`).

---

## Fix 3 — Reflex VRR Refresh-Cap Adjustment under `FIFO`

### Root Cause
Under Vulkan `FIFO` V-Sync with Frame Generation on, two clocks conflict:
1. `nvn_api_obj.c` paces the game by CPU wall-clock (`60.000 Hz`), while `FIFO` retires strictly 1 image per monitor vblank without dropping frames.
2. `vk_dlssg.c` computes `fit = (int)(slots + 0.25)`, which evaluates `165 / 60 + 0.25 = 3.00` on a 165 Hz monitor—oscillating between `2x` (120 fps) and `3x` (180 fps > 165 Hz) on tiny jitter, saturating the 6-image `FIFO` swapchain across `gfx_queue` + `vk_oob_present_queue`, and hitting `vkAcquireNextImageKHR`'s `1000 ms` timeout.
3. Fractional refresh rates (`119.88 Hz`, `179.82 Hz`, `239.76 Hz`) also drift slowly ahead of `FIFO` against a `60.000 Hz` CPU clock.

### Design
Adopt the NVIDIA Reflex + V-Sync / DLSS Enabler VRR target formula cleanly at the game's native pacer level:

1. **Effective VRR target frequency:**
   $$H_{\text{eff}} = H - \frac{H^2}{3600}$$
   Examples: `120 Hz → 116.0 Hz`, `144 Hz → 138.2 Hz`, `165 Hz → 157.4 Hz`, `180 Hz → 171.0 Hz`, `240 Hz → 224.0 Hz`.
2. **Scoped activation (`nvn_api_obj.c` + `frame_rate.c` + `vk_dlssg.c` + `vk_backend.c`):**
   - Only applies when **`vk_present == fifo`**, **FG is active**, **gameplay is not in a cutscene (`!frame_step_in_cutscene()`)**, and `H > 0`.
   - **`auto` multiplier (all present modes):** Uses `hz / frame_step_limit_hz()` with hysteresis (`+0.03` up, `+0.10` down) so `165.003 / 60 = 2.75` stays rock-solid **`2x`** across all present modes while `119.88 / 60 = 1.998` selects `2x`.
   - **VRR cap period:** Computes `fg_period_ns = max(base_ns, (uint64_t)(1e9 * M / H_eff + 0.5))`, clamped so base FPS never drops below **30 fps** (28 fps under 30 fps limit; if `H_eff / M` would drop below the floor, `vk_dlssg.c` falls back to its hysteresis-clamped `FIFO` fit).
   - `present_period()` returns this period; `nvn_api_obj.c` passes it straight to `lowlat_present(..., period)` so **NVIDIA Reflex (`minimumIntervalUs`), Anti-Lag 2 (`maxFPS`), built-in sleep, `frame_period()` in `vk_backend.c` (snapping cleanly on cap changes), and Fix 1's `frame_paced_ms`** all stay 100% synchronized without modifying `vk_lowlat.c`.
3. **Cutscene safety (`frame_step_in_cutscene`):**
   - `present_period()` keeps cutscenes and full-screen movies at their native 60 / 30 Hz timing so A/V sync is never disturbed, while `vk_dlssg.c` clamps `M` to fit `FIFO` cleanly during cutscenes without overflowing the swapchain.
4. **Trace-proven open-loop pacing & queue refinements implemented alongside Fix 3:**
   - **`nvn_api_obj.c` (`pace()`):** Returns `*target` directly instead of `0` on `< 1 period` lateness so `j.at` and `o->avail[idx]` do not inherit per-frame Reflex wakeup jitter.
   - **`runtime/vk_backend.c` (`frame_period()`):** Uses an unbiased 16-frame telescoping average `(at - ring[oldest]) / (count - 1)` instead of an asymmetric `[0.6x, 1.6x]` IIR, eliminating `mailbox 3x` period inflation (`28.9–32.5 ms` → `~18.15 ms`).
   - **`runtime/vk_backend.c` (`present_main()`):** Uses a non-feedback 24-frame `fg_phase` sliding window (`max_phase = 2 * period - 1 ms`) guarded by `FG_UNSTEADY_WIN` (`20` frames) and a `period`-wide GPU wait bound (`0` `gpu_ok` timeouts in `fifo`).
   - **`runtime/vk.h`, `runtime/vk_device.c`, `runtime/gfx_present.c` (`vk_present_queue()`):** Dedicated in-band present queue (Queue 2 on graphics family 0) separates `real` presents from Frame `N + 1`'s 3D draws on `gfx_queue` (Queue 0), matching `gen[0..n-1]`'s empty `g_oob_queue` (Queue 1).

### Verification
- Probes + live `fifo` + G-Sync run on 165 Hz across `2x` (`60 → 120 Hz`), `3x` (`52.5 → 157.4 Hz`), `4x` (`39.4 → 157.4 Hz`), and `auto` (`60 → 120 Hz`).
- Confirm monitor OSD holds flat `~120 Hz` / `~157 Hz`, zero `2x ↔ 3x` log spam, zero `1000 ms` acquire stalls, and smooth simulation/audio in both gameplay and cutscenes.

---

## Separate-Branch Architecture Test — Closed-Loop FG Pacer Thread (`fg-pacer-thread`)

### Why Test a Separate Branch Instead of More `present_main` Heuristics
Measured `AC_TRACE=present,latency` logs show that the open-loop CPU submission path on `custom-motion` is already near its practical ceiling:
- **CPU `vkQueuePresentKHR()` cadence is locked:** `mailbox 2x` lands `1,198 / 1,235` frames (`97.0%`) within `8.33 ms ± 0.35 ms`, `fifo 3x` lands `512 / 524` (`97.7%`) at `6.35 ms ± 0.35 ms`, `fifo 4x` lands `236 / 237` (`99.6%`) at `6.35 ms ± 0.35 ms`, and `gpu_ok` failures dropped to `0` (`immediate` `2x/3x/4x` also locked once `max_phase = 2 * period - 1 ms` was applied).
- **Queue 2 runtime run (`16:20` log):** Confirmed `vk: dedicated in-band present queue on graphics family 0 (queue 2)` alongside `g_oob_queue`, zero `vkAcquireNextImageKHR` timeouts, zero replay waits over frames `1800–3600`, and normal FSR 3 GPU times (`2.37 ms` at `2x`, `3.46 ms` at `3x`, `5.41 ms` at `4x`).

Continuing to tune `present_main` heuristics gives diminishing returns because a single open-loop CPU thread has **zero visibility into actual hardware scanout completion** after `vkQueuePresentKHR()` returns, and couples recording, GPU synchronization, Reflex sleep feedback, and flip timing on one thread.

### Stage 0 — Hardware Scanout Instrumentation + OOB Marker Audit (Before Thread Split)
1. Enable `VK_KHR_present_wait` (pairing directly with already-enabled `VK_KHR_present_id`) and log actual hardware present-completion intervals under `AC_TRACE=present` to pinpoint whether remaining G-Sync OSD wobble comes from:
   - CPU-to-`vkQueuePresentKHR()` scheduling jitter,
   - Per-frame GPU semaphore completion (`g_render_done`), or
   - NVIDIA's Vulkan-on-DXGI / Reflex `OUT_OF_BAND` queue interleaving.
2. Audit `vk_lowlat.c` Reflex markers (`VK_LATENCY_MARKER_OUT_OF_BAND_PRESENT_START_NV` / `END_NV` on OOB presents vs `PRESENT_START_NV` / `END_NV`) and test an A/B toggle comparing `oob` vs single-queue presentation under G-Sync.

### Stage 1 — Decoupled Producer / Consumer Pacer Thread (`FfxFrameInterpolationSwapchain` Model)
Replace open-loop sleeps in `present_main` with the Vulkan equivalent of AMD's `FfxFrameInterpolationSwapchain` design:
- **Producer (`present_main`):** Evaluates FSR 3, blits all subframes (`gen[0..n-1]`, `real`) into a bounded swapchain ring, and moves immediately to the next frame without sleeping on flip cadence.
- **Consumer (dedicated FG pacer thread):** Pulls completed swapchain images from the ring, waits on GPU readiness plus closed-loop `VK_KHR_present_wait` hardware scanout completion, and issues `vkQueuePresentKHR()` on strict uniform intervals—eliminating `fg_phase` and `FG_UNSTEADY_WIN` heuristics.

### Decision Criteria
- Keep `custom-motion` Fix 1–3 as the stable baseline (off-grid stepping, per-blit FSR 3 recording, GPU wait, and `FIFO` VRR capping remain necessary regardless of pacer architecture).
- Merge `fg-pacer-thread` only if Stage 0/1 measurably tightens hardware `VK_KHR_present_wait` completion intervals and monitor G-Sync OSD stability across `fifo`, `mailbox`, and `immediate` without regressing input latency or cutscene A/V sync.
