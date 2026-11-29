# Frame Generation & Display Pacing Plan

Architecture and verification plan for FSR 3 multi-frame generation (2×–4×) and display pacing on `fg-pacer-thread`.

## Branch status after the merge

| Branch | Reviewed commit | Notes |
| --- | --- | --- |
| `fg-pacer-thread` | `0f546f5` | Merge of `origin/main` into the pacer branch. |
| `origin/main` | `833db6b` | Adds the experimental gameplay FPS unlock, off by default. |
| `custom-motion` | `3328ca5` | The older `521202d` snapshot was the 2× FSR 3 and window-close baseline. |

The merge retains `FPS_UNLOCK` and the branch's diagnostic settings in `runtime/cfg.c`. `present_period()` in `runtime/nvn_api_obj.c` first calculates the upstream game period, then applies the FG period if it is longer. `967debb` is the pre-merge pacer commit.

## Implemented architecture

| Component | Behavior | Source |
| --- | --- | --- |
| Simulation stepping | `frame_paced_ms()` snaps to whole periods on the configured grid. It uses measured frame time once the smoothed interval is more than 5% of a period off-grid and snaps again below 2.5%. | `runtime/frame_rate.c` |
| FSR 3 interpolation | FSR 3.1.4 supports 2×–4×. The build applies header patches so `cbFI._pad1` supplies `t = k / (n + 1)` for each of `n` generated frames. The pinned SDK files remain SHA-256 checked. The first blit runs the shared reconstruction, optical flow, setup, and motion check. Later blits run their own interpolation, and the history copy uses the HUD-less picture. | `tools/ffx_sdk.py`, `runtime/vk_ffxfg.c`, `runtime/vk_dlssg.c` |
| Present and pacer threads | `present_main` submits the generated and real blits in advance when the swapchain has enough images. It queues a `PacerItem` for `pacer_main`, which waits for GPU readiness within a deadline and schedules flips under `g_flip_lock`. Smaller swapchains use an inline path for the remaining blits and flips. There are eight blit slots with FG, while the actual swapchain image count depends on the surface and driver. | `runtime/vk_backend.c`, `runtime/gfx_present.c`, `runtime/vk_sync.c` |
| Present queue | The device prefers a present-capable non-graphics family. The swapchain checks surface support and uses concurrent sharing with the graphics family when applicable. Otherwise presents fall back to graphics-family queues. | `runtime/vk_device.c`, `runtime/gfx_present.c` |
| Low latency | Reflex follows `low_latency = off\|on\|boost` and the available backend. The setting takes effect on restart. When Reflex is active, FG needs an out-of-band present queue. With Reflex off, FG can run without that queue. | `runtime/vk_lowlat.c`, `runtime/vk_device.c` |

`frame_period()` estimates the game period from a median of up to 16 slot intervals. It snaps within ±3% of a usable nominal target, with the active FG cap taking precedence. After a short hitch, the asynchronous pacer can shorten each flip interval by `step / 32` until it recovers its phase.

### FPS unlock and refresh headroom

`fps_unlock` is experimental and applies with `fps = 60`. The available gameplay targets are `90`, `120`, `144`, `165`, `240`, and `uncapped`. The default `off` keeps 60 FPS. The 30 FPS mode and existing 60 FPS or held-30 in-engine cutscene timing remain in place. Full-screen movies suppress FG. Above-60 gameplay still has known timing issues in parts of the game and UI.

During FIFO gameplay with FG active, the default output ceiling is `1000 / (1000 / H + 1.1)` Hz, with a lower bound of `H / 2`, where `H` is the configured display refresh in Hz. For a multiplier `M`, the game period can lengthen to keep output near that ceiling if the resulting game rate is at least 30 FPS, or 28 FPS on the nominal 30 FPS path. This is refresh headroom for presentation. The code reads the display mode's refresh, so the ceiling also applies when actual VRR engagement is unknown.

| Display and setting | Expected game → output rate with sufficient GPU headroom |
| --- | --- |
| 165 Hz, 60 FPS target, FIFO 2× | 60 → 120 FPS |
| 165 Hz, 60 FPS target, FIFO 3× | 46.6 → 139.6 FPS |
| 165 Hz, 60 FPS target, FIFO 4× | 34.9 → 139.6 FPS |
| 240 Hz, 60 FPS target, FIFO `auto` choosing 4× | 47.5 → 189.9 FPS |
| 165 Hz, 90 FPS target, `auto` | FG pauses because the multiplier falls below 2×. |

`auto` uses configured refresh divided by the nominal game target when available, with +0.03/+0.10 hysteresis. It uses the estimated slot period for uncapped gameplay. The estimator discards intervals below 4 ms and can retain its previous estimate when the nominal target disappears. Live switches to and from uncapped need verification, especially at sustained rates above 250 FPS. A valid `AC_FG_VRR_HZ` override can also apply in Immediate mode. FIFO's multiplier-fit check still uses the default ceiling, so an override near the base-rate floor needs a separate test.

## VRR findings from issue #135

The maintainer described two separate cadences. The game supplies frames at its current gameplay rate, and VRR lets a compatible display follow that rate. The comment predates the experimental above-60 merge. A 144 or 165 Hz display following 60 FPS is within the intended behavior. A refresh setting of 40 or 50 Hz does not add a matching gameplay mode. [Maintainer's comment](https://github.com/captainj-sparrow/astral-chain-pc-recomp/issues/135#issuecomment-7068897829)

Cold Mailbox behaving differently from Mailbox after a live mode switch was a contributor's NVIDIA observation. The current code selects the Vulkan present mode separately from the optional Win32 fullscreen-exclusive mode. Verify the actual mode and display path on each driver. [Contributor's observation](https://github.com/captainj-sparrow/astral-chain-pc-recomp/issues/135#issuecomment-7068452347)

Both attached RX 6700 XT logs used FIFO at a configured 165 Hz and a 60 FPS game target. The table uses host-present intervals from `AC_TRACE=present`. It excludes the first 120 frames and skips 120 frames after the Native AA change.

| Capture | p5 / p50 / p95 | Intervals outside 15–18 ms |
| --- | --- | ---: |
| FSR 4 run | 16.666 / 16.667 / 16.667 ms | 24 of 6,686 |
| Separate run with Anti-Lag 2, before FSR 3 Native AA | 16.666 / 16.667 / 16.667 ms | 60 of 5,366 |
| Same Anti-Lag 2 run, after enabling FSR 3 Native AA | 12.818 / 16.667 / 20.345 ms | 1,341 of 3,322 |

The FSR 4 trace has even host intervals despite the reported display symptom. The Native AA trace has wider host intervals after the toggle while the median remains 16.667 ms. The toggle changed the temporal workload, Anti-Lag 2 was already active, and the captures cover different sections of play. The logs contain no display timestamps. The reporter also saw the issue across the available present modes and saw upscaler or low-latency symptoms with VRR disabled at a refresh other than 60 Hz. The reported 60↔120 Hz OSD changes are consistent with low-framerate compensation, which remains a hypothesis. [FSR 4 log](https://github.com/captainj-sparrow/astral-chain-pc-recomp/issues/135#issuecomment-7070164096) · [Native AA log and reporter's findings](https://github.com/captainj-sparrow/astral-chain-pc-recomp/issues/135#issuecomment-7083728951)

## Diagnostics

| Setting | What it provides |
| --- | --- |
| `AC_TRACE=present,perf` | Host timing, FG flip scheduling in `present-fg` where available, and performance counters. With supported present ID/wait features, `hw-scanout` logs host intervals and present-wait completion intervals. |
| `AC_FG_VRR_HZ` | Optional output ceiling in Hz. A value from 60 Hz up to, but excluding, the display refresh replaces the default ceiling. |
| `AC_VK_PRESENT_FAMILY=gfx` | Forces the graphics queue family for the dedicated-queue A/B. |
| `AC_FG_NO_OOB=1` | Routes generated flips through the in-band path for a Reflex A/B. |
| `AC_VK_FSE=1`, `allowed`, or `exclusive` | Opts into Win32 fullscreen-exclusive support where available. Use `exclusive` to request application-controlled acquisition and check the log for the result. |

`hw-scanout` timestamps the return of `vkWaitForPresentKHR`. Driver timing and thread wakeup affect it, and a replaced Mailbox image can satisfy the wait. Pair it with displayed intervals and dropped presents from PresentMon where those fields are available, plus the panel OSD when checking VRR. [Vulkan present-wait semantics](https://docs.vulkan.org/refpages/latest/refpages/source/vkWaitForPresentKHR.html) · [PresentMon metrics](https://github.com/GameTechDev/PresentMon/blob/main/README-ConsoleApplication.md)

## Verification status

**Post-merge checks completed.** The current patch table parsed against the extracted v1.0.1 executable. The Windows runtime regenerated the FSR shader headers and compiled and hash-verified all 131 objects. The bundled `llvm-ar` created the archive because the MSYS2 copy was missing. The catalog check, 14 catalog tests, and `git diff --check` passed. This RTX 3060 exposes present ID/wait and a present-capable non-graphics family. The full game still needs a fresh lift and link because the existing lifted C predates the merged patch changes. In-game results on the merged build are pending. See [Building](building.md#build) and [Checks](building.md#checks).

**Historical G-Sync baseline.** RTX 3060, 165.003 Hz monitor, NVIDIA presentation set to Auto, low latency off. These figures were recorded before the merge. The exact build used for the measurements was not recorded in the original plan.

- **FIFO 2×.** Host interval p50 was 8.33 ms. Present-wait interval p5/p50/p95 was 7.37/8.28/9.25 ms, with a 6.08 ms minimum across roughly 2,000 combat flips. Monitor OSD stayed at 117–122 Hz.
- **FIFO 3×.** Host interval p50 was 7.14 ms. Present-wait interval p50 was 7.11 ms and measured completion lag p50 was 1.42 ms. The observed recovery after a heavy hitch was about 0.6 s.

### Remaining verification

1. **Rebuild and replay.** Re-lift and link v1.0.1 using the merged patch table, warm the shaders, and run `--selftest` and `--probe-cfg`. Use [the recorded 60 FPS motorway replay](../tools/input/new_game_play.txt) with a blank profile and `--seconds 72` for repeatable FG comparisons. Use a gameplay save or a suitable separate script for above-60 runs where title or movie timing could change the replay.
2. **Reproduce #135 with FG off.** On the same scene and monitor, compare temporal processing off, FSR 3 Native AA, and FSR 4 with anti-lag off first, then repeat with Anti-Lag 2. Test cold FIFO, Immediate, and Mailbox launches where supported, plus a live FIFO-to-Mailbox switch. Compare VRR on and off at the same configured refresh and use fixed 60 Hz as a control. Record the actual swapchain mode, game cadence, GPU and host-present timing, displayed intervals, dropped presents, and monitor OSD.
3. **Recheck FG on the merged build.** Compare FIFO 2×, 3×, and 4× at 60 FPS with the historical G-Sync run and verify an AMD path if available. Exercise `auto` and fixed multipliers across 30/60, fixed above-60, and uncapped settings, including a live limit change. Check that the selected multiplier, game cadence, display delivery, and playback speed agree with the expected behavior. Check the manual ceiling in FIFO and Immediate, including a value near the base-rate floor. Include the graphics-family and Reflex queue A/Bs, and use the documented [movie and cutscene A/V tests](building.md#checks).
4. **Exercise swapchain transitions with Vulkan validation.** Test resize, minimize/restore, focus regain, live mode changes, and shutdown with FG active. In source review, the failed-creation path restores the old swapchain even though Vulkan retires it when passed to creation, including on failure. The present-wait worker can also start a wait on the old swapchain before the queue is drained. These paths need targeted verification. [Swapchain retirement rule](https://docs.vulkan.org/refpages/latest/refpages/source/VkSwapchainCreateInfoKHR.html)

## Known limitations

- **World-space HUD markers.** Overhead markers are drawn after `vk_dlssg_capture` copies the HUD-less scene. FSR 3 and DLSS-G therefore use HUD pixels from `t = 1.0` on generated subframes.
- **Related documentation.** The general [architecture reference](architecture.md#4-graphics) and the INI example still describe upstream FG behavior in several places, including startup Reflex and the previous presentation path. The branch-specific behavior is recorded above.
