# Act I — The Data Refinery

Interactive Three.js (WebGL) cinematic presentation for **Act I** of the LUNA16 pulmonary nodule CAD pipeline (`888` CT scans → `(1, 32, 48, 48)` float32 candidate tensors). Built with zero-build native ES modules, pinned to Three.js `0.187.0` via jsDelivr (`importmap` in `index.html`), and backed by the shared presentation engine in `../presentation/shared/`.

See [../presentation/STORY.md](../presentation/STORY.md) for the three-act narrative contract, visual language, and integrity rules, and [../presentation/assets/README.md](../presentation/assets/README.md) for the planned real-image asset manifest.

## Running Locally (Dev — Zero Build)

Native ES modules (`<script type="module">`) and relative imports into `../presentation/shared/` require serving from the **repository root** over HTTP:

```bash
# Option 1 — Python 3 (built in, run from repo root)
python3 -m http.server 8000

# Option 2 — Node / npx (run from repo root)
npx serve .
```

Then open `http://localhost:8000/act-1-data-refinery/` (or jump directly to any 1-based beat with `?beat=5`).

> An untouched single-file baseline (with the original framing/camera parity checklist applied) is kept at `reference/act-1-single-file.html`.

## Offline Single-File Build (`file://`)

Build a completely self-contained HTML file (Three.js `0.187.0` + addons bundled, CSS inlined, Newsreader / Inter / JetBrains Mono `.woff2` fonts embedded as base64, and compressed WebP fallback beat images embedded, zero CDN requests) that opens by double-clicking from `file://`:

```bash
npm install
./scripts/build_single_file
```

Outputs `act-1-data-refinery/dist/act-1.html` (gitignored). Acts II and III can reuse the same script with `--act <dir> --out <path>`.

## Controls

| Input | Action |
| --- | --- |
| `→`, `Space`, or click anywhere outside `#grid`, `#notes`, `#help`, `#fallback-nav` | Advance to next beat |
| `←` | Return to previous beat |
| `N` | Toggle speaker notes drawer |
| `G` | Toggle beat overview grid |
| `M` | Toggle reduced motion (disables camera orbit and dust drift, shortens tweens) |
| `?` | Toggle keyboard shortcuts overlay |
| `Esc` | Close overview grid and help overlays |
| `?beat=N` (URL query) | Open directly on 1-based beat `N` (clamped to `1..9`) |

Additional UX behaviors:

- **Reduced motion**: Automatically honors `prefers-reduced-motion: reduce` and can be toggled at any time with `M`.
- **WebGL fallback**: If WebGL context creation fails, the engine switches cleanly to a static view using `fallback/beat-01.png`–`fallback/beat-09.png` with the same headline, subtitle, metric, notes, grid, and working Previous/Next controls.
- The cursor hides automatically (`body.idle`) after `2.5 s` without mouse movement.
- The initial controls toast fades out after `5 s`.

## Beats

| # | Title | Headline |
| --- | --- | --- |
| 01 | Title | Act I — The Data Refinery |
| 02 | The Haystack | 99.9999% of a CT scan is not a nodule. |
| 03 | Stitching Ground Truth | Two CSVs, one ground truth. |
| 04 | Hounsfield Physics | Clamp the physics. |
| 05 | Coordinate Alchemy | Millimeters become indices. |
| 06 | The Surgical Crop | Cut out what matters. |
| 07 | Two-Tier Cache Speedup | Pay the cost once. |
| 08 | Patient-Level Validation Split | Hold some out. |
| 09 | The Three-Act Cliffhanger | Act I is lit. |

## Architecture Overview

```text
presentation/
├── STORY.md                          # Three-act thesis, visual rules, integrity rules, beat tables
├── assets/
│   └── README.md                     # Planned manifest spec for real notebook-exported images
└── shared/                           # Act-independent engine reused by Acts I, II, and III
    ├── constants.js                  # Shared palette (#4fd8ff cyan, #ffb02e amber) and timing defaults
    ├── math.js                       # lerp and cubic ease-in-out
    ├── materials.js                  # makeMaterial, setGroupOpacity, createLabel, createEdges, createGlassBox, glowTexture
    ├── atmosphere.js                 # Starfield and ambient dust layers (respects reducedMotion)
    ├── stage.js                      # WebGLRenderer, EffectComposer, UnrealBloomPass, fog, lights, camera, resize
    ├── timeline.js                   # Beat navigation, cubic tweening, delayed transitions (parameterized by defaultState)
    ├── overlay.js                    # Typography scrim, speaker notes, overview grid, help, status toast
    ├── input.js                      # Click navigation, keyboard shortcuts (including M), idle cursor
    ├── fonts.js                      # Webfont readiness wait with timeout
    ├── motion.js                     # prefers-reduced-motion + runtime M toggle
    ├── url.js                        # 1-based ?beat=N query parser
    ├── fallback.js                   # WebGL failure detection and static PNG viewer with Prev/Next
    └── styles/
        └── main.css                  # Shared scrim, typography, safe-area insets, overlays, fallback, reduced motion

act-1-data-refinery/
├── index.html                        # Markup, Google Fonts, importmap (three@0.187.0), loads src/main.js
├── fallback/                         # Pre-rendered 1080p scene PNGs (beat-01.png .. beat-09.png) for non-WebGL fallback
├── dist/                             # Gitignored offline build output (act-1.html, optional MP4 walkthrough)
├── src/
│   ├── main.js                       # Wires shared engine, Act I textures/scenes/beats, fallback, and rAF loop
│   ├── config/
│   │   ├── constants.js              # Act I-specific CT geometry and scene counts
│   │   └── defaultState.js           # Complete Act I DEFAULT_STATE schema for timeline tweening
│   ├── textures/
│   │   └── chestCT.js                # Procedural 512×512 chest CT painters (raw, clamped, stack, 96×96 crop)
│   ├── shaders/
│   │   └── huSlice.js                # Hounsfield sweep GLSL vertex and fragment shaders
│   ├── scene/                        # Act I scene modules exporting createX() -> { group, update(state, frame) }
│   │   ├── ctStack.js
│   │   ├── haystack.js
│   │   ├── csvStitch.js
│   │   ├── huSlice.js
│   │   ├── lattice.js
│   │   ├── crop.js
│   │   ├── speedup.js
│   │   ├── splitArc.js
│   │   └── portals.js
│   └── beats/
│       ├── 01-title.js ... 09-cliffhanger.js
│       └── index.js                  # Exports ordered BEATS array
└── reference/
    └── act-1-single-file.html        # Original single-file reference kept for comparison

scripts/
├── benchmark_cache.py                # Reproducible cold-vs-warm FanoutCache/GzipDisk benchmark
├── build_single_file                 # Executable offline bundler entry point
└── build_single_file.mjs             # esbuild + base64 woff2 font & WebP fallback inliner
```

### Critical Coupling & Invariants

1. **Render & update order (`src/main.js`)**: Every frame executes strictly in this sequence:
   1. `timeline.advance(now)` — interpolates every key in `DEFAULT_STATE`.
   2. `ctStack.update(state, frame)` — **must run first** because it writes `frame.noduleWorldPosition` and `frame.stackRotation`.
   3. `stage.updateNoduleLight(frame.noduleWorldPosition, state.nodule)` — positions the amber key light from `frame.noduleWorldPosition`.
   4. Remaining scene modules (`haystack`, `atmosphere`, `csvStitch`, `huSlice`, `lattice`, `crop`, `speedup`, `splitArc`, `portals`) — `crop.update()` depends on `frame.noduleWorldPosition` and `frame.stackRotation`.
   5. `stage.updateCamera(state, frame.seconds, frame.reducedMotion)` — updates camera position and `lookAt`.
   6. `stage.render()` — runs `EffectComposer` (`RenderPass → UnrealBloomPass → OutputPass`).
2. **Opacity helper rule (`../presentation/shared/materials.js`)**: Every material controlled by `setGroupOpacity(object, value)` must carry `material.userData.baseOpacity`. Use `makeMaterial()` for standard materials; custom `ShaderMaterial` instances (such as `src/scene/huSlice.js`) must set `material.userData.baseOpacity` explicitly.
3. **Shared CT crop canvas (`src/textures/chestCT.js`)**: Beat 06's `cropTexture` is sliced directly from the same clamped chest CT canvas used in Beat 04 (`createCropTexture(clampedCanvas)`) so the extracted volume matches the clamped axial slice.
4. **Complete `DEFAULT_STATE` (`src/config/defaultState.js`)**: The shared timeline interpolates every key present on `tweenTo` (seeded from the act's `defaultState`), so every state property a beat can override must be declared in `DEFAULT_STATE`.

## Content & Integrity Rules

- Follow [../presentation/STORY.md](../presentation/STORY.md): never fabricate numbers, label procedural medical imagery as `illustration`, and keep Acts II and III locked on Beat 09 without claiming metrics.
