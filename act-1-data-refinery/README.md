# Act I — The Data Refinery

Interactive Three.js (WebGL) cinematic presentation for **Act I** of the LUNA16 pulmonary nodule CAD pipeline (`888` CT scans → `(1, 32, 48, 48)` float32 candidate tensors). Built with zero-build native ES modules and pinned to Three.js `0.187.0` via jsDelivr (`importmap` in `index.html`).

## Running Locally

Native ES modules (`<script type="module">`) are blocked by browser CORS policies over `file://`. Always serve this directory over HTTP:

```bash
# Option 1 — Python 3 (built in)
python3 -m http.server 8000 --directory act-1-data-refinery

# Option 2 — Node / npx
npx serve act-1-data-refinery
```

Then open `http://localhost:8000/` (or the port printed by `npx serve`).

> An untouched single-file baseline (with the framing/camera parity checklist applied) is kept at `reference/act-1-single-file.html` for side-by-side comparison.

## Controls

| Input | Action |
| --- | --- |
| `→`, `Space`, or click anywhere outside `#grid`, `#notes`, `#help` | Advance to next beat |
| `←` | Return to previous beat |
| `N` | Toggle speaker notes drawer |
| `G` | Toggle beat overview grid |
| `?` | Toggle keyboard shortcuts overlay |
| `Esc` | Close overview grid and help overlays |

Additional UX behaviors:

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
| 07 | The 50× Speedup Engine | Pay the cost once. |
| 08 | Strided Validation Split | Hold some out. |
| 09 | The Three-Act Cliffhanger | Act I is lit. |

## Architecture Overview

```text
act-1-data-refinery/
├── index.html                        # Markup, Google Fonts, importmap (three@0.187.0), loads src/main.js
├── styles/
│   └── main.css                      # Scrim, typography, safe-area insets, overlays, idle cursor
├── src/
│   ├── main.js                       # Wires engine, textures, scene modules, beats; owns rAF render loop
│   ├── config/
│   │   ├── constants.js              # Palette, CT geometry, scene dimensions, timing constants
│   │   └── defaultState.js           # Complete DEFAULT_STATE schema for timeline tweening
│   ├── engine/
│   │   ├── stage.js                  # WebGLRenderer, EffectComposer, UnrealBloomPass, fog, lights, camera, resize
│   │   ├── atmosphere.js             # Starfield and ambient dust layers
│   │   ├── materials.js              # makeMaterial, setGroupOpacity, createLabel, createEdges, createGlassBox, glowTexture
│   │   ├── math.js                   # lerp and cubic ease-in-out curve
│   │   ├── timeline.js               # Beat navigation, cubic tweening, delayed state transitions
│   │   ├── overlay.js                # Typography scrim, speaker notes, overview grid, help, toast
│   │   └── input.js                  # Click navigation, keyboard shortcuts, idle cursor
│   ├── textures/
│   │   └── chestCT.js                # Procedural 512×512 chest CT painters (raw, clamped, stack, 96×96 crop)
│   ├── shaders/
│   │   └── huSlice.js                # Hounsfield sweep GLSL vertex and fragment shaders
│   ├── scene/                        # Independent scene modules exporting createX() -> { group, update(state, frame) }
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
    └── act-1-single-file.html        # Single-file reference kept for visual parity checks
```

### Critical Coupling & Invariants

1. **Render & update order (`src/main.js`)**: Every frame executes strictly in this sequence:
   1. `timeline.advance(now)` — interpolates every key in `DEFAULT_STATE`.
   2. `ctStack.update(state, frame)` — **must run first** because it writes `frame.noduleWorldPosition` and `frame.stackRotation`.
   3. `stage.updateNoduleLight(frame.noduleWorldPosition, state.nodule)` — positions the amber key light from `frame.noduleWorldPosition`.
   4. Remaining scene modules (`haystack`, `atmosphere`, `csvStitch`, `huSlice`, `lattice`, `crop`, `speedup`, `splitArc`, `portals`) — `crop.update()` depends on `frame.noduleWorldPosition` and `frame.stackRotation`.
   5. `stage.updateCamera(state, frame.seconds)` — updates camera position and `lookAt`.
   6. `stage.render()` — runs `EffectComposer` (`RenderPass → UnrealBloomPass → OutputPass`).
2. **Opacity helper rule (`src/engine/materials.js`)**: Every material controlled by `setGroupOpacity(object, value)` must carry `material.userData.baseOpacity`. Use `makeMaterial()` for standard materials; custom `ShaderMaterial` instances (such as `src/scene/huSlice.js`) must set `material.userData.baseOpacity` explicitly.
3. **Shared CT crop canvas (`src/textures/chestCT.js`)**: Beat 06's `cropTexture` is sliced directly from the same clamped chest CT canvas used in Beat 04 (`createCropTexture(clampedCanvas)`) so the extracted volume matches the clamped axial slice.
4. **Complete `DEFAULT_STATE` (`src/config/defaultState.js`)**: The timeline tween interpolates every key present on `tweenTo` (seeded from `DEFAULT_STATE`), so every state property a beat can override must be declared in `DEFAULT_STATE`.

## Adding a Beat

1. Create a new module in `src/beats/` (for example, `10-my-beat.js`) with a default export matching the beat shape:

   ```js
   export default {
     shortTitle: 'Short Grid Title',
     headline: 'Main serif headline.',
     subtitle: 'Secondary explanation line.',
     metric: 'Monospace metric or formula',
     footnote: 'Optional bottom caveat.',
     state: { /* keys declared in src/config/defaultState.js */ },
     camera: [0, 0, 6.8],
     lookAt: [0, -0.65, 0], // optional; defaults to DEFAULT_LOOK_AT
     durationMs: 1600,      // optional; defaults to DEFAULT_TWEEN_DURATION_MS
     delayed: [
       { delayMs: 1200, state: { /* secondary state keys */ }, durationMs: 1600 },
     ],
     notes: `<b>Section.</b> Audited LUNA16 speaker notes HTML.`,
   };
   ```

2. Import and append the beat in `src/beats/index.js`. The `01 / NN` counter and overview grid buttons update automatically from `BEATS.length`.

## Adding a Scene Object

1. Add any new tweenable channels (with resting defaults, typically `0`) to `src/config/defaultState.js`.
2. Create `src/scene/<yourScene>.js` exporting `create<YourScene>(dependencies)` returning `{ group, update(state, frame) }`. Build all fadeable materials with `makeMaterial()` (or set `material.userData.baseOpacity` manually for shaders) and fade the group with `setGroupOpacity(group, state.<channel>)`.
3. Instantiate the module in `src/main.js`, add `yourScene.group` to `stage.scene`, and include `yourScene` in `downstreamScenes` (after `ctStack.update`).
4. Drive the new state key(s) from one or more beat modules in `src/beats/`.

## Content Rule

- **Speaker notes are audited technical documentation.** Keep all notes strictly faithful to the LUNA16 data pipeline documentation (`<b>`, `<code>`, `<br>`, `<i>` tags and typographic punctuation preserved verbatim).
- **Never fabricate results.** Do not add accuracies, ROC/FROC curves, loss curves, or training metrics anywhere in Act I. Act II (Classification) and Act III (Full-CT Segmentation) remain dimmed, locked portals on the final beat.
