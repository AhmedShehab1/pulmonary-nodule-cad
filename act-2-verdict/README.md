# Act II — The Verdict

Interactive Three.js (WebGL) cinematic presentation for **Act II** of the LUNA16 pulmonary nodule CAD pipeline (`subsets 0–5` classifier training and the single locked held-out `subset9` verdict). Reuses the shared presentation engine in `../presentation/shared/` with zero new runtime dependencies.

All on-screen metrics and crops are read dynamically from `../presentation/assets/act-2/` (`runs/`, `curves/`, `crops/act2_crops.json`) — never `crops/manifest.json` — so raw `series_uid` values never enter the browser or offline single-file HTML bundle.

## Running Locally (Dev — Zero Build)

Serve from the **repository root** over HTTP:

```bash
python3 -m http.server 8000
```

Then open `http://localhost:8000/act-2-verdict/` (or jump directly to 1-based beat `N` with `?beat=7`).

## Offline Single-File Build (`file://`)

```bash
npm run build:act-2
```

Outputs `act-2-verdict/dist/act-2.html` (gitignored, `< 8 MB`, zero CDN calls, zero `series_uid` strings, embedded WebP fallback images and `.woff2` fonts).

### Regenerating fallback images

The static WebGL-off fallbacks (`fallback/beat-NN.png`) are canvas-only frames at the 16:10 MacBook presentation size (1512×982 at 2×), captured with reduced motion and with the toast, text scrim and footnote hidden. On a 16:9 screen `object-fit: cover` trims a little from the top and bottom instead of the sides:

```bash
npm run build:act-2
node scripts/capture_act_frames.mjs --html act-2-verdict/dist/act-2.html --out act-2-verdict/fallback --mode fallback --size 1512x982 --dpr 2
npm run build:act-2   # re-embed the new fallbacks
```

`--mode review` keeps the text overlay (toast still hidden) for before/after review screenshots; `--no-webgl` checks the static fallback path.

**Presenting:** run fullscreen on the MacBook (`⌃⌘F` in Chrome). `npm run test:act-2` checks layout at 1512×982, 1440×900 and windowed 1512×860 (all at 2×) plus 1920×1080 and 1280×720.

## Controls

| Input | Action |
| --- | --- |
| `→`, `Space`, or click outside overlays | Next beat |
| `←` | Previous beat |
| `N` | Toggle speaker notes |
| `G` | Toggle beat overview grid |
| `M` | Toggle reduced motion (`prefers-reduced-motion` also honored) |
| `?` | Toggle keyboard shortcuts overlay |
| `Esc` | Close overlays |
| `?beat=N` | Jump directly to 1-based beat `1..9` |

## Beats

| # | Title | Primary Data Source |
| --- | --- | --- |
| 01 | Title | `crops/beat07_protagonist_crop_atlas.png`, winner `run_summary.json` (`config.conv_channels` → `NoduleClassifier3D` param count) |
| 02 | The Accuracy Trap | `unbalanced_baseline_s1/{run_summary,eval_val}.json` |
| 03 | Balance Alone | `balanced_only_s1/{run_summary,eval_val}.json`, `curves/2026-12-12_21.21.10_balanced_only_s1.json` |
| 04 | Augmentation | `balanced_aug_nonoise_{s1,s2}`, `balanced_aug_{s1,s2}`, `balanced_aug_nonoise_e30_s1`, protagonist crop atlas |
| 05 | Small Data Misled Us | `subset0` pilot (labeled *"pilot, not recorded"*) vs four `subsets 0–5` `eval_val.json` files |
| 06 | The Honest Cost | Winner `eval_val.json` & `eval_test.json` (`froc`, `at_chosen_threshold`) |
| 07 | The Held-Out Verdict | Winner `eval_test.json`, `crops/act2_crops.json`, `crops/beat07_protagonist_crop_atlas.png` |
| 08 | What It Missed | Winner `eval_test.json`, `crops/act2_crops.json`, `crops/beat08_failure_crop_atlas.png` |
| 09 | Handoff | Winner `eval_test.json`; credits & disclaimer (`Research prototype, not a diagnostic tool.`) |
