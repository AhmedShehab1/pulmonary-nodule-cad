# The story deck

A browser presentation that follows one real nodule through the whole project, from the raw CT scan to the final test. 27 scenes in five chapters: the hunt, the data, the judge (3D classifier), the scout (U-Net), the exam.

## Present it

```bash
npm install
npm run build:story
open story/dist/index.html
```

The built file is self-contained: no server, no internet. Use Chrome in full screen (`Ctrl` `Cmd` `F`).

| Key | What it does |
| --- | --- |
| Right arrow, Space, click | Next scene |
| Left arrow | Previous scene |
| `N` | Speaker notes, with the details to say out loud and where they live in the code |
| `G` | All scenes, to jump during questions |
| Up and down arrows, mouse wheel | Scroll through the CT in "Can you find it?" |
| `M` | Reduced motion: every scene appears finished |

Add `?beat=12` to the address to open a scene directly.

## Change it

Serve the repository root (`python3 -m http.server 8000`) and open `http://localhost:8000/story/`. No build step is needed while editing.

- `assets.json` lists every data file the deck reads. Numbers on screen come from these files only.
- `src/beats/` holds the scenes. Each scene is text, speaker notes, a camera position and a `draw` function in a 1000 x 900 space.
- `src/engine/volume.js` draws the real scan. `src/engine/diagram.js` and `charts.js` draw everything else.
- `npm run test:story` checks the built file at six screen sizes.

After changing a scene, refresh the images shown when WebGL is not available:

```bash
npm run build:story
node scripts/capture_act_frames.mjs --html story/dist/index.html --out story/fallback --mode fallback --size 1512x982
npm run build:story
```

## Where the pictures come from

| Script | Output in `presentation/assets/story/` |
| --- | --- |
| `scripts/export_story_volume.py` | The scan, its slices, the nodule box, `scan.json` |
| `scripts/export_story_nodules.py` | A CT tile for every validation and test nodule |
| `scripts/export_story_activations.py` | What both networks compute on our nodule |
| `scripts/evaluate_joined_system.py` | `joined_val.json`, `joined_test.json` |
