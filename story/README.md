# The story deck

A browser film about one real patient. It follows a single 6.4 mm nodule from the raw CT scan to the final test of the finished system, and it is rendered live from the scan itself.

It has two layers:

- **The film** is what the room sees: full-screen places, a few words, a camera that keeps moving.
- **The proof** is one key away. Press `D` in a scene and the diagram with the real numbers opens over it. Use it for questions.

Nothing in it is an illustration. Rooms, light and colour are staging. Every slice, height, light, position, count and time is recorded data from this project.

## Present it

```bash
npm install
npm run build:story
open story/dist/index.html
```

The built file is self-contained: no server and no internet needed. Chrome in full screen (`F`, or `Ctrl` `Cmd` `F`) is the safest choice for a talk. It was also checked in Firefox and WebKit, the engine of Safari, and on a phone-sized screen. The first seconds prepare all scenes, so nothing stutters later. On a slow computer the picture gets less sharp instead of jerky; a projector that only shows 30 frames per second keeps the full sharpness.

| Key | What it does |
| --- | --- |
| Right arrow, Space, click | Next |
| Left arrow | Back |
| `D` | The details behind this scene. Press again for the next page, Right arrow to return to the film |
| `N` | Speaker notes: what to say, and what people tend to ask |
| `G` | All scenes, to jump during questions |
| `A` | Plays by itself, for visitors or for recording a video |
| `S` | Sound on or off. All sound is made in the browser |
| `F` | Full screen |
| `M` | Reduced motion: every scene appears finished |

Add `#12` to the address to open a scene directly.

**Before a talk**: open the file once on the machine you will use, press Right arrow through all scenes, and decide whether you want the sound.

## On the web

https://ahmedshehab1.github.io/pulmonary-nodule-cad/ shows the same film. It is published by hand: on GitHub, open Actions, **Publish story**, Run workflow.

`npm run build:story` writes this version to `story/dist/site/`: a small first page, with the fonts and the film in files of their own. One large file would get no preview when somebody shares the link, because LinkedIn refuses pages above 3 MB and WhatsApp wants the whole head in the first 300 KB.

Two photographs of the film stand for the page elsewhere, and `npm run stills:story` takes both: `preview.jpg` (scene 1, with larger words) appears next to a shared link, and `icon.png` (the nodule of scene 2 in a bolder ring, brightened) in the browser tab.

## Change it

Serve the repository root (`python3 -m http.server 8000`) and open `http://localhost:8000/story/`. No build step is needed while editing.

| Path | What is in it |
| --- | --- |
| `assets.json` | Every data file the deck may read. Numbers on screen come from these files only; a missing file is an error |
| `src/film/script/` | The words, speaker notes and camera positions of every beat, in order |
| `src/film/sets/` | The eight places: chest, race, archive hall, network, wall, sea, valley, exam |
| `src/film/march.js` | The shader that draws the scan |
| `src/film/director.js` | Camera moves, cuts and transitions |
| `src/proof/` | The diagrams behind the scenes |

A beat is a title, a caption, notes and a `pose`: plain numbers for the camera, light and objects. The director blends from one pose to the next, so changing a shot means changing a few numbers.

After changing something, refresh the stills used by the overview and by browsers without WebGL 2, then run the checks:

```bash
npm run build:story && npm run stills:story && npm run build:story
npm run test:story
```

The storyboard is in [STORYBOARD.md](STORYBOARD.md).

## Where the pictures come from

All in `presentation/assets/story/`:

| Script | Output |
| --- | --- |
| `scripts/export_story_volume.py` | The scan, its slices, the nodule's box, `scan.json` |
| `scripts/export_story_film.py` | Baked light and shadow, the close-up block, the landscape slice |
| `scripts/export_story_nodules.py` | A CT tile for every validation and test nodule |
| `scripts/export_story_archive.py` | One real slice for each scan of the dataset |
| `scripts/export_story_activations.py` | Everything both networks compute on our nodule |
| `scripts/evaluate_joined_system.py` | `joined_val.json`, `joined_test.json` |

Two things in the 3D view are cleaned up for display only, and only there: scanner noise between the vessels, and a loop of bowel plus two motion streaks that are not lung. The networks always saw the untouched scan.
