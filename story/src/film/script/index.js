import { createSpace } from '../sets/chest.js';
import { pointOnSheet } from '../sets/plates.js';
import { dataScenes } from './data.js';
import { huntScenes } from './hunt.js';
import { judgeScenes } from './judge.js';
import { planScene, scoutScenes } from './scout.js';

/** Flattens the scenes into the list of beats the director plays. */
export function createScript(assets) {
  const { scan, film } = assets.json;
  const space = createSpace(scan);
  const center = scan.nodule.center_irc;
  const place = { space, hero: space.fromVoxel(center), sheetPoint: pointOnSheet({ films: film.films, scan }, center) };
  const scenes = [
    ...huntScenes(assets, place), planScene(assets), ...dataScenes(assets, place), ...judgeScenes(assets), ...scoutScenes(assets, place),
  ];
  const beats = scenes.flatMap((scene, sceneIndex) =>
    scene.beats.map((beat, i) => ({
      set: scene.set, enter: i === 0 ? scene.enter : undefined, scene: scene.id, sceneIndex, sceneName: scene.name, part: i, ...beat,
    })),
  );
  return { scenes, beats };
}
