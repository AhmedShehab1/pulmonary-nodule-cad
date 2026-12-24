const REPO_ROOT = '../';

async function fetchJson(path) {
  const response = await fetch(REPO_ROOT + path);
  if (!response.ok) {
    throw new Error(`Missing data file: ${path}`);
  }
  return response.json();
}

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error(`Missing image: ${src.slice(0, 80)}`));
    image.src = src;
  });
}

async function mapEntries(entries, load) {
  const pairs = await Promise.all(Object.entries(entries).map(async ([key, value]) => [key, await load(value)]));
  return Object.fromEntries(pairs);
}

/**
 * Loads every file listed in `assets.json`, or the copies the offline build embedded.
 * Nothing on screen is typed by hand: a missing file is an error, never a default value.
 */
export async function loadAssets() {
  const embedded = window.__EMBEDDED_STORY__;
  if (embedded) {
    return { json: embedded.json, images: await mapEntries(embedded.images, loadImage) };
  }
  const list = await (await fetch('./assets.json')).json();
  const [json, images] = await Promise.all([
    mapEntries(list.json, fetchJson),
    mapEntries(list.images, (path) => loadImage(REPO_ROOT + path)),
  ]);
  return { json, images };
}
