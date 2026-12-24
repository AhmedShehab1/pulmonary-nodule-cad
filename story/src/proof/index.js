import { classifierProofs } from './classifier.js';
import { dataProofs } from './data.js';
import { createDiagram, LOGICAL } from './diagram.js';
import { huntProofs } from './hunt.js';
import { segmentationProofs } from './segmentation.js';

const SETTLED_SECONDS = 90;
const PORTRAIT_RATIO = 1.1;

/** Where the 1000 x 900 diagram sits: right of the text, or above it on a narrow screen. */
function layoutRegion(width, height) {
  const portrait = width / height < PORTRAIT_RATIO;
  const box = portrait
    ? { x: 0.04 * width, y: 0.03 * height, w: 0.92 * width, h: 0.52 * height }
    : { x: 0.37 * width, y: 0.06 * height, w: 0.6 * width, h: 0.88 * height };
  const scale = Math.min(box.w / LOGICAL.width, box.h / LOGICAL.height);
  return { x: box.x + (box.w - LOGICAL.width * scale) / 2, y: box.y + (box.h - LOGICAL.height * scale) / 2, scale };
}

/**
 * The layer behind every scene: one diagram with the real numbers, and an explanation long
 * enough to be read alone. `open(ids)` shows the first one, `step` walks through the rest.
 */
export function createProof({ root, assets, isReduced }) {
  const proofs = new Map([...huntProofs(assets), ...dataProofs(assets), ...classifierProofs(assets), ...segmentationProofs(assets)].map((proof) => [proof.id, proof]));
  root.innerHTML = '<canvas></canvas><div class="proof-text"><h2></h2><p class="proof-body"></p><p class="proof-detail"></p></div><p class="proof-foot"></p>';
  const [title, body, detail, foot] = ['h2', '.proof-body', '.proof-detail', '.proof-foot'].map((selector) => root.querySelector(selector));
  const diagram = createDiagram(root.querySelector('canvas'));
  let list = [];
  let at = 0;
  let start = 0;
  let scroll = 0;

  const current = () => proofs.get(list[at]);

  function resize() {
    diagram.resize(window.innerWidth, window.innerHeight, layoutRegion(window.innerWidth, window.innerHeight));
  }

  function show(index) {
    at = index;
    start = performance.now();
    scroll = 0;
    const proof = current();
    title.innerHTML = proof.headline;
    body.innerHTML = proof.subtitle;
    detail.innerHTML = proof.metric || '';
    foot.textContent = [list.length > 1 ? `${at + 1} of ${list.length}, press D for the next` : '', proof.footnote].filter(Boolean).join('. ');
    root.querySelector('.proof-text').scrollTop = 0;
  }

  function open(ids) {
    list = ids.filter((id) => proofs.has(id));
    if (!list.length) {
      return false;
    }
    root.classList.add('on');
    show(0);
    return true;
  }

  function close() {
    root.classList.remove('on');
  }

  /** Next diagram of this scene; closes after the last. */
  function step() {
    if (at + 1 < list.length) {
      show(at + 1);
    } else {
      close();
    }
  }

  function frame(now) {
    diagram.clear();
    diagram.begin(1);
    current().draw(diagram, isReduced() ? SETTLED_SECONDS : (now - start) / 1000, { scroll });
  }

  window.addEventListener('resize', resize);
  resize();
  return {
    ids: [...proofs.keys()], open, close, step, frame,
    isOpen: () => root.classList.contains('on'),
    notes: () => current().notes,
    scroll: (delta) => { scroll += delta; },
  };
}
