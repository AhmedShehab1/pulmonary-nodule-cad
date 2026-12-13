import * as THREE from 'three';
import {
  AMBER,
  CYAN,
  GREY,
  HEX_AMBER,
  HEX_CYAN,
  HEX_GREY,
} from '../../../presentation/shared/constants.js';
import {
  createGlassBox,
  createLabel,
  makeMaterial,
  setGroupOpacity,
} from '../../../presentation/shared/materials.js';

const PORTAL_SPECS = [
  { label: 'ACT I · Data Refinery · LIT', portalX: -6, color: AMBER, hexColor: HEX_AMBER, lit: true },
  { label: 'ACT II · The Verdict · LIT', portalX: 0, color: CYAN, hexColor: HEX_CYAN, lit: true },
  { label: 'ACT III · Full-CT Segmentation · locked', portalX: 6, color: GREY, hexColor: HEX_GREY, lit: false },
];

const FRAME_BAR_SPECS = [
  [0, 2.8, 3.68, 0.08],
  [0, -2.8, 3.68, 0.08],
  [-1.8, 0, 0.08, 5.6],
  [1.8, 0, 0.08, 5.6],
];

function appendPortal(group, { label, portalX, color, hexColor, lit }) {
  const strength = lit ? 1 : 0.3;
  const pane = createGlassBox([3.6, 5.6, 0.04], color, 0.05 + 0.14 * strength, {
    fog: false,
    emissiveIntensity: lit ? 0.5 : 0.08,
  });
  pane.position.set(portalX, 0, -14);

  const frameMaterial = makeMaterial(
    THREE.MeshStandardMaterial,
    {
      color,
      metalness: 1,
      roughness: 0.25,
      emissive: color,
      emissiveIntensity: lit ? 1.4 : 0.25,
      fog: false,
    },
    strength,
  );

  FRAME_BAR_SPECS.forEach(([offsetX, offsetY, width, height]) => {
    const bar = new THREE.Mesh(new THREE.BoxGeometry(width, height, 0.1), frameMaterial);
    bar.position.set(portalX + offsetX, offsetY, -14);
    group.add(bar);
  });

  const caption = createLabel(label, hexColor, 4.6, false);
  caption.position.set(portalX, -3.5, -14);
  group.add(pane, caption);
}

/**
 * Beat 09 three-act handoff portals: Act I lit (amber), Act II lit (cyan),
 * Act III dimmed and locked (grey).
 */
export function createPortals() {
  const group = new THREE.Group();
  PORTAL_SPECS.forEach((spec) => appendPortal(group, spec));

  function update(state) {
    setGroupOpacity(group, state.portals);
  }

  return { group, update };
}
