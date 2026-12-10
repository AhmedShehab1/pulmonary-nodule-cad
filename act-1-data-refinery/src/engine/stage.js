import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import {
  AMBER,
  AMBIENT_LIGHT_COLOR,
  CYAN,
  FILL_LIGHT_COLOR,
  FOG_COLOR,
} from '../config/constants.js';

const NODULE_LIGHT_OFFSET = new THREE.Vector3(0.3, 0.3, 0.9);

function createLights(scene) {
  const ambientLight = new THREE.AmbientLight(AMBIENT_LIGHT_COLOR, 1.4);
  const rimLight = new THREE.DirectionalLight(CYAN, 2.4);
  rimLight.position.set(-4, 3, -5);
  const fillLight = new THREE.DirectionalLight(FILL_LIGHT_COLOR, 0.7);
  fillLight.position.set(3, 2, 6);
  const noduleKeyLight = new THREE.PointLight(AMBER, 0, 9, 2);
  scene.add(ambientLight, rimLight, fillLight, noduleKeyLight);
  return { ambientLight, rimLight, fillLight, noduleKeyLight };
}

/**
 * Sets up the WebGL renderer, bloom post-processing chain, scene fog, camera,
 * lighting rig, and viewport resize handling.
 *
 * @param {HTMLCanvasElement} canvas
 */
export function createStage(canvas) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.1;
  renderer.setClearColor(FOG_COLOR);

  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(FOG_COLOR, 0.045);

  const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 200);
  const composer = new EffectComposer(renderer);
  composer.addPass(new RenderPass(scene, camera));
  const bloomPass = new UnrealBloomPass(
    new THREE.Vector2(window.innerWidth, window.innerHeight),
    0.55,
    0.4,
    0.65,
  );
  composer.addPass(bloomPass);
  composer.addPass(new OutputPass());

  const lights = createLights(scene);

  function resize() {
    renderer.setSize(window.innerWidth, window.innerHeight);
    composer.setSize(window.innerWidth, window.innerHeight);
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
  }

  window.addEventListener('resize', resize);
  resize();

  /**
   * Positions and scales the amber point light from the nodule's world coords.
   * Must be called after `ctStack.update()` populates `frame.noduleWorldPosition`.
   *
   * @param {THREE.Vector3} noduleWorldPosition
   * @param {number} noduleOpacity
   */
  function updateNoduleLight(noduleWorldPosition, noduleOpacity) {
    lights.noduleKeyLight.position.copy(noduleWorldPosition).add(NODULE_LIGHT_OFFSET);
    lights.noduleKeyLight.intensity = noduleOpacity * 38;
  }

  function updateCamera(state, seconds) {
    const orbitX = Math.sin(seconds * 0.2) * 1.6 * state.orbit + Math.sin(seconds * 0.13) * 0.06;
    const orbitY = Math.cos(seconds * 0.15) * 0.25 * state.orbit;
    camera.position.set(state.camX + orbitX, state.camY + orbitY, state.camZ);
    camera.lookAt(state.lookX, state.lookY, state.lookZ);
  }

  function render() {
    composer.render();
  }

  return {
    renderer,
    scene,
    camera,
    composer,
    bloomPass,
    lights,
    resize,
    updateNoduleLight,
    updateCamera,
    render,
  };
}
