import { CT_SIZE, LUNGS, NODULE_PIXEL } from '../config/constants.js';
import { createCanvas, createCanvasTexture } from '../../../presentation/shared/materials.js';

const RAW_ARTIFACT_HOTSPOTS = [
  [256, 362, 1],
  [338, 196, 1.3],
  [68, 262, 0.7],
  [444, 262, 0.7],
  [256, 122, 0.8],
];

const FOV_CORNERS = [
  [0, 0],
  [CT_SIZE, 0],
  [0, CT_SIZE],
  [CT_SIZE, CT_SIZE],
];

function createLungPath() {
  const path = new Path2D();
  LUNGS.forEach((lung) => {
    const lobe = new Path2D();
    lobe.ellipse(lung.centerX, 250, 72, 112, lung.rotation, 0, Math.PI * 2);
    path.addPath(lobe);
  });
  return path;
}

const lungPath = createLungPath();

function fillEllipse(context, { centerX, centerY, radiusX, radiusY, fill, rotation = 0 }) {
  context.fillStyle = fill;
  context.beginPath();
  context.ellipse(centerX, centerY, radiusX, radiusY, rotation, 0, Math.PI * 2);
  context.fill();
}

function paintVesselBranch(context, { startX, startY, angle, length, lineWidth, depth }) {
  if (depth === 0) {
    return;
  }
  const endX = startX + Math.cos(angle) * length;
  const endY = startY + Math.sin(angle) * length;
  context.lineWidth = lineWidth;
  context.beginPath();
  context.moveTo(startX, startY);
  context.lineTo(endX, endY);
  context.stroke();

  for (const turn of [-0.5, 0.45]) {
    paintVesselBranch(context, {
      startX: endX,
      startY: endY,
      angle: angle + turn + (Math.random() - 0.5) * 0.3,
      length: length * 0.72,
      lineWidth: lineWidth * 0.7,
      depth: depth - 1,
    });
  }
}

function paintLungVessels(context) {
  context.save();
  context.clip(lungPath);
  context.strokeStyle = 'rgba(125,131,143,.8)';
  context.lineCap = 'round';
  LUNGS.forEach((lung) => {
    for (let branchIndex = 0; branchIndex < 5; branchIndex++) {
      paintVesselBranch(context, {
        startX: lung.hilumX,
        startY: 262,
        angle: lung.hilumAngle + (branchIndex - 2) * 0.45,
        length: 58,
        lineWidth: 5,
        depth: 5,
      });
    }
  });
  for (let dotIndex = 0; dotIndex < 320; dotIndex++) {
    const dotX = Math.random() * CT_SIZE;
    const dotY = 130 + Math.random() * 240;
    if (!context.isPointInPath(lungPath, dotX, dotY)) {
      continue;
    }
    context.fillStyle = `rgba(150,156,168,${0.3 + Math.random() * 0.4})`;
    context.beginPath();
    context.arc(dotX, dotY, 0.7 + Math.random() * 1.6, 0, Math.PI * 2);
    context.fill();
  }
  context.restore();
}

function paintBoneStructures(context, boneColor, marrowColor) {
  for (let angle = 0; angle < Math.PI * 2; angle += Math.PI / 9) {
    if (Math.abs(Math.sin(angle)) > 0.93) {
      continue;
    }
    const ribX = 256 + Math.cos(angle) * 188;
    const ribY = 262 + Math.sin(angle) * 138;
    fillEllipse(context, { centerX: ribX, centerY: ribY, radiusX: 12, radiusY: 6.5, fill: boneColor, rotation: angle });
    fillEllipse(context, { centerX: ribX, centerY: ribY, radiusX: 6, radiusY: 2.8, fill: marrowColor, rotation: angle });
  }
  context.fillStyle = boneColor;
  context.fillRect(234, 116, 44, 12); // sternum
  fillEllipse(context, { centerX: 256, centerY: 362, radiusX: 30, radiusY: 24, fill: boneColor }); // vertebral body
  fillEllipse(context, { centerX: 256, centerY: 362, radiusX: 17, radiusY: 13, fill: marrowColor });
  fillEllipse(context, { centerX: 256, centerY: 392, radiusX: 12, radiusY: 11, fill: '#14171c' }); // spinal canal
  fillEllipse(context, { centerX: 256, centerY: 424, radiusX: 8, radiusY: 22, fill: boneColor }); // spinous process
  fillEllipse(context, { centerX: 214, centerY: 384, radiusX: 20, radiusY: 6, fill: boneColor, rotation: -0.3 });
  fillEllipse(context, { centerX: 298, centerY: 384, radiusX: 20, radiusY: 6, fill: boneColor, rotation: 0.3 });
}

function paintNodule(context, showAnnotationRing) {
  const { pixelX, pixelY } = NODULE_PIXEL; // ≈ 7 mm, spiculated
  context.fillStyle = '#dfe3ea';
  context.beginPath();
  context.arc(pixelX, pixelY, 5.5, 0, Math.PI * 2);
  context.fill();

  context.strokeStyle = 'rgba(220,225,235,.85)';
  context.lineWidth = 1.4;
  for (let spiculeIndex = 0; spiculeIndex < 11; spiculeIndex++) {
    const angle = (spiculeIndex / 11) * Math.PI * 2 + Math.random() * 0.3;
    const reach = 10 + Math.random() * 7;
    context.beginPath();
    context.moveTo(pixelX + Math.cos(angle) * 4, pixelY + Math.sin(angle) * 4);
    context.lineTo(pixelX + Math.cos(angle) * reach, pixelY + Math.sin(angle) * reach);
    context.stroke();
  }

  if (showAnnotationRing) {
    context.strokeStyle = 'rgba(255,176,46,.9)';
    context.lineWidth = 2;
    context.beginPath();
    context.arc(pixelX, pixelY, 17, 0, Math.PI * 2);
    context.stroke();
  }
}

function paintHotspotStreaks(context, spotX, spotY, strength) {
  const halo = context.createRadialGradient(spotX, spotY, 0, spotX, spotY, 110);
  halo.addColorStop(0, `rgba(255,255,255,${0.55 * strength})`);
  halo.addColorStop(1, 'rgba(255,255,255,0)');
  context.fillStyle = halo;
  context.fillRect(spotX - 110, spotY - 110, 220, 220);

  for (let streakIndex = 0; streakIndex < 26; streakIndex++) {
    const angle = Math.random() * Math.PI * 2;
    const length = 140 + Math.random() * 170;
    const endX = spotX + Math.cos(angle) * length;
    const endY = spotY + Math.sin(angle) * length;
    const streak = context.createLinearGradient(spotX, spotY, endX, endY);
    streak.addColorStop(0, `rgba(255,255,255,${0.8 * strength})`);
    streak.addColorStop(1, 'rgba(255,255,255,0)');
    context.strokeStyle = streak;
    context.lineWidth = 0.8 + Math.random() * 1.4;
    context.beginPath();
    context.moveTo(spotX, spotY);
    context.lineTo(endX, endY);
    context.stroke();
  }
}

function paintOutOfFovCorners(context) {
  context.fillStyle = '#a9b9f2';
  context.beginPath();
  context.rect(0, 0, CT_SIZE, CT_SIZE);
  context.arc(256, 256, 246, 0, Math.PI * 2, true);
  context.fill('evenodd'); // < −1000 HU corners

  context.strokeStyle = 'rgba(210,225,255,.5)';
  context.lineWidth = 2;
  for (const [cornerX, cornerY] of FOV_CORNERS) {
    for (let radius = 30; radius < 130; radius += 14) {
      context.beginPath();
      context.arc(cornerX, cornerY, radius, 0, Math.PI * 2);
      context.stroke();
    }
  }
}

function paintRawArtifacts(context) {
  fillEllipse(context, { centerX: 338, centerY: 196, radiusX: 6, radiusY: 6, fill: '#fff' }); // metal clip
  context.globalCompositeOperation = 'lighter';
  for (const [spotX, spotY, strength] of RAW_ARTIFACT_HOTSPOTS) {
    paintHotspotStreaks(context, spotX, spotY, strength);
  }
  context.globalCompositeOperation = 'source-over';
  paintOutOfFovCorners(context);
}

function applyPartialVolumeBlur(canvas, context) {
  if (!('filter' in context)) {
    return;
  }
  const copy = createCanvas(CT_SIZE);
  copy.getContext('2d').drawImage(canvas, 0, 0);
  context.clearRect(0, 0, CT_SIZE, CT_SIZE);
  context.filter = 'blur(0.8px)';
  context.drawImage(copy, 0, 0);
  context.filter = 'none';
}

function applyScannerGrain(context, strength) {
  const image = context.getImageData(0, 0, CT_SIZE, CT_SIZE);
  const pixels = image.data;
  for (let pixelOffset = 0; pixelOffset < pixels.length; pixelOffset += 4) {
    const grain = (Math.random() + Math.random() - 1) * strength;
    pixels[pixelOffset] += grain;
    pixels[pixelOffset + 1] += grain;
    pixels[pixelOffset + 2] += grain;
  }
  context.putImageData(image, 0, 0);
}

function applyGantryFeather(context) {
  const feather = context.createRadialGradient(256, 256, 0, 256, 256, 256);
  feather.addColorStop(0, 'rgba(0,0,0,1)');
  feather.addColorStop(0.82, 'rgba(0,0,0,1)');
  feather.addColorStop(1, 'rgba(0,0,0,0)');
  context.globalCompositeOperation = 'destination-in';
  context.fillStyle = feather;
  context.fillRect(0, 0, CT_SIZE, CT_SIZE);
  context.globalCompositeOperation = 'source-over';
}

function paintThoraxAnatomy(context) {
  context.fillStyle = '#000';
  context.fillRect(0, 0, CT_SIZE, CT_SIZE);
  fillEllipse(context, { centerX: 256, centerY: 262, radiusX: 206, radiusY: 156, fill: '#3b3f47' }); // subcutaneous fat
  fillEllipse(context, { centerX: 256, centerY: 262, radiusX: 194, radiusY: 144, fill: '#686d77' }); // chest wall / soft tissue

  LUNGS.forEach((lung) => {
    const parenchyma = context.createRadialGradient(lung.centerX, 250, 10, lung.centerX, 250, 115);
    parenchyma.addColorStop(0, '#15181e');
    parenchyma.addColorStop(1, '#050608');
    fillEllipse(context, {
      centerX: lung.centerX,
      centerY: 250,
      radiusX: 72,
      radiusY: 112,
      fill: parenchyma,
      rotation: lung.rotation,
    });
  });

  fillEllipse(context, { centerX: 262, centerY: 276, radiusX: 60, radiusY: 58, fill: '#868b95' }); // heart
  fillEllipse(context, { centerX: 236, centerY: 236, radiusX: 17, radiusY: 17, fill: '#9aa0aa' }); // aorta
}

/**
 * Procedurally paints a 512×512 axial chest CT canvas.
 *
 * @param {{ isRaw: boolean, withNodule: boolean }} options
 * @returns {HTMLCanvasElement}
 */
export function createChestCanvas({ isRaw, withNodule }) {
  const canvas = createCanvas(CT_SIZE);
  const context = canvas.getContext('2d');
  const boneColor = isRaw ? '#ffffff' : '#b4b9c4';
  const marrowColor = isRaw ? '#d8dce6' : '#868b95';

  paintThoraxAnatomy(context);
  paintLungVessels(context);
  paintBoneStructures(context, boneColor, marrowColor);
  if (withNodule) {
    paintNodule(context, !isRaw);
  }
  if (isRaw) {
    paintRawArtifacts(context);
  }
  applyPartialVolumeBlur(canvas, context);
  applyScannerGrain(context, isRaw ? 22 : 16);
  if (!isRaw) {
    applyGantryFeather(context); // feathered circular gantry FOV
  }
  return canvas;
}

/**
 * Slices a 96×96 patch centered on `NODULE_PIXEL` from a clamped CT canvas so
 * Beat 06's surgical crop visually matches Beat 04's clamped slice.
 *
 * @param {HTMLCanvasElement} clampedCanvas
 * @returns {THREE.CanvasTexture}
 */
export function createCropTexture(clampedCanvas) {
  const canvas = createCanvas(96);
  canvas.getContext('2d').drawImage(
    clampedCanvas,
    NODULE_PIXEL.pixelX - 48,
    NODULE_PIXEL.pixelY - 48,
    96,
    96,
    0,
    0,
    96,
    96,
  );
  return createCanvasTexture(canvas);
}

/**
 * Generates the four procedural chest CT textures shared across the scenes.
 */
export function createChestTextures() {
  const clampedCanvas = createChestCanvas({ isRaw: false, withNodule: true });
  const rawTexture = createCanvasTexture(createChestCanvas({ isRaw: true, withNodule: true }));
  const clampedTexture = createCanvasTexture(clampedCanvas);
  const stackTexture = createCanvasTexture(createChestCanvas({ isRaw: false, withNodule: false }));
  const cropTexture = createCropTexture(clampedCanvas);
  return { rawTexture, clampedTexture, stackTexture, cropTexture, clampedCanvas };
}
