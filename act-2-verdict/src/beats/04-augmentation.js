export function createBeat04(m, textures = {}) {
  const a = m.aug;
  const framing = {
    shortTitle: 'Augmentation',
    headline: 'Every epoch sees a new patch.',
    camera: [0, 0.72, 7.5],
    lookAt: [0, 0.16, 0],
  };

  if (!a.available) {
    return {
      ...framing,
      dataMissing: true,
      subtitle: 'Augmentation run configuration or validation JSON failed to load; no fallback numbers are substituted.',
      metric: 'data missing',
      state: {
        protagCube: 1,
        cubeX: -2.12,
        cubeY: 0.82,
        cubeZ: 0.15,
        cubeScale: 0.82,
        brackets: 0.55,
        noduleGlow: 0.4,
        ghosts: 1,
        ringsOpacity: 0,
        litRings: 0,
        orbit: 0.35,
      },
      notes: '<b>Data missing.</b> Failed to load augmentation run JSONs under <code>presentation/assets/act-2/runs/</code>.',
    };
  }

  const minScale = (1 - a.scale).toFixed(1);
  const maxScale = (1 + a.scale).toFixed(1);
  const shiftHalfWidthPct = Math.round(a.offset * 100);
  const widthVoxels = m.model.available ? m.model.inputShape[2] : null;
  const voxelShiftText = widthVoxels
    ? ` (≈ ±${(a.offset * (widthVoxels / 2)).toFixed(1)} voxels across a ${widthVoxels}-voxel row/column axis)`
    : '';
  const imgMissing = Boolean(textures.protagonistMissing);
  const baseMetric = `${a.nonoiseS1} / ${a.total} nodules (both seeds)`;

  return {
    ...framing,
    dataMissing: imgMissing,
    subtitle: `3-axis flips, in-plane rotation, ${minScale}–${maxScale}× per-axis scale, and ±${shiftHalfWidthPct}% half-width shift lift both no-noise seeds to ${a.nonoiseS1} of ${a.total} nodules.`,
    metric: imgMissing ? `${baseMetric} · crop image: data missing` : baseMetric,
    state: {
      protagCube: 1,
      cubeX: -2.12,
      cubeY: 0.82,
      cubeZ: 0.15,
      cubeScale: 0.82,
      brackets: 0.55,
      noduleGlow: 0.4,
      ghosts: 1,
      ringsOpacity: 0.95,
      litRings: a.nonoiseS1,
      ringsX: 2.28,
      ringsY: 0.85,
      ringsScale: 0.55,
      orbit: 0.35,
    },
    notes:
      `<b>Exact augmentation behavior (<code>src/pulmonary_cad/data/augmentation.py</code>).</b> From <code>${a.runNames.nonoiseS1}/run_summary.json</code>: <code>augment_flip=${a.flip}</code> mirrors each of the 3 axes independently (p=0.5); <code>augment_rotate=${a.rotate}</code> rotates uniformly (0–2π) in the transverse row/column plane about the slice axis; <code>augment_scale=${a.scale}</code> multiplies each axis’s <code>affine_grid</code> diagonal independently by a uniform factor in <code>[${minScale}, ${maxScale}]</code>; <code>augment_offset=${a.offset}</code> shifts each axis in normalized <code>[-1, 1]</code> <code>affine_grid</code> coordinates by <code>±${shiftHalfWidthPct}%</code> of the axis half-width${voxelShiftText}.<br>` +
      `<b>Generalization &amp; ablation.</b> Both no-noise seeds reach <code>${a.nonoiseS1} / ${a.total}</code> and <code>${a.nonoiseS2} / ${a.total}</code> nodules (candidate recall <code>${a.nonoiseS1CandRecall.toFixed(3)}</code> on both; V2 ceiling ${a.v2Ceiling}). Adding <code>${a.noiseHu.toFixed(0)}</code> HU Gaussian noise drops validation recall to <code>${a.noiseS1} / ${a.total}</code> (seed 1) and <code>${a.noiseS2} / ${a.total}</code> (seed 2). Extending no-noise training to <code>${a.e30Epochs}</code> epochs plateaus at best epoch <code>${a.e30BestEpoch}</code> with <code>${a.e30Found} / ${a.total}</code> nodules (<code>${a.runNames.winner}</code>) — only +1 nodule over 15 epochs.`,
  };
}
