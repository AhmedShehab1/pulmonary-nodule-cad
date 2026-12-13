export function createBeat04(m) {
  const a = m.aug;
  const scalePct = Math.round(a.scale * 100);
  const offsetPct = Math.round(a.offset * 100);
  return {
    shortTitle: 'Augmentation',
    headline: 'Every epoch sees a new patch.',
    subtitle: `3D flips, rotations, ±${scalePct}% scale, and ±${offsetPct}% offset lift both no-noise seeds to ${a.nonoiseS1} of ${a.total} nodules.`,
    metric: `${a.nonoiseS1} / ${a.total} nodules (both seeds)`,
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
      ringsX: 2.15,
      ringsY: 0.85,
      ringsScale: 0.56,
      orbit: 0.35,
    },
    camera: [0, 0.72, 7.5],
    lookAt: [0, 0.16, 0],
    notes:
      `<b>Generalization.</b> Enabling 3D augmentation without Gaussian noise (<code>flip=${a.flip}</code>, <code>rotate=${a.rotate}</code>, <code>scale=${a.scale}</code>, <code>offset=${a.offset}</code> from <code>${a.runNames.nonoiseS1}/run_summary.json</code>) raises validation recall to <code>${a.nonoiseS1} / ${a.total}</code> on seed 1 and <code>${a.nonoiseS2} / ${a.total}</code> on seed 2 (candidate recall <code>${a.nonoiseS1CandRecall.toFixed(3)}</code> on both; V2 ceiling ${a.v2Ceiling}).<br>` +
      `<b>Noise ablation &amp; plateau.</b> Adding <code>${a.noiseHu.toFixed(0)}</code> HU Gaussian noise drops validation recall to <code>${a.noiseS1} / ${a.total}</code> (seed 1) and <code>${a.noiseS2} / ${a.total}</code> (seed 2). Extending no-noise training to <code>${a.e30Epochs}</code> epochs plateaus at best epoch <code>${a.e30BestEpoch}</code> with <code>${a.e30Found} / ${a.total}</code> nodules (<code>${a.runNames.winner}</code>) — only +1 nodule over 15 epochs.`,
  };
}
