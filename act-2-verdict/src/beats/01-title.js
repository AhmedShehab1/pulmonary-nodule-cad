export function createBeat01(m) {
  const { convChannels, paramCount, breakdown } = m.model;
  return {
    shortTitle: 'Title',
    headline: 'Act II — The Verdict',
    subtitle: 'One question per candidate: nodule or not?',
    metric: `NoduleClassifier3D · ${paramCount.toLocaleString('en-US')} trainable parameters`,
    state: {
      protagCube: 1,
      cubeX: 0,
      cubeY: 0.72,
      cubeZ: 0,
      cubeScale: 1.12,
      brackets: 0.78,
      noduleGlow: 0.45,
      orbit: 1,
    },
    camera: [0, 0.75, 6.9],
    lookAt: [0, 0.12, 0],
    notes:
      `<b>The model.</b> Every Act I <code>(1, 32, 48, 48)</code> candidate tensor enters <code>NoduleClassifier3D</code> and exits with a single probability score: nodule or not.<br>` +
      `<b>Parameter count (${paramCount.toLocaleString('en-US')}).</b> Because <code>run_summary.json</code> records <code>config.conv_channels = ${convChannels}</code> rather than a pre-summed parameter field, this count is computed directly from <code>NoduleClassifier3D(conv_channels=${convChannels})</code>: <code>BatchNorm3d(1)</code> (${breakdown.tailBatchNorm}) + four dual-<code>3×3×3</code> <code>Conv3dBlock</code> stages <code>1→${convChannels}→${convChannels * 2}→${convChannels * 4}→${convChannels * 8}</code> (${breakdown.backbone.toLocaleString('en-US')}) + <code>Linear(${breakdown.flatFeatures}, 2)</code> (${breakdown.headLinear.toLocaleString('en-US')}).<br>` +
      `<b>Protagonist cube.</b> Real 8-slice maximum intensity projection (MIP) from <code>beat07_protagonist_crop_atlas.png</code>.`,
  };
}
