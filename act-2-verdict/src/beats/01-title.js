export function createBeat01(m, textures = {}) {
  const base = {
    shortTitle: 'Title',
    headline: 'Act II — The Verdict',
    subtitle: 'One question per candidate: nodule or not?',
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
    camera: [0, 0.72, 6.9],
    lookAt: [0, 0.12, 0],
  };

  if (!m.model.available) {
    return {
      ...base,
      dataMissing: true,
      metric: 'data missing',
      notes:
        '<b>Data missing.</b> Failed to load winner <code>run_summary.json</code> or <code>crops/act2_crops.json</code>; no fallback parameter count is substituted.',
    };
  }

  const { convChannels, paramCount, breakdown, inputShape } = m.model;
  const [depth, height, width] = inputShape;
  const imgMissing = Boolean(textures.protagonistMissing);
  const metricText = `NoduleClassifier3D · ${paramCount.toLocaleString('en-US')} trainable parameters`;
  return {
    ...base,
    dataMissing: imgMissing,
    metric: imgMissing ? `${metricText} · crop image: data missing` : metricText,
    notes:
      `<b>The model.</b> Every Act I <code>(1, ${depth}, ${height}, ${width})</code> candidate tensor enters <code>NoduleClassifier3D</code> and exits with a single probability score: nodule or not.<br>` +
      `<b>Parameter count (${paramCount.toLocaleString('en-US')}).</b> Because <code>run_summary.json</code> records <code>config.conv_channels = ${convChannels}</code> rather than a pre-summed parameter field, this count is computed directly from <code>NoduleClassifier3D(conv_channels=${convChannels})</code>: <code>BatchNorm3d(1)</code> (${breakdown.tailBatchNorm}) + four dual-<code>3×3×3</code> <code>Conv3dBlock</code> stages <code>1→${convChannels}→${convChannels * 2}→${convChannels * 4}→${convChannels * 8}</code> (${breakdown.backbone.toLocaleString('en-US')}) + <code>Linear(${breakdown.flatFeatures}, 2)</code> (${breakdown.headLinear.toLocaleString('en-US')}), cross-checked against the training log value <code>trainable_params=${paramCount}</code> emitted by <code>ClassifierTrainingApp</code>.<br>` +
      `<b>Protagonist cube.</b> Real 8-slice maximum intensity projection (MIP) from <code>beat07_protagonist_crop_atlas.png</code>.`,
  };
}
