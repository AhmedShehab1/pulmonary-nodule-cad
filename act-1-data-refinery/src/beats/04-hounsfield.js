export default {
  shortTitle: 'Hounsfield Physics',
  headline: 'Clamp the physics.',
  subtitle: 'Bone glare and scanner artifacts out. The nodule stays.',
  metric: 'ct_a.clip(-1000, 1000) → [−1000, +1000] HU',
  footnote: 'Procedural illustration — not a real CT scan.',
  state: { slice: 1 },
  camera: [0, 0, 6.8],
  lookAt: [0, -0.55, 0],
  delayed: [{ delayMs: 1200, state: { sweep: 1 }, durationMs: 3000 }],
  notes: `<b>Ct.__init__</b> loads the .mhd/.raw pair via SimpleITK into a 3D <code>np.float32</code> array (<code>self.hu_a</code>): three spatial axes, one intensity channel (channel dim omitted initially).<br><b>HU.</b> Air −1000 HU (~0 g/cc); water/soft tissue/tumors 0 HU (~1 g/cc); bone ≥ +1000 HU (~2–3 g/cc).<br><b>Clipping</b> <code>ct_a.clip(-1000,1000,ct_a)</code>: below −1000 (scanner out-of-field-of-view markers) → air; above +1000 (dense bone, metal implants) capped — irrelevant to lung nodules and can skew normalization layers like BatchNorm.<br><b>Scale awareness.</b> HU is not linear in g/cc above 0; fine since the model consumes HU directly — keep the [−1000, 1000] range in mind when combining with other channels.<br><i>The slice is a procedural illustration, not a real scan.</i>`,
};
