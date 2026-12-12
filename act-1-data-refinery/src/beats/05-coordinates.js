export default {
  shortTitle: 'Coordinate Alchemy',
  headline: 'Millimeters become indices.',
  subtitle: 'Patient LPS (_xyz) → array (_irc) · e.g. 1.125 × 1.125 × 2.5 mm voxels',
  metric: 'coords_xyz = D · (cri ⊙ vxSize) + origin',
  state: { lattice: 1 },
  camera: [0, 0, 5.5],
  delayed: [{ delayMs: 1400, state: { morph: 1 }, durationMs: 2600 }],
  notes: `<b>Two systems.</b> Patient <code>_xyz</code>: millimeters, LPS (+X Left, +Y Posterior, +Z Superior), scan-independent arbitrary origin, used by the LUNA CSVs. Array <code>_irc</code>: voxel indices (Index, Row, Col), used to slice NumPy/PyTorch arrays.<br><b>Non-cubic voxels.</b> Scans are typically 512×512 (row×col) with 100–250 slices; anisotropic (e.g. 1.125×1.125×2.5 mm), so raw slices look vertically compressed unless scaled when plotted.<br><b>Metadata</b> from .mhd: origin_xyz (GetOrigin), vxSize_xyz (GetSpacing), 3×3 direction_a (GetDirection reshaped).<br><b>Manual conversion</b> avoids keeping the sitk.Image in memory. IRC→XYZ: flip IRC→CRI, scale by voxel sizes, multiply by direction_a (<code>@</code>), add origin. XYZ→IRC: reverse — subtract origin, multiply by D⁻¹, divide by vxSize, round, flip CRI→IRC.`,
};
