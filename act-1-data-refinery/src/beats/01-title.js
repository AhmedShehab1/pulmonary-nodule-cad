export default {
  shortTitle: 'Title',
  headline: 'Act I — The Data Refinery',
  subtitle: 'LUNA16 Pulmonary CT · 888 Scans → (1, 32, 48, 48) Tensors',
  metric: 'SimpleITK · .mhd + .raw',
  state: { stack: 0.9, nodule: 1, separation: 0.35, orbit: 1 },
  camera: [0, 0.6, 6.5],
  notes: `<b>Goal.</b> The pipeline bridges raw medical files and PyTorch’s training loop: CT volumes + CSV annotations → 4-item samples <code>(candidate_t, pos_t, series_uid, center_irc)</code>.<br><b>Formats.</b> Native DICOM, converted by LUNA to MetaIO: two files per scan across 10 subsets (888 scans). <code>.mhd</code> = metadata header (origin, voxel spacing, axis directions); <code>.raw</code> = raw bytes of the 3D voxel array.<br><b>series_uid.</b> DICOM series instance UID — like a UUID, treated as an opaque ASCII string of digits 0–9 and periods.<br><b>Parser.</b> <code>sitk.ReadImage</code> loads both files implicitly — no custom binary parser.`,
};
