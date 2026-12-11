export default {
  shortTitle: 'The Three-Act Cliffhanger',
  headline: 'Act I is lit.',
  subtitle: 'Act II — Nodule Classification · Act III — Full-CT Segmentation: not built yet.',
  metric: 'Act I complete · Act II locked · Act III locked',
  footnote: 'LUNA16 (CC BY 4.0) · LIDC-IDRI (CC BY 3.0) · Research prototype, not a diagnostic tool.',
  state: { portals: 1, lift: 1 },
  camera: [0, 1.2, 3.5],
  lookAt: [0, -1.3, -14],
  durationMs: 2600,
  notes: `<b>Cliffhanger.</b> Act I is complete: raw LUNA16 files → (1, 32, 48, 48) float32 tensors with <code>pos_t</code> labels, cached on disk and split into train/validation.<br><b>Not built yet.</b> Act II (nodule classification) and Act III (full-CT segmentation) are only teased — the portals are dimmed and locked, and no accuracies, ROC curves or training metrics are claimed.<br><b>Credits &amp; disclaimer.</b> Data: LUNA16 (<code>candidates_V2.csv</code>, <code>annotations.csv</code>, 888 CT scans — CC BY 4.0) derived from LIDC-IDRI (CC BY 3.0); no patient or DICOM identifiers (<code>series_uid</code>) are displayed on screen. Pipeline lineage &amp; cited baselines: Stevens, Antiga &amp; Viehmann, <i>Deep Learning with PyTorch</i> (Manning, Ch. 10; adapted here to V2 with patient-level splits). <b>Research prototype, not a diagnostic tool.</b>`,
};
