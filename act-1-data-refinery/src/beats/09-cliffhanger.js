export default {
  shortTitle: 'The Three-Act Cliffhanger',
  headline: 'Act I is lit.',
  subtitle: 'Act II — Nodule Classification: complete · Act III — Full-CT Segmentation: not built yet.',
  metric: 'Act I complete · Act II complete · Act III locked',
  footnote: 'LUNA16 (CC BY 4.0) · LIDC-IDRI (CC BY 3.0) · Research prototype, not a diagnostic tool.',
  state: { portals: 1, lift: 1 },
  camera: [0, 1.2, 3.5],
  lookAt: [0, -1.3, -14],
  durationMs: 2600,
  notes: `<b>Cliffhanger.</b> Act I is complete: raw LUNA16 files → (1, 32, 48, 48) float32 tensors with <code>pos_t</code> labels, cached on disk and split into train/validation.<br><b>Next acts.</b> Act II (nodule classification, <code>act-2-verdict/</code>) is complete (see Act II for its evaluation and held-out verdict); Act III (full-CT segmentation) is not built yet, and its portal remains dimmed and locked.<br><b>Credits &amp; disclaimer.</b> Data: LUNA16 (<code>candidates_V2.csv</code>, <code>annotations.csv</code>, 888 CT scans — CC BY 4.0) derived from LIDC-IDRI (CC BY 3.0); no patient or DICOM identifiers (<code>series_uid</code>) are displayed on screen. <b>Research prototype, not a diagnostic tool.</b>`,
};
