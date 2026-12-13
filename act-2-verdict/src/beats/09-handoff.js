export function createBeat09(m) {
  const v = m.verdict;
  const base = {
    shortTitle: 'Handoff',
    headline: 'Two acts lit.',
    footnote: 'LUNA16 (CC BY 4.0) · LIDC-IDRI (CC BY 3.0) · Research prototype, not a diagnostic tool.',
    state: {
      portals: 1,
      orbit: 0.15,
    },
    camera: [0, 1.2, 3.5],
    lookAt: [0, -1.3, -14],
    durationMs: 2400,
  };

  if (!v.available) {
    return {
      ...base,
      dataMissing: true,
      subtitle: 'Held-out subset9 summary: data missing; full-CT segmentation comes next.',
      metric: 'Act I complete · Act II data missing · Act III locked',
      notes: '<b>Data missing.</b> Failed to load held-out <code>eval_test.json</code>; no fallback test numbers are substituted.<br><b>Research prototype, not a diagnostic tool.</b>',
    };
  }

  return {
    ...base,
    subtitle: `Candidate classification is locked on subset9 (${v.testFound} of ${v.testTotal} nodules at ${v.fpPerScan.toFixed(2)} FP/scan); full-CT segmentation comes next.`,
    metric: 'Act I complete · Act II complete · Act III locked',
    notes:
      `<b>Act II locked.</b> The held-out <code>subset9</code> test was run once on <code>${v.runName}</code> and is frozen; any later change is reported as post-test.<br>` +
      `<b>Act III preview.</b> Full-CT segmentation remains locked until its ground-truth mask definition and evaluation protocol are finalized.<br>` +
      `<b>Credits &amp; disclaimer.</b> Data: LUNA16 (<code>candidates_V2.csv</code>, <code>annotations.csv</code>, 888 CT scans — CC BY 4.0) derived from LIDC-IDRI (CC BY 3.0); pipeline patterns informed by Stevens, Antiga &amp; Viehmann, <i>Deep Learning with PyTorch</i> (book uses V1 candidates; this pipeline uses V2). No <code>series_uid</code> or patient identifiers are displayed on screen. <b>Research prototype, not a diagnostic tool.</b>`,
  };
}
