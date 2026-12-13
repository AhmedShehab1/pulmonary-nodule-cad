function formatFrocList(points) {
  return points.map((pt) => `${pt.target_fp_per_scan}→${pt.nodules_found}`).join(', ');
}

export function createBeat06(m) {
  const c = m.cost;
  return {
    shortTitle: 'The Honest Cost',
    headline: `Roughly ${Math.round(c.testFpPerScan)} false alarms per scan.`,
    subtitle: `Fixing the operating threshold on validation (≤ ${c.targetFpBudget.toFixed(0)} FP/scan) yields ${c.testFpPerScan.toFixed(2)} false alarms per scan on held-out subset9.`,
    metric: `Val: ${c.valFound}/${c.valTotal} @ ${c.valFpPerScan.toFixed(2)} FP/scan · Test: ${c.testFound}/${c.testTotal} @ ${c.testFpPerScan.toFixed(2)} FP/scan`,
    state: {
      froc: 1,
      frocTest: 1,
      frocOp: 1,
      orbit: 0.18,
    },
    camera: [0, 0.72, 7.6],
    lookAt: [0, 0.25, 0],
    notes:
      `<b>False-alarm trade-off.</b> From <code>${c.runName}</code>: validation FROC (${c.valScans} scans, /${c.valTotal} nodules, ceiling ${c.valCeiling}) is <code>${formatFrocList(c.valFroc)}</code>; held-out test FROC (${c.testScans} scans, /${c.testTotal} nodules, ceiling ${c.testCeiling}) is <code>${formatFrocList(c.testFroc)}</code>.<br>` +
      `<b>Threshold provenance.</b> Test FROC curve points use thresholds read from the test score curve to hit each target FP/scan budget (<code>0.5, 1, 2, 4, 8</code>), whereas the headline operating point applies the single validation-fixed threshold <code>${c.threshold.toFixed(6)}</code> unchanged (yielding <code>${c.testFound}/${c.testTotal}</code> nodules at <code>${c.testFpPerScan.toFixed(2)}</code> FP/scan, precision <code>${c.testPrecision.toFixed(3)}</code>).`,
  };
}
