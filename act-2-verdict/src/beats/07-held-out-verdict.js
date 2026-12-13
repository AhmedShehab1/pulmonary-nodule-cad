export function createBeat07(m) {
  const v = m.verdict;
  const ceilingPct = (v.recallWithinCeiling * 100).toFixed(1);
  const testPct = (v.testRecall * 100).toFixed(1);
  const valPct = (v.valRecall * 100).toFixed(1);
  return {
    shortTitle: 'The Held-Out Verdict',
    headline: `${v.testFound} of ${v.testTotal}.`,
    subtitle: `subset9: ${v.testScans} scans the model never saw.`,
    metric: `Protagonist (${v.protagDiameterMm.toFixed(1)} mm) · score ${v.protagScore.toFixed(3)} > ${v.threshold.toFixed(3)} · FOUND`,
    footnote: `Candidate list reaches ${v.testCeiling} of ${v.testTotal} (${ceilingPct}% within ceiling) · This scan also has ${v.protagScanFalseAlarms} false alarms at threshold`,
    state: {
      protagCube: 1,
      cubeX: -1.45,
      cubeY: 0.72,
      cubeZ: 0,
      cubeScale: 1.04,
      brackets: 0.82,
      meter: 1,
      meterScore: 0.14,
      solidRing: 0,
      noduleGlow: 0.25,
      orbit: 0.25,
    },
    delayed: [
      {
        delayMs: 420,
        durationMs: 1200,
        state: {
          meterScore: v.protagScore,
          solidRing: 1,
          noduleGlow: 0.5,
        },
      },
    ],
    camera: [0, 0.68, 7.2],
    lookAt: [0, 0.18, 0],
    notes:
      `<b>Locked held-out test.</b> Evaluated once on <code>subset9</code> (${v.testScans} scans) using the frozen validation threshold <code>${v.threshold.toFixed(6)}</code>: <code>${v.testFound}/${v.testTotal}</code> nodules found (<code>${testPct}%</code> overall; <code>${ceilingPct}%</code> within the <code>${v.testCeiling}/${v.testTotal}</code> V2 candidate ceiling), candidate recall <code>${v.candidateRecall.toFixed(3)}</code>, <code>${v.fpPerScan.toFixed(2)}</code> FP/scan, AUC <code>${v.auc.toFixed(4)}</code>.<br>` +
      `<b>Protagonist scan.</b> The Act I protagonist nodule (<code>${v.protagDiameterMm.toFixed(2)} mm</code>) scores <code>${v.protagScore.toFixed(3)}</code> and locks solid amber (found). Across this scan’s ${v.protagScanCandidates} candidates (${v.protagScanPositives} positive), the model also flags <code>${v.protagScanFalseAlarms}</code> false alarms at threshold (no <code>series_uid</code> shown).<br>` +
      `<b>Split variation.</b> Test recall (<code>${testPct}%</code>, ${v.testFound}/${v.testTotal}) is higher than validation recall (<code>${valPct}%</code>, ${v.valFound}/${v.valTotal}); with ~100 nodules per set, that is normal patient-to-patient variation.`,
  };
}
