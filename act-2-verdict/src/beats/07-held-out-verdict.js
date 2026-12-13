const BEAT07_FRAMING = Object.freeze({
  shortTitle: 'The Held-Out Verdict',
  camera: [0, 0.7, 7.2],
  lookAt: [0, 0.18, 0],
});

const BEAT07_BASE_STATE = Object.freeze({
  protagCube: 1,
  cubeX: -1.45,
  cubeY: 0.72,
  cubeZ: 0,
  cubeScale: 1.04,
  brackets: 0.82,
  meter: 1,
  solidRing: 0,
  noduleGlow: 0,
  bloom: 0.2,
  orbit: 0.25,
});

function buildBeat07Notes(v, ceilingPct, testPct, valPct) {
  return (
    `<b>Locked held-out test.</b> Evaluated once on <code>subset9</code> (${v.testScans} scans) using the frozen validation threshold <code>${v.threshold.toFixed(6)}</code>: <code>${v.testFound}/${v.testTotal}</code> nodules found (<code>${testPct}%</code> overall; <code>${ceilingPct}%</code> within the <code>${v.testCeiling}/${v.testTotal}</code> V2 candidate ceiling), candidate recall <code>${v.candidateRecall.toFixed(3)}</code>, <code>${v.fpPerScan.toFixed(2)}</code> FP/scan, AUC <code>${v.auc.toFixed(4)}</code>.<br>` +
    `<b>The Act I nodule’s scan.</b> The Act I nodule (<code>${v.protagDiameterMm.toFixed(2)} mm</code>) scores <code>${v.protagScore.toFixed(3)}</code> and locks solid amber (found). Across this scan’s ${v.protagScanCandidates} candidates (${v.protagScanPositives} positive), the model also flags <code>${v.protagScanFalseAlarms}</code> false alarms at threshold (no <code>series_uid</code> shown).<br>` +
    `<b>Split variation.</b> Test recall (<code>${testPct}%</code>, ${v.testFound}/${v.testTotal}) is higher than validation recall (<code>${valPct}%</code>, ${v.valFound}/${v.valTotal}); with ~100 nodules per set, that is normal patient-to-patient variation.`
  );
}

export function createBeat07(m, textures = {}) {
  const v = m.verdict;
  if (!v.available) {
    return {
      ...BEAT07_FRAMING,
      dataMissing: true,
      headline: 'Held-out verdict — data missing.',
      subtitle: 'Held-out subset9 evaluation or crop metadata failed to load; no fallback numbers are substituted.',
      metric: 'data missing',
      footnote: '',
      state: { ...BEAT07_BASE_STATE, meterScore: 0 },
      notes: '<b>Data missing.</b> Failed to load winner <code>eval_test.json</code>, <code>eval_val.json</code>, or <code>crops/act2_crops.json</code>.',
    };
  }

  const ceilingPct = (v.recallWithinCeiling * 100).toFixed(1);
  const testPct = (v.testRecall * 100).toFixed(1);
  const valPct = (v.valRecall * 100).toFixed(1);
  const imgMissing = Boolean(textures.protagonistMissing);
  const baseMetric = `The Act I nodule (${v.protagDiameterMm.toFixed(1)} mm) · score ${v.protagScore.toFixed(3)} > ${v.threshold.toFixed(3)} · FOUND`;

  return {
    ...BEAT07_FRAMING,
    dataMissing: imgMissing,
    headline: `${v.testFound} of ${v.testTotal} nodules.`,
    subtitle: `subset9: ${v.testScans} scans the model never saw.`,
    metric: imgMissing ? `${baseMetric} · crop image: data missing` : baseMetric,
    footnote: `Candidate list reaches ${v.testCeiling} of ${v.testTotal} (${ceilingPct}% within ceiling) · This scan also has ${v.protagScanFalseAlarms} false alarms at threshold`,
    state: { ...BEAT07_BASE_STATE, meterScore: 0.14 },
    delayed: [
      {
        delayMs: 420,
        durationMs: 1200,
        state: { meterScore: v.protagScore, solidRing: 1 },
      },
    ],
    notes: buildBeat07Notes(v, ceilingPct, testPct, valPct),
  };
}
