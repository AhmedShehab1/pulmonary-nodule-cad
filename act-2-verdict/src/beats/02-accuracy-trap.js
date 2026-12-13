export function createBeat02(m) {
  const t = m.trap;
  return {
    shortTitle: 'The Accuracy Trap',
    headline: `${t.accuracyPct.toFixed(2)}% accurate. Zero nodules.`,
    subtitle: `Predicting “not a nodule” on all ${t.valCandidates.toLocaleString('en-US')} validation candidates is almost always right — and finds nothing.`,
    metric: `${t.nodulesFound} / ${t.nodulesTotal} nodules`,
    state: {
      trapCloud: 1,
      ringsOpacity: 1,
      litRings: t.nodulesFound,
      ringsX: 0,
      ringsY: 0.75,
      ringsScale: 0.94,
      orbit: 0.55,
    },
    camera: [0, 0.75, 7.2],
    lookAt: [0, 0.12, 0],
    notes:
      `<b>The trap.</b> On the ${t.valScans}-scan validation split (${t.valCandidates.toLocaleString('en-US')} V2 candidates: ${t.valPositives} positive, ${t.valNegatives.toLocaleString('en-US')} negative), the unbalanced baseline (<code>${t.runName}</code>) predicts negative on every candidate.<br>` +
      `<b>Headline vs reality.</b> At threshold 0.5 it scores <code>${t.accuracyPct.toFixed(2)}%</code> accuracy (<code>eval_val.json → at_threshold_0_5</code>) while finding <code>${t.nodulesFound} / ${t.nodulesTotal}</code> nodules (V2 ceiling ${t.v2Ceiling}). Even lowering to the 4 FP/scan threshold (<code>${t.chosenThreshold.toFixed(4)}</code>, ${t.chosenAccuracyPct.toFixed(2)}% accuracy) still finds <code>0 / ${t.nodulesTotal}</code>.<br>` +
      `<b>Visual cue.</b> The instanced cyan cloud is a visual metaphor for the negative majority; all ${t.nodulesTotal} amber validation nodule rings stay dark and dashed (missed).`,
  };
}
