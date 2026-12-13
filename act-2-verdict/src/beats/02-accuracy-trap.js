export function createBeat02(m) {
  const t = m.trap;
  const baseState = {
    trapCloud: 0.42,
    ringsOpacity: 1,
    litRings: 0,
    ringsX: 0,
    ringsY: 0.72,
    ringsScale: 0.94,
    orbit: 0.55,
  };
  const framing = {
    shortTitle: 'The Accuracy Trap',
    camera: [0, 0.72, 7.2],
    lookAt: [0, 0.12, 0],
  };

  if (!t.available) {
    return {
      ...framing,
      dataMissing: true,
      headline: 'The accuracy trap — data missing.',
      subtitle: 'Unbalanced baseline evaluation JSON failed to load; no fallback metric is substituted.',
      metric: 'data missing',
      state: baseState,
      notes: '<b>Data missing.</b> Failed to load unbalanced baseline <code>run_summary.json</code> or <code>eval_val.json</code>.',
    };
  }

  return {
    ...framing,
    headline: `${t.accuracyPct.toFixed(2)}% accurate. Zero nodules.`,
    subtitle: `Predicting “not a nodule” on all ${t.valCandidates.toLocaleString('en-US')} validation candidates is almost always right — and finds nothing.`,
    metric: `${t.nodulesFound} / ${t.nodulesTotal} nodules`,
    state: { ...baseState, litRings: t.nodulesFound },
    notes:
      `<b>The trap.</b> On the ${t.valScans}-scan validation split (${t.valCandidates.toLocaleString('en-US')} V2 candidates: ${t.valPositives} positive, ${t.valNegatives.toLocaleString('en-US')} negative), the unbalanced baseline (<code>${t.runName}</code>) predicts negative on every candidate.<br>` +
      `<b>Headline vs reality.</b> At threshold 0.5 it scores <code>${t.accuracyPct.toFixed(2)}%</code> accuracy (<code>eval_val.json → at_threshold_0_5</code>) while finding <code>${t.nodulesFound} / ${t.nodulesTotal}</code> nodules (V2 ceiling ${t.v2Ceiling}). Even lowering to the 4 FP/scan threshold (<code>${t.chosenThreshold.toFixed(4)}</code>, ${t.chosenAccuracyPct.toFixed(2)}% accuracy) still finds <code>0 / ${t.nodulesTotal}</code>.<br>` +
      `<b>Visual cue.</b> The instanced cyan cloud is a visual metaphor for the negative majority; all ${t.nodulesTotal} amber validation nodule rings stay dark and dashed (missed).`,
  };
}
