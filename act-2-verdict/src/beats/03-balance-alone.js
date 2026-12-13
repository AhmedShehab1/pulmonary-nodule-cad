export function createBeat03(m) {
  const b = m.balance;
  return {
    shortTitle: 'Balance Alone',
    headline: 'Balance breaks the trap — then memorizes.',
    subtitle: `A ${b.ratio}:${b.ratio} sampler repeats the ${b.trainPositives} training positives until train recall hits ${(b.lastTrainRecall * 100).toFixed(1)}%, while validation stalls.`,
    metric: `${b.nodulesFound} / ${b.nodulesTotal}`,
    state: {
      trapCloud: 0,
      ringsOpacity: 0.92,
      litRings: b.nodulesFound,
      ringsX: -2.45,
      ringsY: 1.42,
      ringsScale: 0.44,
      sampler: 1,
      ribbons: 1,
      orbit: 0.25,
    },
    camera: [0, 0.72, 7.4],
    lookAt: [0, 0.22, 0],
    notes:
      `<b>1:1 sampling.</b> Interleaving positives and negatives 1:1 breaks the zero-recall collapse and lifts validation recall to <code>${b.nodulesFound} / ${b.nodulesTotal}</code> nodules (${((b.nodulesFound / b.v2Ceiling) * 100).toFixed(1)}% within V2 ceiling ${b.v2Ceiling}; candidate recall <code>${b.candidateRecall.toFixed(3)}</code> at <code>${b.fpPerScan.toFixed(2)}</code> FP/scan; <code>${b.runName}/eval_val.json</code>).<br>` +
      `<b>Memorization gap.</b> The two ribbons read every epoch directly from <code>curves/${b.runName}.json</code>: training positive recall climbs to <code>${(b.lastTrainRecall * 100).toFixed(1)}%</code> by epoch ${b.epochsCount}, while validation positive recall stalls at <code>${(b.bestValRecall * 100).toFixed(1)}%</code> at best-F1 epoch ${b.bestEpoch} (<code>${(b.lastValRecall * 100).toFixed(1)}%</code> at epoch ${b.epochsCount}).`,
  };
}
