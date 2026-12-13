function buildBeat03Copy(b) {
  const nodulesLabel = b.nodulesAvailable
    ? `${b.nodulesFound} / ${b.nodulesTotal} nodules @ ≤${b.maxFpPerScan} false alarms/scan`
    : 'data missing';

  if (b.available) {
    const trainPct = (b.lastTrainRecall * 100).toFixed(1);
    const bestValPct = (b.bestValRecall * 100).toFixed(1);
    const lastValPct = (b.lastValRecall * 100).toFixed(1);
    return {
      dataMissing: false,
      subtitle: `A ${b.ratio}:${b.ratio} sampler repeats the ${b.trainPositives} training positives until train recall hits ${trainPct}% (per candidate @ ${b.curveThreshold}), while validation stalls.`,
      metric: nodulesLabel,
      notes:
        `<b>1:1 sampling (nodule level).</b> Interleaving positives and negatives ${b.ratio}:${b.ratio} breaks the zero-recall collapse and lifts validation recall to <code>${b.nodulesFound} / ${b.nodulesTotal}</code> nodules @ ≤${b.maxFpPerScan} false alarms/scan (${((b.nodulesFound / b.v2Ceiling) * 100).toFixed(1)}% within V2 ceiling ${b.v2Ceiling}; candidate recall <code>${b.candidateRecall.toFixed(3)}</code> at <code>${b.fpPerScan.toFixed(2)}</code> FP/scan; <code>${b.runName}/eval_val.json</code>).<br>` +
        `<b>Memorization gap (per candidate @ ${b.curveThreshold}).</b> The two ribbons read every epoch directly from <code>curves/${b.runName}.json</code>: training per-candidate recall climbs to <code>${trainPct}%</code> by epoch ${b.epochsCount}, while validation per-candidate recall @ ${b.curveThreshold} stalls at <code>${bestValPct}%</code> at best-F1 epoch ${b.bestEpoch} (<code>${lastValPct}%</code> at epoch ${b.epochsCount}).`,
    };
  }

  if (b.nodulesAvailable) {
    return {
      dataMissing: true,
      subtitle: `A ${b.ratio}:${b.ratio} sampler repeats the ${b.trainPositives} training positives; per-epoch curve recall: data missing.`,
      metric: `${nodulesLabel} · curves: data missing`,
      notes: '<b>Data missing.</b> Failed to load per-epoch TensorBoard curve JSON; no fallback curve values are substituted.',
    };
  }

  return {
    dataMissing: true,
    subtitle: 'Balanced-only validation metrics failed to load; no fallback numbers are substituted.',
    metric: 'data missing',
    notes: '<b>Data missing.</b> Failed to load balanced-only <code>run_summary.json</code> or <code>eval_val.json</code>.',
  };
}

export function createBeat03(m) {
  const b = m.balance;
  const copy = buildBeat03Copy(b);
  return {
    shortTitle: 'Balance Alone',
    headline: 'Balance breaks the trap — then memorizes.',
    ...copy,
    state: {
      trapCloud: 0,
      ringsOpacity: b.nodulesAvailable ? 0.92 : 0,
      litRings: b.nodulesAvailable ? b.nodulesFound : 0,
      ringsX: -2.45,
      ringsY: 1.42,
      ringsScale: 0.44,
      sampler: 1,
      ribbons: 1,
      orbit: 0.25,
    },
    camera: [0, 0.72, 7.4],
    lookAt: [0, 0.22, 0],
  };
}
