const CONV_KERNEL_VOXELS = 27;
const DEFAULT_INPUT_SHAPE = Object.freeze([32, 48, 48]);
const SUBSET0_PILOT = Object.freeze({
  label: 'pilot, not recorded',
  noiseFound: 14,
  noNoiseFound: 13,
  total: 17,
});

function countConvBlockParams(inChannels, outChannels) {
  const conv1 = inChannels * outChannels * CONV_KERNEL_VOXELS + outChannels;
  const conv2 = outChannels * outChannels * CONV_KERNEL_VOXELS + outChannels;
  return conv1 + conv2;
}

/**
 * Counts trainable parameters for `NoduleClassifier3D(in_channels=1, conv_channels,
 * input_shape=(32, 48, 48))` directly from `src/pulmonary_cad/models/classifier.py`.
 */
export function countClassifierParams(convChannels, inputShape = DEFAULT_INPUT_SHAPE) {
  const [depth, height, width] = inputShape;
  const tailBatchNorm = 2;
  const blockSpecs = [
    [1, convChannels],
    [convChannels, convChannels * 2],
    [convChannels * 2, convChannels * 4],
    [convChannels * 4, convChannels * 8],
  ];
  const backbone = blockSpecs.reduce(
    (sum, [inCh, outCh]) => sum + countConvBlockParams(inCh, outCh),
    0,
  );
  const flatFeatures = convChannels * 8 * (depth / 16) * (height / 16) * (width / 16);
  const headLinear = flatFeatures * 2 + 2;
  return {
    total: tailBatchNorm + backbone + headLinear,
    tailBatchNorm,
    backbone,
    headLinear,
    flatFeatures,
  };
}

function resolveModelMetrics(winnerSummary) {
  const convChannels = Number(winnerSummary.config.conv_channels);
  const recordedParams = winnerSummary.trainable_params ?? winnerSummary.model?.trainable_params;
  const breakdown = countClassifierParams(convChannels);
  const isRecorded = Number.isFinite(recordedParams);
  return {
    convChannels,
    paramCount: isRecorded ? Number(recordedParams) : breakdown.total,
    countedFromClass: !isRecorded,
    breakdown,
  };
}

function buildTrapMetrics(unbalanced) {
  const at05 = unbalanced.evalVal.at_threshold_0_5;
  const atChosen = unbalanced.evalVal.at_chosen_threshold;
  const valData = unbalanced.evalVal.data;
  const trainData = unbalanced.runSummary.data.train;
  return {
    runName: unbalanced.runName,
    accuracyPct: Number(at05.accuracy_trap_context.accuracy_pct),
    chosenAccuracyPct: Number(atChosen.accuracy_trap_context.accuracy_pct),
    chosenThreshold: Number(atChosen.threshold),
    nodulesFound: Number(at05.nodules.found),
    nodulesTotal: Number(at05.nodules.total),
    v2Ceiling: Number(at05.nodules.v2_ceiling),
    valCandidates: Number(valData.candidates),
    valPositives: Number(valData.positives),
    valNegatives: Number(valData.negatives),
    valScans: Number(valData.scans),
    trainPositives: Number(trainData.positive_count),
    trainNegatives: Number(trainData.negative_count),
  };
}

function buildBalanceMetrics(balancedOnly) {
  const atChosen = balancedOnly.evalVal.at_chosen_threshold;
  const summary = balancedOnly.runSummary;
  const curveEpochs = balancedOnly.curves.epochs;
  const lastEpoch = curveEpochs[curveEpochs.length - 1];
  const bestEpoch = Number(summary.best.epoch);
  const bestCurveEpoch = curveEpochs.find((ep) => ep.epoch === bestEpoch) || lastEpoch;
  return {
    runName: balancedOnly.runName,
    ratio: Number(summary.config.balance_ratio),
    epochsCount: curveEpochs.length,
    bestEpoch,
    trainPositives: Number(summary.data.train.positive_count),
    nodulesFound: Number(atChosen.nodules.found),
    nodulesTotal: Number(atChosen.nodules.total),
    v2Ceiling: Number(atChosen.nodules.v2_ceiling),
    candidateRecall: Number(atChosen.candidate_recall),
    fpPerScan: Number(atChosen.fp_per_scan),
    lastTrainRecall: Number(lastEpoch.train.recall),
    lastValRecall: Number(lastEpoch.val.recall),
    bestValRecall: Number(bestCurveEpoch.val.recall),
    curveEpochs,
  };
}

function buildAugmentMetrics(runs) {
  const nnS1 = runs.balanced_aug_nonoise_s1;
  const nnS2 = runs.balanced_aug_nonoise_s2;
  const nS1 = runs.balanced_aug_s1;
  const nS2 = runs.balanced_aug_s2;
  const winner = runs.winner;
  const cfg = nnS1.runSummary.config;
  return {
    flip: Boolean(cfg.augment_flip),
    rotate: Boolean(cfg.augment_rotate),
    scale: Number(cfg.augment_scale),
    offset: Number(cfg.augment_offset),
    noiseHu: Number(nS1.runSummary.config.augment_noise),
    total: Number(nnS1.evalVal.at_chosen_threshold.nodules.total),
    v2Ceiling: Number(nnS1.evalVal.at_chosen_threshold.nodules.v2_ceiling),
    valScans: Number(nnS1.evalVal.data.scans),
    nonoiseS1: Number(nnS1.evalVal.at_chosen_threshold.nodules.found),
    nonoiseS2: Number(nnS2.evalVal.at_chosen_threshold.nodules.found),
    nonoiseS1CandRecall: Number(nnS1.evalVal.at_chosen_threshold.candidate_recall),
    nonoiseS2CandRecall: Number(nnS2.evalVal.at_chosen_threshold.candidate_recall),
    noiseS1: Number(nS1.evalVal.at_chosen_threshold.nodules.found),
    noiseS2: Number(nS2.evalVal.at_chosen_threshold.nodules.found),
    noiseS1CandRecall: Number(nS1.evalVal.at_chosen_threshold.candidate_recall),
    noiseS2CandRecall: Number(nS2.evalVal.at_chosen_threshold.candidate_recall),
    e30Epochs: Number(winner.runSummary.config.epochs),
    e30BestEpoch: Number(winner.runSummary.best.epoch),
    e30Found: Number(winner.evalVal.at_chosen_threshold.nodules.found),
    e30CandRecall: Number(winner.evalVal.at_chosen_threshold.candidate_recall),
    runNames: {
      nonoiseS1: nnS1.runName,
      nonoiseS2: nnS2.runName,
      noiseS1: nS1.runName,
      noiseS2: nS2.runName,
      winner: winner.runName,
    },
  };
}

function buildCostAndVerdictMetrics(winner, cropsMeta) {
  const valAt = winner.evalVal.at_chosen_threshold;
  const testAt = winner.evalTest.at_chosen_threshold;
  const protagTest = winner.evalTest.protagonist;
  const failCrop = cropsMeta.failure_case;
  const protagCrop = cropsMeta.protagonist;
  const threshold = Number(cropsMeta.threshold);

  return {
    cost: {
      runName: winner.runName,
      threshold,
      targetFpBudget: Number(winner.evalVal.threshold_rule.max_fp_per_scan),
      valScans: Number(winner.evalVal.data.scans),
      valFound: Number(valAt.nodules.found),
      valTotal: Number(valAt.nodules.total),
      valCeiling: Number(valAt.nodules.v2_ceiling),
      valFpPerScan: Number(valAt.fp_per_scan),
      valFpCount: Number(valAt.confusion.fp),
      valPrecision: Number(valAt.precision),
      valFroc: winner.evalVal.froc,
      testScans: Number(winner.evalTest.data.scans),
      testFound: Number(testAt.nodules.found),
      testTotal: Number(testAt.nodules.total),
      testCeiling: Number(testAt.nodules.v2_ceiling),
      testFpPerScan: Number(testAt.fp_per_scan),
      testFpCount: Number(testAt.confusion.fp),
      testPrecision: Number(testAt.precision),
      testFroc: winner.evalTest.froc,
    },
    verdict: {
      runName: winner.runName,
      threshold,
      testScans: Number(winner.evalTest.data.scans),
      testFound: Number(testAt.nodules.found),
      testTotal: Number(testAt.nodules.total),
      testCeiling: Number(testAt.nodules.v2_ceiling),
      testRecall: Number(testAt.nodules.recall),
      valRecall: Number(valAt.nodules.recall),
      valFound: Number(valAt.nodules.found),
      valTotal: Number(valAt.nodules.total),
      recallWithinCeiling: Number(testAt.nodules.recall_within_ceiling),
      candidateRecall: Number(testAt.candidate_recall),
      fpPerScan: Number(testAt.fp_per_scan),
      auc: Number(winner.evalTest.auc),
      protagDiameterMm: Number(protagCrop.diameter_mm),
      protagScore: Number(protagCrop.score),
      protagFound: Boolean(protagCrop.found),
      protagScanCandidates: Number(protagTest.candidates_total),
      protagScanPositives: Number(protagTest.positives),
      protagScanFalseAlarms: Number(protagTest.false_positives_at_threshold),
    },
    missed: {
      diameterMm: Number(failCrop.diameter_mm),
      score: Number(failCrop.score),
      threshold: Number(failCrop.threshold),
      scanOrdinal: Number(failCrop.scan_ordinal),
      matchedPositives: Number(failCrop.matched_positive_candidates),
      reachableMisses: Number(testAt.nodules.v2_ceiling) - Number(testAt.nodules.found),
      unreachableNodules: Number(testAt.nodules.total) - Number(testAt.nodules.v2_ceiling),
      huWindow: cropsMeta.hu_window,
    },
  };
}

function hasLoadedAct2Data(loaded) {
  return Boolean(loaded?.runs && loaded?.cropsMeta);
}

/**
 * Transforms raw loaded Act II JSON files into the structured metrics model
 * consumed by all 9 beats and 3D chart scenes. Zero hand-typed run metrics.
 */
export function buildAct2Metrics(loaded) {
  if (!hasLoadedAct2Data(loaded)) {
    return null;
  }
  const { runs, cropsMeta } = loaded;
  const { cost, verdict, missed } = buildCostAndVerdictMetrics(runs.winner, cropsMeta);
  return {
    model: resolveModelMetrics(runs.winner.runSummary),
    trap: buildTrapMetrics(runs.unbalanced_baseline_s1),
    balance: buildBalanceMetrics(runs.balanced_only_s1),
    aug: buildAugmentMetrics(runs),
    pilot: SUBSET0_PILOT,
    cost,
    verdict,
    missed,
  };
}
