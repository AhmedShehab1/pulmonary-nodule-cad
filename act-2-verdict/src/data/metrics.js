const CONV_KERNEL_VOXELS = 27;
const SUBSET0_PILOT = Object.freeze({
  label: 'pilot, not recorded',
  unit: 'positive candidates',
  threshold: 0.5,
  noiseFound: 14,
  noNoiseFound: 13,
  total: 17,
});

function isFiniteNumber(value) {
  return typeof value === 'number' && Number.isFinite(value);
}

function readPath(root, dotPath) {
  let cursor = root;
  for (const key of dotPath.split('.')) {
    if (cursor == null) {
      return undefined;
    }
    cursor = cursor[key];
  }
  return cursor;
}

function extractNumbers(root, pathMap) {
  const result = {};
  for (const [key, dotPath] of Object.entries(pathMap)) {
    const value = readPath(root, dotPath);
    if (!isFiniteNumber(value)) {
      return null;
    }
    result[key] = value;
  }
  return result;
}

function countConvBlockParams(inChannels, outChannels) {
  const conv1 = inChannels * outChannels * CONV_KERNEL_VOXELS + outChannels;
  const conv2 = outChannels * outChannels * CONV_KERNEL_VOXELS + outChannels;
  return conv1 + conv2;
}

function isDivisibleBy16(dim) {
  return Number.isInteger(dim) && dim > 0 && dim % 16 === 0;
}

function resolveInputShape(cropsMeta) {
  const dims = extractNumbers(cropsMeta, {
    centerIdx: 'atlas_layout.center_depth_index',
    height: 'atlas_layout.tile_height',
    width: 'atlas_layout.tile_width',
  });
  if (!dims) {
    return null;
  }
  const shape = [dims.centerIdx * 2, dims.height, dims.width];
  return shape.every(isDivisibleBy16) ? shape : null;
}

/**
 * Counts trainable parameters for `NoduleClassifier3D(in_channels=1, conv_channels,
 * input_shape)` directly from `src/pulmonary_cad/models/classifier.py`.
 */
export function countClassifierParams(convChannels, inputShape) {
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

function resolveModelMetrics(winner, cropsMeta) {
  const convChannels = readPath(winner, 'runSummary.config.conv_channels');
  const inputShape = resolveInputShape(cropsMeta);
  if (!isFiniteNumber(convChannels) || !inputShape) {
    return { available: false };
  }
  const recordedParams =
    readPath(winner, 'runSummary.trainable_params') ?? readPath(winner, 'runSummary.model.trainable_params');
  const breakdown = countClassifierParams(convChannels, inputShape);
  const isRecorded = isFiniteNumber(recordedParams);
  return {
    available: true,
    convChannels,
    inputShape,
    paramCount: isRecorded ? recordedParams : breakdown.total,
    countedFromClass: !isRecorded,
    breakdown,
  };
}

const TRAP_FIELDS = Object.freeze({
  accuracyPct: 'evalVal.at_threshold_0_5.accuracy_trap_context.accuracy_pct',
  chosenAccuracyPct: 'evalVal.at_chosen_threshold.accuracy_trap_context.accuracy_pct',
  chosenThreshold: 'evalVal.at_chosen_threshold.threshold',
  nodulesFound: 'evalVal.at_threshold_0_5.nodules.found',
  nodulesTotal: 'evalVal.at_threshold_0_5.nodules.total',
  v2Ceiling: 'evalVal.at_threshold_0_5.nodules.v2_ceiling',
  valCandidates: 'evalVal.data.candidates',
  valPositives: 'evalVal.data.positives',
  valNegatives: 'evalVal.data.negatives',
  valScans: 'evalVal.data.scans',
  trainPositives: 'runSummary.data.train.positive_count',
  trainNegatives: 'runSummary.data.train.negative_count',
});

function buildTrapMetrics(unbalanced) {
  const values = extractNumbers(unbalanced, TRAP_FIELDS);
  if (!values) {
    return { available: false };
  }
  return { available: true, runName: unbalanced.runName, ...values };
}

const BALANCE_FIELDS = Object.freeze({
  ratio: 'runSummary.config.balance_ratio',
  bestEpoch: 'runSummary.best.epoch',
  trainPositives: 'runSummary.data.train.positive_count',
  nodulesFound: 'evalVal.at_chosen_threshold.nodules.found',
  nodulesTotal: 'evalVal.at_chosen_threshold.nodules.total',
  v2Ceiling: 'evalVal.at_chosen_threshold.nodules.v2_ceiling',
  candidateRecall: 'evalVal.at_chosen_threshold.candidate_recall',
  fpPerScan: 'evalVal.at_chosen_threshold.fp_per_scan',
  curveThreshold: 'evalVal.at_threshold_0_5.threshold',
  maxFpPerScan: 'evalVal.threshold_rule.max_fp_per_scan',
});

function isValidCurveEpoch(ep) {
  return Boolean(extractNumbers(ep, { e: 'epoch', tr: 'train.recall', va: 'val.recall' }));
}

function hasValidCurveEpochs(epochs) {
  return Array.isArray(epochs) && epochs.length > 0 && epochs.every(isValidCurveEpoch);
}

function buildCurveSummary(rawEpochs, targetBest) {
  const lastEpoch = rawEpochs[rawEpochs.length - 1];
  const bestRow = rawEpochs.find((ep) => ep.epoch === targetBest) || lastEpoch;
  return {
    epochsCount: rawEpochs.length,
    lastTrainRecall: lastEpoch.train.recall,
    lastValRecall: lastEpoch.val.recall,
    bestValRecall: bestRow.val.recall,
    curveEpochs: rawEpochs,
  };
}

function buildBalanceMetrics(balancedOnly) {
  const noduleFields = extractNumbers(balancedOnly, BALANCE_FIELDS);
  const rawEpochs = readPath(balancedOnly, 'curves.epochs');
  const nodulesAvailable = Boolean(noduleFields);
  const curvesAvailable = hasValidCurveEpochs(rawEpochs);
  if (!nodulesAvailable && !curvesAvailable) {
    return { available: false, nodulesAvailable: false, curvesAvailable: false };
  }
  const targetBest = nodulesAvailable ? noduleFields.bestEpoch : rawEpochs[rawEpochs.length - 1].epoch;
  const curveFields = curvesAvailable ? buildCurveSummary(rawEpochs, targetBest) : {};
  const runInfo = nodulesAvailable ? { runName: balancedOnly.runName, ...noduleFields } : {};
  return {
    ...runInfo,
    ...curveFields,
    nodulesAvailable,
    curvesAvailable,
    available: nodulesAvailable && curvesAvailable,
  };
}

const AUG_FIELDS = Object.freeze({
  scale: 'balanced_aug_nonoise_s1.runSummary.config.augment_scale',
  offset: 'balanced_aug_nonoise_s1.runSummary.config.augment_offset',
  noiseHu: 'balanced_aug_s1.runSummary.config.augment_noise',
  total: 'balanced_aug_nonoise_s1.evalVal.at_chosen_threshold.nodules.total',
  v2Ceiling: 'balanced_aug_nonoise_s1.evalVal.at_chosen_threshold.nodules.v2_ceiling',
  valScans: 'balanced_aug_nonoise_s1.evalVal.data.scans',
  maxFpPerScan: 'balanced_aug_nonoise_s1.evalVal.threshold_rule.max_fp_per_scan',
  nonoiseS1: 'balanced_aug_nonoise_s1.evalVal.at_chosen_threshold.nodules.found',
  nonoiseS2: 'balanced_aug_nonoise_s2.evalVal.at_chosen_threshold.nodules.found',
  nonoiseS1CandRecall: 'balanced_aug_nonoise_s1.evalVal.at_chosen_threshold.candidate_recall',
  nonoiseS2CandRecall: 'balanced_aug_nonoise_s2.evalVal.at_chosen_threshold.candidate_recall',
  noiseS1: 'balanced_aug_s1.evalVal.at_chosen_threshold.nodules.found',
  noiseS2: 'balanced_aug_s2.evalVal.at_chosen_threshold.nodules.found',
  noiseS1CandRecall: 'balanced_aug_s1.evalVal.at_chosen_threshold.candidate_recall',
  noiseS2CandRecall: 'balanced_aug_s2.evalVal.at_chosen_threshold.candidate_recall',
  e30Epochs: 'winner.runSummary.config.epochs',
  e30BestEpoch: 'winner.runSummary.best.epoch',
  e30Found: 'winner.evalVal.at_chosen_threshold.nodules.found',
  e30CandRecall: 'winner.evalVal.at_chosen_threshold.candidate_recall',
});

function hasAugBooleans(runs) {
  const flip = readPath(runs, 'balanced_aug_nonoise_s1.runSummary.config.augment_flip');
  const rotate = readPath(runs, 'balanced_aug_nonoise_s1.runSummary.config.augment_rotate');
  return typeof flip === 'boolean' && typeof rotate === 'boolean';
}

function buildAugmentMetrics(runs) {
  const values = extractNumbers(runs, AUG_FIELDS);
  if (!values || !hasAugBooleans(runs)) {
    return { available: false };
  }
  const cfg = runs.balanced_aug_nonoise_s1.runSummary.config;
  return {
    available: true,
    flip: cfg.augment_flip,
    rotate: cfg.augment_rotate,
    ...values,
    runNames: {
      nonoiseS1: runs.balanced_aug_nonoise_s1.runName,
      nonoiseS2: runs.balanced_aug_nonoise_s2.runName,
      noiseS1: runs.balanced_aug_s1.runName,
      noiseS2: runs.balanced_aug_s2.runName,
      winner: runs.winner.runName,
    },
  };
}

function isValidFrocPoint(pt) {
  return Boolean(extractNumbers(pt, { fp: 'target_fp_per_scan', n: 'nodules_found', r: 'nodule_recall' }));
}

function isValidFrocList(froc) {
  return Array.isArray(froc) && froc.length > 0 && froc.every(isValidFrocPoint);
}

const COST_FIELDS = Object.freeze({
  threshold: 'cropsMeta.threshold',
  targetFpBudget: 'winner.evalVal.threshold_rule.max_fp_per_scan',
  valScans: 'winner.evalVal.data.scans',
  valFound: 'winner.evalVal.at_chosen_threshold.nodules.found',
  valTotal: 'winner.evalVal.at_chosen_threshold.nodules.total',
  valCeiling: 'winner.evalVal.at_chosen_threshold.nodules.v2_ceiling',
  valFpPerScan: 'winner.evalVal.at_chosen_threshold.fp_per_scan',
  valFpCount: 'winner.evalVal.at_chosen_threshold.confusion.fp',
  valPrecision: 'winner.evalVal.at_chosen_threshold.precision',
  testScans: 'winner.evalTest.data.scans',
  testFound: 'winner.evalTest.at_chosen_threshold.nodules.found',
  testTotal: 'winner.evalTest.at_chosen_threshold.nodules.total',
  testCeiling: 'winner.evalTest.at_chosen_threshold.nodules.v2_ceiling',
  testFpPerScan: 'winner.evalTest.at_chosen_threshold.fp_per_scan',
  testFpCount: 'winner.evalTest.at_chosen_threshold.confusion.fp',
  testPrecision: 'winner.evalTest.at_chosen_threshold.precision',
});

function hasBothFrocCurves(valFroc, testFroc) {
  return isValidFrocList(valFroc) && isValidFrocList(testFroc);
}

function buildCostMetrics(winner, cropsMeta) {
  const values = extractNumbers({ winner, cropsMeta }, COST_FIELDS);
  const valFroc = readPath(winner, 'evalVal.froc');
  const testFroc = readPath(winner, 'evalTest.froc');
  if (!values || !hasBothFrocCurves(valFroc, testFroc)) {
    return { available: false };
  }
  return { available: true, runName: winner.runName, ...values, valFroc, testFroc };
}

const VERDICT_FIELDS = Object.freeze({
  threshold: 'cropsMeta.threshold',
  testScans: 'winner.evalTest.data.scans',
  testFound: 'winner.evalTest.at_chosen_threshold.nodules.found',
  testTotal: 'winner.evalTest.at_chosen_threshold.nodules.total',
  testCeiling: 'winner.evalTest.at_chosen_threshold.nodules.v2_ceiling',
  testRecall: 'winner.evalTest.at_chosen_threshold.nodules.recall',
  valRecall: 'winner.evalVal.at_chosen_threshold.nodules.recall',
  valFound: 'winner.evalVal.at_chosen_threshold.nodules.found',
  valTotal: 'winner.evalVal.at_chosen_threshold.nodules.total',
  recallWithinCeiling: 'winner.evalTest.at_chosen_threshold.nodules.recall_within_ceiling',
  candidateRecall: 'winner.evalTest.at_chosen_threshold.candidate_recall',
  fpPerScan: 'winner.evalTest.at_chosen_threshold.fp_per_scan',
  auc: 'winner.evalTest.auc',
  protagDiameterMm: 'cropsMeta.protagonist.diameter_mm',
  protagScore: 'cropsMeta.protagonist.score',
  protagScanCandidates: 'winner.evalTest.protagonist.candidates_total',
  protagScanPositives: 'winner.evalTest.protagonist.positives',
  protagScanFalseAlarms: 'winner.evalTest.protagonist.false_positives_at_threshold',
});

function buildVerdictMetrics(winner, cropsMeta) {
  const values = extractNumbers({ winner, cropsMeta }, VERDICT_FIELDS);
  const protagFound = readPath(cropsMeta, 'protagonist.found');
  if (!values || typeof protagFound !== 'boolean') {
    return { available: false };
  }
  return { available: true, runName: winner.runName, protagFound, ...values };
}

const MISSED_FIELDS = Object.freeze({
  diameterMm: 'cropsMeta.failure_case.diameter_mm',
  score: 'cropsMeta.failure_case.score',
  threshold: 'cropsMeta.failure_case.threshold',
  scanOrdinal: 'cropsMeta.failure_case.scan_ordinal',
  matchedPositives: 'cropsMeta.failure_case.matched_positive_candidates',
  testCeiling: 'winner.evalTest.at_chosen_threshold.nodules.v2_ceiling',
  testFound: 'winner.evalTest.at_chosen_threshold.nodules.found',
  testTotal: 'winner.evalTest.at_chosen_threshold.nodules.total',
});

function buildMissedMetrics(winner, cropsMeta) {
  const values = extractNumbers({ winner, cropsMeta }, MISSED_FIELDS);
  if (!values) {
    return { available: false };
  }
  return {
    available: true,
    diameterMm: values.diameterMm,
    score: values.score,
    threshold: values.threshold,
    scanOrdinal: values.scanOrdinal,
    matchedPositives: values.matchedPositives,
    testCeiling: values.testCeiling,
    reachableMisses: values.testCeiling - values.testFound,
    unreachableNodules: values.testTotal - values.testCeiling,
    huWindow: cropsMeta.hu_window,
  };
}

/**
 * Transforms raw loaded Act II JSON files into the structured metrics model
 * consumed by all 9 beats and 3D chart scenes. Any missing source file or
 * non-finite field marks its section `available: false` without fallback values.
 */
export function buildAct2Metrics(loaded) {
  const runs = loaded?.runs || {};
  const cropsMeta = loaded?.cropsMeta || null;
  const winner = runs.winner || null;
  return {
    model: resolveModelMetrics(winner, cropsMeta),
    trap: buildTrapMetrics(runs.unbalanced_baseline_s1),
    balance: buildBalanceMetrics(runs.balanced_only_s1),
    aug: buildAugmentMetrics(runs),
    pilot: SUBSET0_PILOT,
    cost: buildCostMetrics(winner, cropsMeta),
    verdict: buildVerdictMetrics(winner, cropsMeta),
    missed: buildMissedMetrics(winner, cropsMeta),
  };
}
