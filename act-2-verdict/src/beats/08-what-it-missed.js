export function createBeat08(m, textures = {}) {
  const f = m.missed;
  const framing = {
    shortTitle: 'What It Missed',
    headline: 'What it missed.',
    camera: [0, 0.7, 7.2],
    lookAt: [0, 0.18, 0],
  };

  if (!f.available) {
    return {
      ...framing,
      dataMissing: true,
      subtitle: 'Failure-case evaluation or crop metadata failed to load; no fallback score is substituted.',
      metric: 'data missing',
      state: {
        failureCube: 1,
        cubeX: -1.45,
        cubeY: 0.72,
        cubeZ: 0,
        cubeScale: 1.04,
        brackets: 0.62,
        dashedRing: 1,
        meter: 1,
        meterScore: 0,
        noduleGlow: 0.15,
        orbit: 0.25,
      },
      notes: '<b>Data missing.</b> Failed to load winner <code>eval_test.json</code> or <code>crops/act2_crops.json</code>.',
    };
  }

  const imgMissing = Boolean(textures.failureMissing);
  const baseMetric = `${f.diameterMm.toFixed(1)} mm · score ${f.score.toFixed(2)}`;
  return {
    ...framing,
    dataMissing: imgMissing,
    subtitle: `The largest reachable miss on subset9 (scan #${f.scanOrdinal}) stops at ${f.score.toFixed(3)}, below the ${f.threshold.toFixed(3)} line.`,
    metric: imgMissing ? `${baseMetric} · crop image: data missing` : baseMetric,
    state: {
      failureCube: 1,
      cubeX: -1.45,
      cubeY: 0.72,
      cubeZ: 0,
      cubeScale: 1.04,
      brackets: 0.62,
      dashedRing: 1,
      meter: 1,
      meterScore: f.score,
      noduleGlow: 0.15,
      orbit: 0.25,
    },
    notes:
      `<b>Pre-registered failure case (STORY.md §9).</b> Selected deterministically as the largest missed nodule within the <code>${f.testCeiling}</code>-nodule V2 candidate ceiling (<code>eval_test.json → failure_case</code>, <code>subset9</code> scan ordinal ${f.scanOrdinal}, diameter <code>${f.diameterMm.toFixed(2)} mm</code>, ${f.matchedPositives} matched positive candidate, score <code>${f.score.toFixed(3)}</code> vs threshold <code>${f.threshold.toFixed(3)}</code>). Every other reachable miss (${f.reachableMisses - 1} more within ceiling) is smaller; ${f.unreachableNodules} additional test nodules have no V2 candidate.<br>` +
      `<b>Observation only.</b> The crop’s later slices include very bright tissue (values up to +1,000 HU) at one edge; whether that affected the score is untested. No clinical labels are assigned.`,
  };
}
