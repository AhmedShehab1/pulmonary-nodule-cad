export function createBeat08(m) {
  const f = m.missed;
  const v = m.verdict;
  return {
    shortTitle: 'What It Missed',
    headline: 'What it missed.',
    subtitle: `The largest reachable miss on subset9 (scan #${f.scanOrdinal}) stops at ${f.score.toFixed(3)}, below the ${f.threshold.toFixed(3)} line.`,
    metric: `${f.diameterMm.toFixed(1)} mm · score ${f.score.toFixed(2)}`,
    state: {
      failureCube: 1,
      cubeX: -1.45,
      cubeY: 0.72,
      cubeZ: 0,
      cubeScale: 1.04,
      brackets: 0.65,
      dashedRing: 1,
      meter: 1,
      meterScore: f.score,
      noduleGlow: 0.15,
      orbit: 0.25,
    },
    camera: [0, 0.68, 7.2],
    lookAt: [0, 0.18, 0],
    notes:
      `<b>Pre-registered failure case (STORY.md §9).</b> Selected deterministically as the largest missed nodule within the <code>${v.testCeiling}</code>-nodule V2 candidate ceiling (<code>eval_test.json → failure_case</code>, <code>subset9</code> scan ordinal ${f.scanOrdinal}, diameter <code>${f.diameterMm.toFixed(2)} mm</code>, ${f.matchedPositives} matched positive candidate, score <code>${f.score.toFixed(3)}</code> vs threshold <code>${f.threshold.toFixed(3)}</code>). Every other reachable miss (${f.reachableMisses - 1} more within ceiling) is smaller; ${f.unreachableNodules} additional test nodules have no V2 candidate.<br>` +
      `<b>Observation only.</b> The crop’s later slices include very bright tissue (values up to +1,000 HU) at one edge; whether that affected the score is untested. No clinical labels are assigned.`,
  };
}
