export function createBeat05(m) {
  const a = m.aug;
  const p = m.pilot;
  const framing = {
    shortTitle: 'Small Data Misled Us',
    headline: 'Small data misled us.',
    state: {
      pilotFlip: 1,
      orbit: 0.25,
    },
    camera: [0, 0.72, 7.6],
    lookAt: [0, 0.22, 0],
  };

  if (!a.available) {
    return {
      ...framing,
      dataMissing: true,
      subtitle: `On subset0 noise looked better (${p.label}); subsets 0–5: data missing.`,
      metric: 'subsets 0–5: data missing',
      notes: '<b>Data missing.</b> Failed to load one or more of the four <code>subsets 0–5</code> augmentation <code>eval_val.json</code> files; no fallback numbers are substituted.',
    };
  }

  return {
    ...framing,
    subtitle: 'On subset0 noise looked better; on subsets 0–5 both seeds favor no noise. Small but consistent.',
    metric: `subsets 0–5: ${a.noiseS1}, ${a.noiseS2} / ${a.total} noise · ${a.nonoiseS1}, ${a.nonoiseS2} / ${a.total} no noise`,
    notes:
      `<b>Early pilot caveat (${p.label}).</b> On an earlier single-subset <code>subset0</code> pilot (author notes only, without a recorded JSON), adding <code>${a.noiseHu.toFixed(0)}</code> HU Gaussian noise appeared ahead by a single positive candidate at <code>t=${p.threshold}</code>: <code>${p.noiseFound}/${p.total}</code> vs <code>${p.noNoiseFound}/${p.total}</code>. Those are ${p.unit}, not nodules at a false-alarm budget, so the two groups on screen do not share a scale.<br>` +
      `<b>Six-subset reversal.</b> Scaling to subsets 0–5 (${a.valScans} validation scans, ${a.total} nodules) favored no noise on both seeds (nodules at <code>≤${a.maxFpPerScan}</code> false alarms/scan): no noise scored <code>${a.nonoiseS1}/${a.total}</code> &amp; <code>${a.nonoiseS2}/${a.total}</code> (candidate recall <code>${a.nonoiseS1CandRecall.toFixed(3)}</code> &amp; <code>${a.nonoiseS2CandRecall.toFixed(3)}</code>) vs noise <code>${a.noiseS1}/${a.total}</code> &amp; <code>${a.noiseS2}/${a.total}</code> (<code>${a.noiseS1CandRecall.toFixed(3)}</code> &amp; <code>${a.noiseS2CandRecall.toFixed(3)}</code>) — exceeding both configs’ seed-to-seed spread under STORY.md §8.`,
  };
}
