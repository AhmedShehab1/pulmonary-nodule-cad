/**
 * Every sound is made in the browser: no recordings. A soft room tone runs underneath, and
 * each beat may add one cue. Sound stays off until the first key press, as browsers require.
 */
export function createSound() {
  let context = null;
  let master = null;
  let echo = null;
  let muted = false;

  function start() {
    if (context) {
      return;
    }
    const Audio = window.AudioContext || window.webkitAudioContext;
    if (!Audio) {
      return;
    }
    context = new Audio();
    master = context.createGain();
    master.gain.value = muted ? 0 : 0.5;
    const limiter = context.createDynamicsCompressor();
    master.connect(limiter).connect(context.destination);
    echo = createEcho();
    roomTone();
  }

  function createEcho() {
    const length = context.sampleRate * 3.2;
    const buffer = context.createBuffer(2, length, context.sampleRate);
    for (let channel = 0; channel < 2; channel++) {
      const data = buffer.getChannelData(channel);
      for (let i = 0; i < length; i++) {
        data[i] = (Math.random() * 2 - 1) * (1 - i / length) ** 3.2;
      }
    }
    const node = context.createConvolver();
    node.buffer = buffer;
    const wet = context.createGain();
    wet.gain.value = 0.5;
    node.connect(wet).connect(master);
    return node;
  }

  function out(gain) {
    gain.connect(master);
    gain.connect(echo);
  }

  /** A gain that rises over `attack` seconds and fades over `release`. */
  function envelope(at, { level, attack, hold = 0, release }) {
    const gain = context.createGain();
    gain.gain.setValueAtTime(0.0001, at);
    gain.gain.exponentialRampToValueAtTime(level, at + attack);
    gain.gain.setValueAtTime(level, at + attack + hold);
    gain.gain.exponentialRampToValueAtTime(0.0001, at + attack + hold + release);
    out(gain);
    return gain;
  }

  function tone(frequency, delay, shape, { type = 'sine', slide = 1 } = {}) {
    const at = context.currentTime + delay;
    const length = shape.attack + (shape.hold || 0) + shape.release;
    const oscillator = context.createOscillator();
    oscillator.type = type;
    oscillator.frequency.setValueAtTime(frequency, at);
    oscillator.frequency.exponentialRampToValueAtTime(frequency * slide, at + length);
    oscillator.connect(envelope(at, shape));
    oscillator.start(at);
    oscillator.stop(at + length + 0.1);
  }

  /** Filtered noise: air, water, steel. `from` and `to` are filter frequencies. */
  function air(delay, shape, { from, to = from, q = 0.8, type = 'bandpass' }) {
    const at = context.currentTime + delay;
    const length = shape.attack + (shape.hold || 0) + shape.release;
    const source = context.createBufferSource();
    source.buffer = noise();
    source.loop = true;
    const filter = context.createBiquadFilter();
    filter.type = type;
    filter.Q.value = q;
    filter.frequency.setValueAtTime(from, at);
    filter.frequency.exponentialRampToValueAtTime(to, at + length);
    source.connect(filter).connect(envelope(at, shape));
    source.start(at, Math.random());
    source.stop(at + length + 0.1);
  }

  let noiseBuffer = null;
  function noise() {
    if (!noiseBuffer) {
      noiseBuffer = context.createBuffer(1, context.sampleRate * 2, context.sampleRate);
      const data = noiseBuffer.getChannelData(0);
      for (let i = 0; i < data.length; i++) {
        data[i] = Math.random() * 2 - 1;
      }
    }
    return noiseBuffer;
  }

  function roomTone() {
    [[55, 0.030], [82.4, 0.018], [110.3, 0.010]].forEach(([frequency, level]) => {
      const oscillator = context.createOscillator();
      const gain = context.createGain();
      const sway = context.createOscillator();
      const depth = context.createGain();
      oscillator.frequency.value = frequency;
      gain.gain.value = level;
      sway.frequency.value = 0.05 + Math.random() * 0.06;
      depth.gain.value = level * 0.6;
      sway.connect(depth).connect(gain.gain);
      oscillator.connect(gain).connect(master);
      oscillator.start();
      sway.start();
    });
  }

  const chord = (notes, delay, level, release = 3.5) => notes.forEach((note, i) => tone(note, delay + i * 0.05, { level, attack: 0.5, release }));
  const chime = (count, spread, base, level) => {
    for (let i = 0; i < count; i++) {
      const step = [1, 1.125, 1.25, 1.5, 1.667, 2][Math.floor(Math.random() * 6)];
      tone(base * step, Math.random() * spread, { level, attack: 0.006, release: 0.9 });
    }
  };

  const CUES = {
    // Soft ticks while the lamp stutters, a warm chord once it stays on. No lamp hum: it sounds like a faulty cable.
    tube() {
      [0.25, 0.8, 0.97, 1.32, 1.62].forEach((at) => air(at, { level: 0.035, attack: 0.003, release: 0.06 }, { from: 2200, q: 1 }));
      chord([146.8, 220, 293.7], 1.6, 0.012, 5);
    },
    pass: () => air(0, { level: 0.07, attack: 1.2, release: 1.8 }, { from: 220, to: 620 }),
    lift() {
      air(0, { level: 0.10, attack: 1.6, release: 2.6 }, { from: 260, to: 1300 });
      chord([146.8, 220, 293.7], 2.4, 0.035, 4);
    },
    dive() {
      air(0, { level: 0.12, attack: 2.4, release: 3.2 }, { from: 700, to: 130, q: 0.6 });
      tone(65.4, 2.6, { level: 0.12, attack: 1.4, release: 4 });
    },
    sweep() {
      tone(180, 1.4, { level: 0.03, attack: 1, hold: 5, release: 2 }, { type: 'triangle', slide: 0.6 });
      setTimeout(() => chime(26, 6.5, 1200, 0.024), 1800);
    },
    drop: () => chime(30, 4.2, 420, 0.034),
    wind: () => air(1.4, { level: 0.08, attack: 3, hold: 2, release: 5 }, { from: 420, to: 520, q: 0.5 }),
    level() {
      air(1.4, { level: 0.14, attack: 0.8, hold: 1.6, release: 1.4 }, { from: 120, to: 90, q: 0.5, type: 'lowpass' });
      tone(48, 4.2, { level: 0.2, attack: 0.02, release: 1.6 });
    },
    lights: () => chime(34, 3.6, 880, 0.026),
    warm: () => chord([196, 246.9, 293.7, 392], 0.3, 0.032),
    laser: () => [1.2, 2.2, 3.2].forEach((at, i) => tone(330 * (1 + i * 0.25), at, { level: 0.03, attack: 0.05, release: 1.6 }, { type: 'triangle' })),
    tick: () => [0.7, 1.2, 1.7].forEach((at) => tone(1400, at, { level: 0.055, attack: 0.002, release: 0.12 })),
    leaf: () => { for (let i = 0; i < 28; i++) air(2.6 + i * 0.27, { level: 0.05, attack: 0.004, release: 0.06 }, { from: 2600 + (i % 4) * 300, q: 1.4 }); },
    race() {
      for (let i = 0; i < 24; i++) tone(300, 3.4 + i * 0.341, { level: 0.045, attack: 0.003, release: 0.09 }, { type: 'triangle' });
      air(3.4, { level: 0.09, attack: 0.05, release: 0.5 }, { from: 1800, to: 5200 });
    },
    hall: () => chord([73.4, 110, 146.8], 0.2, 0.05, 6),
    gate() {
      air(1.2, { level: 0.16, attack: 0.5, hold: 1.6, release: 0.5 }, { from: 180, to: 110, q: 0.7 });
      tone(41, 3.7, { level: 0.42, attack: 0.008, release: 2.6 }, { slide: 0.7 });
      air(3.7, { level: 0.2, attack: 0.004, release: 0.5 }, { from: 420, to: 160 });
    },
    open() {
      tone(41, 1.1, { level: 0.25, attack: 0.01, release: 1.6 });
      air(1.2, { level: 0.15, attack: 0.6, hold: 2, release: 0.8 }, { from: 110, to: 190, q: 0.7 });
      chord([146.8, 220, 293.7, 440], 3, 0.03, 5);
    },
    corridor() {
      tone(82.4, 0.4, { level: 0.08, attack: 2, hold: 4, release: 5 }, { type: 'triangle' });
      setTimeout(() => chime(40, 8, 660, 0.017), 1500);
    },
    verdict: () => chord([130.8, 196, 261.6, 329.6, 392], 1.6, 0.04, 6),
    off: () => tone(98, 0.2, { level: 0.12, attack: 0.01, release: 2.2 }, { slide: 0.5 }),
    shuffle: () => { for (let i = 0; i < 30; i++) air(0.5 + Math.random() * 3.4, { level: 0.055, attack: 0.004, release: 0.08 }, { from: 1200 + Math.random() * 2200, q: 1.2 }); },
    sea: () => [0, 4, 8].forEach((at) => air(at, { level: 0.07, attack: 2.2, release: 3 }, { from: 380, to: 900, q: 0.4 })),
    tide() {
      air(0.6, { level: 0.11, attack: 4, release: 3 }, { from: 240, to: 760, q: 0.4 });
      air(7.4, { level: 0.08, attack: 1.6, release: 4 }, { from: 760, to: 260, q: 0.4 });
    },
    out: () => { for (let i = 0; i < 26; i++) tone(700 - i * 14, 2 + i * 0.13, { level: 0.032, attack: 0.004, release: 0.5 }); },
    glass: () => [1568, 2349, 3136].forEach((f, i) => tone(f, 1 + i * 0.09, { level: 0.034, attack: 0.004, release: 2.4 })),
    home() {
      air(0, { level: 0.09, attack: 1.6, release: 3 }, { from: 1200, to: 240 });
      chord([130.8, 196, 261.6, 329.6, 523.3], 5.6, 0.045, 7);
    },
  };

  return {
    start,
    play(name) {
      const cue = context && !muted ? CUES[name] : null;
      if (cue) {
        cue();
      }
    },
    toggle() {
      muted = !muted;
      if (master) {
        master.gain.setTargetAtTime(muted ? 0 : 0.5, context.currentTime, 0.08);
      }
      return muted;
    },
  };
}
