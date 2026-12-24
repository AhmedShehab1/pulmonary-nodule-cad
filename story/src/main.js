import { waitForFonts } from '../../presentation/shared/fonts.js';
import { createMotionPreference } from '../../presentation/shared/motion.js';
import { loadAssets } from './assets.js';
import { createDirector } from './film/director.js';
import { createScript } from './film/script/index.js';
import { createChest } from './film/sets/chest.js';
import { createHall } from './film/sets/hall.js';
import { createNetwork } from './film/sets/network.js';
import { createRace } from './film/sets/race.js';
import { createSea } from './film/sets/sea.js';
import { createValley } from './film/sets/valley.js';
import { createExamWall, createStudyWall } from './film/sets/wall.js';
import { createSound } from './film/sound.js';
import { createType } from './film/type.js';
import { createProof } from './proof/index.js';
import { createUi, stillSource } from './ui.js';

const SETS = {
  chest: createChest, race: createRace, hall: createHall, network: createNetwork, wall: createStudyWall, sea: createSea, valley: createValley, exam: createExamWall,
};
const READING_WORDS_PER_SECOND = 2.6;
const byId = (id) => document.getElementById(id);

/** Turns the tags of a beat into screen positions for this frame. */
function placeTags(beat, { t, project }) {
  return (beat.tags ? beat.tags(t) : []).map((tag) => ({ ...tag, ...(tag.world ? project(tag.world) : {}) }));
}

function hasWebGl2() {
  try {
    return Boolean(document.createElement('canvas').getContext('webgl2'));
  } catch {
    return false;
  }
}

/** The moving film. */
function createLivePicture({ assets, beats, type, isReduced }) {
  const director = createDirector({ canvas: byId('stage'), beats, makeSet: (name, gpu) => SETS[name](gpu, assets), isReduced });

  /** Draws every beat once behind the loading bar, so nothing has to wait later. */
  async function prepare(onProgress) {
    for (let i = 0; i < beats.length; i++) {
      director.prepare(i);
      onProgress((i + 1) / beats.length);
      await new Promise((resolve) => { requestAnimationFrame(resolve); });
    }
  }

  return {
    director,
    prepare,
    go: (index) => director.go(index),
    frame: (index, stamp) => type.pin(placeTags(beats[index], director.frame(stamp))),
    still: (index, t) => type.pin(placeTags(beats[index], director.still(index, t))),
  };
}

/** Prepared stills, for browsers without WebGL 2. */
function createStillPicture() {
  const image = Object.assign(document.createElement('img'), { id: 'still', alt: '' });
  byId('stage').replaceWith(image);
  return { prepare() {}, go: (index) => { image.src = stillSource(index); }, frame() {}, still() {} };
}

/** Time to look and to read, for the mode that plays by itself. */
function dwell(beat) {
  const words = `${beat.title} ${beat.caption}`.replace(/<[^>]+>/g, ' ').split(/\s+/).length;
  return Math.max(beat.hold || 0, (beat.wait || 0) + Math.max(beat.move || 0, 3) + words / READING_WORDS_PER_SECOND);
}

function createShow({ beats, picture, type, proof, sound, ui, motion }) {
  let index = -1;
  let held = false;
  let auto = false;
  let autoAt = 0;

  const refresh = () => ui.update(index, proof.isOpen() ? proof.notes() : null);

  function go(next, options) {
    const clamped = Math.max(0, Math.min(beats.length - 1, next));
    proof.close();
    if (clamped === index) {
      refresh();
      return;
    }
    index = clamped;
    autoAt = performance.now() + dwell(beats[index]) * 1000;
    picture.go(index);
    type.show(beats[index], options);
    sound.play(beats[index].sound);
    window.history.replaceState(null, '', `#${index + 1}`);
    refresh();
  }

  function next() {
    if (proof.isOpen()) {
      proof.close();
      refresh();
    } else {
      go(index + 1);
    }
  }

  function details() {
    if (proof.isOpen()) {
      proof.step();
    } else if (!proof.open(beats[index].proof || [])) {
      ui.say('This scene has no details page');
    }
    refresh();
  }

  function setAuto(on) {
    auto = on;
    autoAt = performance.now() + dwell(beats[index]) * 1000;
    ui.say(on ? 'Playing by itself. Press A to stop' : 'Stopped');
  }

  function frame(stamp) {
    requestAnimationFrame(frame);
    if (held) {
      return;
    }
    if (proof.isOpen()) {
      proof.frame(performance.now());
      return;
    }
    picture.frame(index, stamp);
    if (auto && performance.now() > autoAt) {
      if (index === beats.length - 1) {
        setAuto(false);
      } else {
        go(index + 1);
      }
    }
  }

  /** Freezes the film at an exact moment, for stills and tests. */
  function still(at, t) {
    held = true;
    index = at;
    type.show(beats[at], { instant: true });
    picture.still(at, t);
  }

  return {
    go, next, back: () => (proof.isOpen() ? next() : go(index - 1)), details, still, refresh,
    /** Up and down scroll inside a details page; down also opens it. */
    scroll(step) {
      if (proof.isOpen()) {
        proof.scroll(step);
      } else if (step < 0) {
        details();
      }
    },
    toggleAuto: () => setAuto(!auto),
    closeProof: () => { proof.close(); refresh(); },
    toggleMotion: () => ui.say(motion.toggle() ? 'Reduced motion on' : 'Reduced motion off'),
    start: () => requestAnimationFrame(frame),
    index: () => index,
  };
}

function toggleFullscreen() {
  if (document.fullscreenElement) {
    document.exitFullscreen();
  } else {
    document.documentElement.requestFullscreen().catch(() => {});
  }
}

function bindKeys({ show, ui, sound, proof, last }) {
  const keys = {
    ArrowRight: show.next, ' ': show.next, PageDown: show.next, Enter: show.next,
    ArrowLeft: show.back, PageUp: show.back,
    ArrowDown: () => show.scroll(-1), ArrowUp: () => show.scroll(1),
    Home: () => show.go(0), End: () => show.go(last),
    d: show.details, n: ui.toggleNotes, g: ui.toggleOverview, o: ui.toggleOverview, a: show.toggleAuto,
    s: () => ui.say(sound.toggle() ? 'Sound off' : 'Sound on'),
    f: toggleFullscreen, m: show.toggleMotion, h: ui.toggleHelp, '?': ui.toggleHelp,
    Escape: () => ui.close() || show.closeProof(),
  };
  window.addEventListener('keydown', (event) => {
    const action = [event.metaKey, event.ctrlKey, event.altKey].some(Boolean) ? null : keys[event.key] || keys[event.key.toLowerCase()];
    if (action) {
      event.preventDefault();
      sound.start();
      action();
    }
  });
}

function bindPointer({ show, sound, proof }) {
  let startX = 0;
  window.addEventListener('click', (event) => {
    if (!event.target.closest('button, a, .panel, .proof-text')) {
      sound.start();
      show.next();
    }
  });
  window.addEventListener('touchstart', (event) => { startX = event.touches[0].clientX; }, { passive: true });
  window.addEventListener('touchend', (event) => {
    if (event.changedTouches[0].clientX - startX > 60) {
      show.go(show.index() - 1);
    }
  }, { passive: true });
  window.addEventListener('wheel', (event) => proof.isOpen() && proof.scroll(-Math.sign(event.deltaY)), { passive: true });
}

function firstBeat(count) {
  const wanted = Number(window.location.hash.slice(1)) || Number(new URLSearchParams(window.location.search).get('beat')) || 1;
  return Math.max(0, Math.min(count - 1, Math.round(wanted) - 1));
}

async function boot() {
  const [assets] = await Promise.all([loadAssets(), waitForFonts()]);
  const { beats } = createScript(assets);
  const motion = createMotionPreference();
  const type = createType(byId('film'));
  const sound = createSound();
  const proof = createProof({ root: byId('proof'), assets, isReduced: motion.isReduced });
  const picture = hasWebGl2() ? createLivePicture({ assets, beats, type, isReduced: motion.isReduced }) : createStillPicture();
  const actions = {};
  const ui = createUi({ root: byId('ui'), beats, actions });
  const show = createShow({ beats, picture, type, proof, sound, ui, motion });
  Object.assign(actions, {
    details: show.details, notes: ui.toggleNotes, overview: ui.toggleOverview, next: show.next, jump: show.go,
    sound: () => { sound.start(); ui.say(sound.toggle() ? 'Sound off' : 'Sound on'); },
  });
  bindKeys({ show, ui, sound, proof, last: beats.length - 1 });
  bindPointer({ show, sound, proof });

  const still = new URLSearchParams(window.location.search).has('still');
  if (!still) {
    const bar = byId('loading');
    await picture.prepare((share) => bar.style.setProperty('--share', share));
  }
  document.body.classList.add('open');
  show.go(firstBeat(beats.length), { delay: 0 });
  if (!still) {
    show.start();
    setTimeout(() => ui.say('Right arrow to continue. D shows the details behind a scene. A plays it by itself', 7), 3200);
  }
  window.__film = { ...show, beats, proof, picture };
  document.body.classList.toggle('no-webgl', !hasWebGl2());
  document.body.dataset.ready = 'true';
}

boot().catch((error) => {
  byId('film').innerHTML = `<div class="film-text at-left on"><h1 class="film-title">The film could not load</h1><p class="film-caption">${error.message}</p></div>`;
  throw error;
});
