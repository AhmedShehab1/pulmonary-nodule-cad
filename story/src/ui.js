const HELP = [
  ['Right arrow, Space, click', 'next'],
  ['Left arrow', 'back'],
  ['D', 'the details behind this scene'],
  ['N', 'speaker notes'],
  ['G', 'all scenes'],
  ['A', 'play by itself'],
  ['S', 'sound on or off'],
  ['F', 'full screen'],
  ['M', 'reduced motion'],
  ['Esc', 'close'],
];

const BUTTONS = [
  ['details', 'Details'],
  ['notes', 'Notes'],
  ['overview', 'All scenes'],
  ['sound', 'Sound'],
  ['next', 'Next'],
];

const twoDigits = (n) => String(n).padStart(2, '0');

/** Address of a scene's still image, embedded in the offline file or next to the page. */
export function stillSource(index) {
  const embedded = window.__EMBEDDED_STORY__;
  const name = twoDigits(index + 1);
  return (embedded && embedded.stills && embedded.stills[name]) || `./stills/${name}.webp`;
}

function element(tag, className, parent) {
  const node = Object.assign(document.createElement(tag), { className });
  parent.append(node);
  return node;
}

/** Panels and buttons around the film. They stay out of sight until someone asks for them. */
export function createUi({ root, beats, actions }) {
  const notes = element('aside', 'panel notes', root);
  const grid = element('div', 'panel overview', root);
  const help = element('div', 'panel help', root);
  const bar = element('nav', 'bar', root);
  const credits = element('p', 'credits', root);
  const toast = element('p', 'toast', root);
  toast.setAttribute('role', 'status');
  help.innerHTML = HELP.map(([key, text]) => `<b>${key}</b><span>${text}</span>`).join('');
  bar.innerHTML = BUTTONS.map(([action, text]) => `<button type="button" data-action="${action}">${text}</button>`).join('');
  bar.addEventListener('click', (event) => {
    const { action } = event.target.dataset;
    if (action) {
      actions[action]();
    }
  });

  function buildGrid() {
    grid.innerHTML = beats
      .map((beat, i) => `<button type="button" data-index="${i}"><img loading="lazy" alt="" src="${stillSource(i)}"><span>${i + 1}</span> ${beat.title.replace(/<[^>]+>/g, '')}</button>`)
      .join('');
    grid.querySelectorAll('img').forEach((image) => image.addEventListener('error', () => image.classList.add('missing')));
  }
  grid.addEventListener('click', (event) => {
    const button = event.target.closest('button');
    if (button) {
      actions.jump(Number(button.dataset.index));
      grid.classList.remove('on');
    }
  });

  let toastTimer;
  function say(text, seconds = 2.4) {
    toast.textContent = text;
    toast.classList.add('on');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toast.classList.remove('on'), seconds * 1000);
  }

  function update(index, noteText) {
    const beat = beats[index];
    notes.innerHTML = `<p>${noteText || beat.notes || ''}</p><small>${index + 1} of ${beats.length}. Next: ${beats[index + 1] ? beats[index + 1].title : 'end'}</small>`;
    credits.textContent = beat.credits || '';
    credits.classList.toggle('on', Boolean(beat.credits));
    bar.querySelector('[data-action="details"]').hidden = !(beat.proof && beat.proof.length);
    grid.querySelectorAll('button').forEach((button, i) => button.toggleAttribute('aria-current', i === index));
  }

  let idle;
  function wake() {
    document.body.classList.remove('idle');
    clearTimeout(idle);
    idle = setTimeout(() => document.body.classList.add('idle'), 2600);
  }
  ['pointermove', 'touchstart'].forEach((name) => window.addEventListener(name, wake, { passive: true }));
  wake();

  const toggle = (panel) => () => panel.classList.toggle('on');
  return {
    say,
    update,
    toggleNotes: toggle(notes),
    toggleHelp: toggle(help),
    toggleOverview() {
      if (!grid.childElementCount) {
        buildGrid();
      }
      grid.classList.toggle('on');
      const active = grid.querySelector('[aria-current]');
      if (active && grid.classList.contains('on')) {
        active.scrollIntoView({ block: 'center' });
      }
    },
    /** Closes whatever is open; says whether there was anything to close. */
    close() {
      const open = [grid, help].filter((panel) => panel.classList.contains('on'));
      open.forEach((panel) => panel.classList.remove('on'));
      return open.length > 0;
    },
  };
}
