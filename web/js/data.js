// Loading web/data (written by tools/export_data.py; never edited by hand).
const cache = new Map();

export async function fetchJSON(url) {
  if (cache.has(url)) return cache.get(url);
  const p = fetch(url).then((r) => {
    if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
    return r.json();
  });
  cache.set(url, p);
  p.catch(() => cache.delete(url));
  return p;
}

export async function loadSetups() {
  return fetchJSON('data/setups.json');
}

/** The run for a switchboard state, or null. Never invents a run that was not simulated. */
export function runFor(setups, { brain, walk, senses }) {
  const s = setups.setups.find((x) => x.walk === walk && x.senses === senses);
  if (!s || !s.runs[brain]) return null;
  return { setup: s, run: s.runs[brain], brain };
}

export async function loadNeuro(run) {
  return fetchJSON(`data/${run.dir}neuro.json`);
}
