// Honesty lint: flags overclaiming words and third-party game names in user-facing text.
// Rules: .kiro/steering/science-honesty.md. Run: node tools/honesty_lint.mjs  (exit 1 on any finding)
// Scope: the app's own user-facing files. The arena's labels (web/arena/, initial simulation phase) were vetted by that work's
// independent verify passes and are not rescanned here.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const FILES = ['web/index.html', 'web/data/setups.json', 'web/data/live/live.json', 'README.md', 'engine/RESULTS.md',
  ...fs.readdirSync(path.join(ROOT, 'web/js')).filter((f) => f.endsWith('.js')).map((f) => `web/js/${f}`),
  ...fs.readdirSync(path.join(ROOT, 'web/js/live')).filter((f) => f.endsWith('.js')).map((f) => `web/js/live/${f}`)];

const RULES = [
  { id: 'conscious', re: /\bconscious(ness)?\b/i, why: 'never claim consciousness' },
  { id: 'upload', re: /\buploa?d(ed|ing)?\b/i, why: 'nothing was uploaded; it is a model on a wiring map' },
  { id: 'think', re: /\b(thinks|thinking)\b/i, why: 'the model does not think' },
  { id: 'learn', re: /\b(learns|learned|learnt|learning)\b/i, why: 'the model does not learn', allow: [/no learning/i] },
  { id: 'smart', re: /\bsmart\b/i, why: 'no intelligence claims' },
  { id: 'sees', re: /\b(sees|seeing)\b/i, why: 'it gets our eye model, it does not see' },
  { id: 'taste', re: /\b(tastes?|tasting|tasted)\b/i, why: 'say sugar-sensing cells switched on' },
  { id: 'eat', re: /\b(eats?|eaten|eating)\b/i, why: 'say coin touched or used up' },
  { id: 'dodge', re: /\b(dodged?|dodges|dodging|escaped)\b/i, why: 'say cleared; luck is not a dodge',
    allow: [/not a dodge/i, /never call/i] },
  { id: 'trademark', re: /\b(mario|nintendo|minecraft|goomba|luigi|bowser|doom)\b/i, why: 'no third-party trademarks' },
];

// strip what is not user-facing: HTML tags' attributes are kept (alt/aria text matters); in JS keep only string literals
function userText(file, src) {
  if (!file.endsWith('.js')) return src.split('\n');
  const lines = src.split('\n');
  return lines.map((l) => {
    const t = l.trim();
    if (t.startsWith('//') || t.startsWith('*') || t.startsWith('/*')) return '';
    const strs = l.match(/(['"`])(?:\\.|(?!\1).)*\1/g) || [];
    return strs.join(' ');
  });
}

let findings = 0;
for (const rel of FILES) {
  const p = path.join(ROOT, rel);
  if (!fs.existsSync(p)) continue;
  const lines = userText(rel, fs.readFileSync(p, 'utf8'));
  lines.forEach((line, i) => {
    if (line.includes('honesty-lint: quoted')) return;   // a line that quotes the rules themselves
    for (const r of RULES) {
      if (!r.re.test(line)) continue;
      if (r.allow && r.allow.some((a) => a.test(line))) continue;
      findings++;
      const m = line.match(r.re)[0];
      console.log(`${rel}:${i + 1}  [${r.id}] "${m}" (${r.why})`);
    }
  });
}
if (findings) { console.error(`honesty_lint: ${findings} finding(s)`); process.exit(1); }
console.log(`honesty_lint: OK (${FILES.length} files)`);
