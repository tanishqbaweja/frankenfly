// Screen-reader announcements and focus moves, shared by the Lab and the Operating table.

let pending = 0;

/** Say a short result once, politely, through the page's live region (#srAnnounce). */
export function announce(text) {
  const el = document.getElementById('srAnnounce');
  if (!el || !text) return;
  clearTimeout(pending);
  el.textContent = '';
  pending = setTimeout(() => { el.textContent = text; }, 80);   // emptied first, so the same words are spoken again
}

/** The last click came from the keyboard (Enter or Space give a click with detail 0): keep the page where it is, so
 * the control keeps its place on screen, and say the result instead of scrolling to it. */
export const keyboardClick = () => !!window.__kbdClick;
document.addEventListener('click', (ev) => { window.__kbdClick = ev.detail === 0; }, true);

/** Move focus to an element without scrolling; it gets tabindex -1 if it cannot take focus. */
export function focusQuietly(el) {
  if (!el || el.hidden) return;
  if (!el.matches('a[href], button, input, select, textarea, [tabindex]')) el.setAttribute('tabindex', '-1');
  el.focus({ preventScroll: true });
}

/** Focus left the page (it sat on a control that was just hidden): true when it is on the body or inside `root`. */
export const focusLostIn = (root) => document.activeElement === document.body || !document.activeElement
  || (root && root.contains(document.activeElement) && !document.activeElement.offsetParent);
