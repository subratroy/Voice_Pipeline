"""Everything the assistant can do in Google Chrome: look at the tab, read its links,
load an address, go back, scroll, move a video, press a button, and close a tab it
opened. It can put text in an empty message box in Google Chat, Gmail or Gemini, but not send it.

SAFETY
  * The scripts are fixed text. Addresses are passed as arguments, never pasted in.
  * go() and go_pdf() are the only ways to load a page. go() takes only https:// web
    addresses, as a javascript: address could act inside a page you are logged in to;
    go_pdf() takes only a real PDF file in your home folder.
  * It loads over a tab only if the assistant opened that tab. Anything else gets
    a new tab, so a half-written email or form is never replaced.
  * press() takes only a number from buttons(). It stands for the button, its label,
    any dialog around it and the page address, so if any of those has changed since
    it was read, nothing is pressed. mac_actions decides which may be pressed.
  * draft() inserts text and nothing else: no keys, so no Enter, and no click. Line
    breaks are refused, because in Chat they could send the message.
  * edit() uses Chrome's own select all, copy and paste, never cut or undo. Paste works
    only in a tab the assistant opened, on the sites in PASTE_HOSTS.
  * Text on the page is untrusted. The model sees some of it to choose what to click,
    but it can only answer with a number or a name, which mac_actions checks.

Reading links needs View > Developer > Allow JavaScript from Apple Events; the
rest does not.
"""

from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path
from urllib.parse import urlsplit

_ACTIVE = """on run argv
if application "Google Chrome" is not running then return ""
tell application "Google Chrome"
if (count of windows) is 0 then return ""
set t to active tab of front window
return (id of t as text) & linefeed & (URL of t) & linefeed & (loading of t as text)
end tell
end run"""

_GO = """on run argv
set {address, place, mine} to argv
tell application "Google Chrome"
activate
if place is "incognito" then
set w to make new window with properties {mode:"incognito"}
set URL of active tab of w to address
else if place is "window" or (count of windows) is 0 then
set w to make new window
set URL of active tab of w to address
else
set w to front window
if place is "here" and mine contains ("," & (id of active tab of w as text) & ",") then
set URL of active tab of w to address
else
tell w to make new tab at end of tabs with properties {URL:address}
end if
end if
return id of active tab of w as text
end tell
end run"""

_BACK = """on run argv
tell application "Google Chrome" to go back active tab of front window
end run"""

# Closes the tab only if it is still the one meant.
_CLOSE = """on run argv
tell application "Google Chrome"
set t to active tab of front window
if (id of t as text) is item 1 of argv then close t
end tell
end run"""

_EDIT = """on run argv
set {mine, act} to argv
tell application "Google Chrome"
set t to active tab of front window
if (id of t as text) is not mine then return "moved"
if act is "select all" then tell t to select all
if act is "copy" then tell t to copy selection
if act is "paste" then tell t to paste selection
end tell
return "done"
end run"""

_READ = """on run argv
tell application "Google Chrome"
return execute front window's active tab javascript (item 1 of argv)
end tell
end run"""

_READ_LINKS = r"""(() => {
  const clean = s => (s || '').replace(/\s+/g, ' ').trim();
  const heads = 'h1,h2,h3,h4', found = new Map(), here = location.href.split('#')[0];
  for (const a of document.querySelectorAll('a[href]')) {
    if (!a.getClientRects().length || !a.href.startsWith('https:')) continue;
    const u = new URL(a.href);
    const v = /(^|\.)youtube\.com$/.test(u.hostname) && u.pathname === '/watch'
      ? u.searchParams.get('v') : null;
    const key = v || u.href.split('#')[0];
    if (key === here) continue;
    const inner = a.querySelector(heads), head = !!(inner || a.closest(heads));
    const img = a.querySelector('img[alt]');
    const text = clean((inner || a).innerText || a.getAttribute('aria-label') || a.title
      || (img && img.alt)).slice(0, 150);
    const old = found.get(key);
    if (!text || (old && (old.head || !head))) continue;
    let near = '';
    for (let p = a, i = 0; p && i < 8; p = p.parentElement, i++) {
      const t = clean(p.innerText);
      if (t.length > 400) break;
      near = t;
    }
    found.set(key, {text, head, near, nav: !!a.closest('nav,header,footer,aside'),
      url: v ? 'https://www.youtube.com/watch?v=' + v : u.href});
    if (found.size >= 600) break;
  }
  const mails = [];                         // Gmail's rows are not links, but have an address
  if (location.hostname === 'mail.google.com') {
    const box = (location.pathname.match(/^\/mail\/u\/\d+\//) || ['/mail/u/0/'])[0];
    for (const e of document.querySelectorAll('tr [data-legacy-thread-id]')) {
      const id = e.getAttribute('data-legacy-thread-id'), row = e.closest('tr');
      if (!/^[0-9a-f]{8,20}$/.test(id) || !row.getClientRects().length) continue;
      const text = clean(row.innerText).slice(0, 150);
      mails.push({text, head: true, near: text, nav: false,
        url: 'https://mail.google.com' + box + '#all/' + id});
    }
  }
  return JSON.stringify({page: here, links: [...mails, ...found.values()]});
})()"""


_FIND_BUTTONS = r"""
  const clean = s => (s || '').replace(/\s+/g, ' ').trim();
  const shown = e => e.getClientRects().length > 0;
  const sensitive = [...document.querySelectorAll(
    'input[type=password],input[autocomplete^="cc-"],input[autocomplete="one-time-code"]')].some(shown);
  const all = [], found = [], same = {};
  for (const e of document.querySelectorAll('button,summary,[role=button],[role=tab],'
      + '[role=menuitem],[role=link]:not(a),input[type=button],input[type=submit],a[href^="#"]')) {
    if (!shown(e) || e.disabled || e.getAttribute('aria-disabled') === 'true') continue;
    if (e.tagName === 'A' && /^(?!#)/.test(e.getAttribute('href') || '#')) continue;
    const text = clean(e.innerText || e.value), aria = clean(e.getAttribute('aria-label'));
    const tip = clean(e.title || e.getAttribute('data-title-no-tooltip'));
    const box = e.closest('dialog,[role=dialog],[role=alertdialog],[aria-modal=true]');
    const form = e.form || e.closest('form');
    const b = {text: text.slice(0, 80), aria: aria.slice(0, 120), tip: tip.slice(0, 80),
      dialog: box ? clean(box.innerText).slice(0, 600) : '', sensitive,
      form: !!form && !(form.getAttribute('role') === 'search' || form.closest('[role=search]'))};
    const id = JSON.stringify([b, location.href]);     // twins are told apart by order
    same[id] = (same[id] || 0) + 1;
    let h = 7;
    for (const c of id + same[id]) h = (h * 31 + c.charCodeAt(0)) % 2147483647;
    b.key = h; all.push(e); found.push(b);
    if (found.length >= 500) break;
  }
"""
_LIST_BUTTONS = "(() => {" + _FIND_BUTTONS + "return JSON.stringify(found); })()"
_PRESS = ("(() => {" + _FIND_BUTTONS + "const i = found.findIndex(b => b.key === KEY);"
          "if (i < 0) return 'gone'; all[i].click(); return 'pressed'; })()")

_SCROLL = """(() => {
  let box = document.scrollingElement;
  if (box.scrollHeight <= box.clientHeight + 50)          // the page scrolls inside a panel
    for (const e of document.querySelectorAll('div,main,section'))
      if (e.scrollHeight > e.clientHeight + 50 && /auto|scroll/.test(getComputedStyle(e).overflowY)
          && e.clientHeight * e.clientWidth > innerHeight * innerWidth / 3) { box = e; break; }
  box.scrollBy({top: PERCENT * innerHeight / 100, behavior: 'smooth'});
})()"""

_SEEK = """(() => {
  if (document.querySelector('.ad-showing')) return 'ad';
  const v = [...document.querySelectorAll('video')].find(e => e.getClientRects().length && e.duration);
  if (!v) return 'none';
  v.currentTime = Math.min(v.duration - 1, Math.max(0, SECONDS + (RELATIVE ? v.currentTime : 0)));
  return 'moved';
})()"""

DRAFT_HOSTS = ("chat.google.com", "mail.google.com", "gemini.google.com")
PASTE_HOSTS = (*DRAFT_HOSTS, "docs.google.com")
# TEXT, TITLE and BEFORE become JSON strings. With no TEXT it only looks. BEFORE is what
# the assistant itself wrote there earlier: anything else in the box is left alone.
_DRAFT = """(() => {
  const text = TEXT, title = TITLE, before = BEFORE, docs = [document];
  const plain = s => s.replace(/\\s+/g, ' ').trim();
  if (!['chat.google.com', 'mail.google.com', 'gemini.google.com'].includes(location.hostname)) return '{"state": "site"}';
  for (const f of document.querySelectorAll('iframe'))
    try { if (f.contentDocument) docs.push(f.contentDocument); } catch (e) {}
  let boxes = docs.flatMap(d => [...d.querySelectorAll('[contenteditable=true][role=textbox]')])
    .filter(e => e.getClientRects().length);
  const focused = boxes.filter(e => e.ownerDocument.activeElement === e);
  if (boxes.length > 1 && focused.length === 1) boxes = focused;
  const say = state => JSON.stringify({state, title: document.title});
  if (boxes.length !== 1) return say(boxes.length ? 'many' : 'none');
  const box = boxes[0];
  const now = plain(box.innerText);
  if (now !== plain(before)) return say(now ? 'full' : 'gone');
  if (!text) return say('ready');
  if (document.title !== title) return say('changed');
  box.focus();
  const at = box.ownerDocument.getSelection();
  at.selectAllChildren(box);
  at.collapseToEnd();
  box.ownerDocument.execCommand('insertText', false, before ? ' ' + text : text);
  return say(plain(box.innerText) !== now ? 'typed' : 'failed');
})()"""

_mine: set[str] = set()      # ids of the tabs the assistant opened


class Unavailable(Exception):
    """Chrome could not do it; the message is fit to say out loud."""


def _run(script: str, *args: str) -> str:
    try:
        r = subprocess.run(["/usr/bin/osascript", "-e", script, *args],
                           capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        raise Unavailable("Chrome isn't answering.") from None
    if "JavaScript through AppleScript is turned off" in r.stderr:
        raise Unavailable("I can't see the page. In Chrome's View menu, under Developer, "
                          "turn on Allow JavaScript from Apple Events.")
    if r.returncode:
        raise Unavailable("Sorry, Chrome wouldn't do that.")
    return r.stdout.strip()


def is_web_address(url: str) -> bool:
    try:
        u = urlsplit(url)
        host, port = u.hostname or "", u.port
    except ValueError:
        return False
    return (u.scheme == "https" and port in (None, 443) and "@" not in u.netloc
            and re.fullmatch(r"(?:[a-z0-9-]+\.)+[a-z][a-z0-9-]+", host) is not None
            and not host.endswith((".local", ".internal", ".lan", ".home"))
            and len(url) <= 2000 and re.search(r"[\s\x00-\x1f]", url) is None)


def go(url: str, place: str = "here") -> None:
    """Load a web address: here (own tab, else a new one), tab, window or incognito."""
    if not is_web_address(url) or place not in ("here", "tab", "window", "incognito"):
        raise Unavailable("Sorry, I can't open that address.")
    _mine.add(_run(_GO, url, place, "," + ",".join(_mine) + ","))


def go_pdf(path: Path, page: int) -> None:
    """Show a PDF from the home folder at a page, in the tab already showing it if any."""
    real = path.resolve()
    if not (real.suffix.lower() == ".pdf" and real.is_file() and real.is_relative_to(Path.home())):
        raise Unavailable("I can only do that with a PDF in your home folder.")
    here = own_page().split("#")[0] == real.as_uri()
    _mine.add(_run(_GO, f"{real.as_uri()}#page={int(page)}", "here" if here else "tab",
                   "," + ",".join(_mine) + ","))


def own_page() -> str:
    """The address showing, if it is in a tab the assistant opened; else empty."""
    tab, url, _ = (_run(_ACTIVE).splitlines() + ["", "", ""])[:3]
    return url if tab in _mine else ""


def page() -> str:
    """The address showing, in anyone's tab; empty if Chrome has no window."""
    return (_run(_ACTIVE).splitlines() + ["", ""])[1]


def scroll(percent: int) -> None:
    """Scroll by this much of the window's height; negative is up."""
    _run(_READ, _SCROLL.replace("PERCENT", str(int(percent))))


def edit(act: str) -> bool:
    """Select all, copy or paste in the tab showing. False if another tab came forward."""
    tab, url, _ = (_run(_ACTIVE).splitlines() + ["", "", ""])[:3]
    if act not in ("select all", "copy", "paste"):
        raise Unavailable("Sorry, I can't do that.")
    if act == "paste" and (tab not in _mine or urlsplit(url).hostname not in PASTE_HOSTS):
        raise Unavailable("I can only paste in Google Docs, Chat, Gmail or Gemini, in a tab I opened.")
    return _run(_EDIT, tab, act) == "done"


def seek(seconds: int, relative: bool) -> str:
    """Move the video on the page: 'moved', 'none' if there is no video, or 'ad'."""
    return _run(_READ, _SEEK.replace("SECONDS", str(int(seconds)))
                .replace("RELATIVE", "1" if relative else "0"))


def draft(text: str = "", title: str = "", before: str = "") -> dict:
    """Look for the one message box, or put text in it if the page still has this title.

    The box must be empty, or hold exactly before, which the assistant wrote.

    Returns its state and the page title; see _DRAFT.
    """
    if re.search(r"[\x00-\x1f\x7f\x85\u2028\u2029]", text) or len(text) > 1000:
        raise Unavailable("Sorry, I can't type that.")
    try:
        # Last placeholder first, so text put in cannot contain one still to be replaced.
        return json.loads(_run(_READ, _DRAFT.replace("BEFORE", json.dumps(before), 1)
                               .replace("TITLE", json.dumps(title), 1)
                               .replace("TEXT", json.dumps(text), 1)))
    except ValueError:
        raise Unavailable("Sorry, I couldn't read this page.") from None


def close_own_tab() -> bool:
    """Close the tab showing, if the assistant opened it."""
    tab = (_run(_ACTIVE).splitlines() + [""])[0]
    if tab not in _mine:
        return False
    _run(_CLOSE, tab)
    _mine.discard(tab)
    return True


def back() -> bool:
    if not own_page():
        return False
    _run(_BACK)
    return True


def buttons() -> list[dict]:
    """The buttons, tabs and menus on the page showing."""
    try:
        return json.loads(_run(_READ, _LIST_BUTTONS))
    except ValueError:
        raise Unavailable("Sorry, I couldn't read this page.") from None


def press(key: int) -> bool:
    """Press the button buttons() gave this number, if it is still exactly the same."""
    return _run(_READ, _PRESS.replace("KEY", str(int(key)))) == "pressed"


def links() -> list[dict]:
    """The links on the page showing, in page order, once it has loaded."""
    for _ in range(16):
        state = _run(_ACTIVE).splitlines()
        if not state:
            raise Unavailable("Chrome isn't open.")
        if state[-1] != "true":
            break
        time.sleep(0.25)
    try:
        return json.loads(_run(_READ, _READ_LINKS))["links"]
    except (ValueError, KeyError, TypeError):
        raise Unavailable("Sorry, I couldn't read this page.") from None
