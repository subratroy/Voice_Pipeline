"""The only things the voice assistant can do to this Mac.

SAFETY MODEL: the language model is untrusted. It may only name one of the
ACTIONS below and give a few short words; code here decides what happens. There
is no action that deletes, moves, sends, saves or runs a command, so no model
mistake, no spoken trick and no text on a web page can reach one.

Keep it that way:
  * _launch(), _spotlight() and _clip() are the only places a process is started. All
    use a fixed Apple binary and an argument list, never a shell.
  * Every argument is looked up in, or rebuilt from, something trusted: apps
    from the installed list, sites from SITES, files from Spotlight's results.
  * Only the file types in VIEWERS are ever opened, and only in the Apple viewer
    named there. Everything else is just shown in Finder.
  * Links are opened by address. Risky-looking ones are refused, and all but
    YouTube videos and mails in Gmail wait for a spoken "yes".
  * Buttons in Chrome are the one thing that is pressed, in press_button(): NEVER
    ones are refused even with a "yes", HARMLESS ones are pressed at once in a tab
    the assistant opened, and everything else waits for a "yes".
  * draft_message() can fill an empty message box in Google Chat, Gmail or Gemini, or add
    to what it wrote there itself, with words the user said. It cannot send them, and the
    model is not offered this action.
  * edit() can select all, copy and paste, never cut. Paste is refused after "select all"
    in the same place, because it would replace everything there.
  * test_mac_actions.py fails if another way to start a process appears here.
"""

from __future__ import annotations

import difflib
import re
import subprocess
import time
from collections.abc import Callable
from decimal import Decimal, DivisionByZero, InvalidOperation
from pathlib import Path
from urllib.parse import parse_qs, quote_plus, urlsplit

import chrome
import pdf_pages

APP_DIRS = (Path("/Applications"), Path("/System/Applications"),
            Path("/System/Applications/Utilities"),
            Path("/System/Library/CoreServices/Finder.app"),
            Path("/System/Cryptexes/App/System/Applications"))

# Opening an app is harmless, but these exist to run commands, automate or share
# the Mac, or change disks, passwords and security, so they are never opened.
BLOCKED_APPS = re.compile(
    r"terminal|iterm|warp|ghostty|kitty|alacritty|console|script|automator|"
    r"shortcuts|disk|erase|migration|keychain|password|directory utility|"
    r"boot ?camp|install|remove|clean|jamf|globalprotect|screen ?sharing", re.I)

SPOKEN_APPS = {"chrome": "google chrome", "vs code": "visual studio code",
               "vscode": "visual studio code", "word": "microsoft word",
               "excel": "microsoft excel", "powerpoint": "microsoft powerpoint",
               "teams": "microsoft teams", "settings": "system settings",
               "system preferences": "system settings", "zoom": "zoom.us"}

# Home pages only. A site that is not listed becomes a web search instead, so a
# misheard address cannot land on a look-alike domain.
SITES = {s.split(".")[0]: s for s in (
    "youtube.com", "github.com", "google.com", "wikipedia.org", "linkedin.com",
    "amazon.in", "flipkart.com", "bbc.com", "reddit.com", "netflix.com",
    "stackoverflow.com", "huggingface.co", "x.com", "instagram.com",
    "facebook.com", "whatsapp.com", "claude.ai", "chatgpt.com", "notion.so",
    "nytimes.com", "espncricinfo.com", "medium.com")}
SITES |= {"gmail": "mail.google.com", "maps": "maps.google.com",
          "calendar": "calendar.google.com", "drive": "drive.google.com",
          "docs": "docs.google.com", "news": "news.ycombinator.com",
          "hacker news": "news.ycombinator.com", "bbc news": "bbc.com",
          "stack overflow": "stackoverflow.com", "gchat": "chat.google.com",
          "chat": "chat.google.com", "meet": "meet.google.com",
          "google chat": "chat.google.com", "gemini": "gemini.google.com",
          "google meet": "meet.google.com", "google photos": "photos.google.com",
          "google translate": "translate.google.com", "google docs": "docs.google.com"}
NEW_DOC = "https://docs.google.com/document/create"

PREVIEW = "/System/Applications/Preview.app"
TEXTEDIT = "/System/Applications/TextEdit.app"
VIEWERS = dict.fromkeys((".pdf", ".png", ".jpg", ".jpeg", ".heic", ".gif", ".tiff",
                         ".webp"), PREVIEW) | dict.fromkeys((".txt", ".md", ".csv"), TEXTEDIT)
FILE_TYPES = {x[1:] for x in VIEWERS} | {
    "mp3", "wav", "m4a", "mp4", "mov", "doc", "docx", "xls", "xlsx", "ppt", "pptx", "zip"}
NAMED_FILE = re.compile(
    r"\W*(?:please )?(?:open|find|show)(?: me)?(?: my| the)? (.+?\.(?:"
    + "|".join(sorted(FILE_TYPES)) + r"))(?: (?:in|from|on)\b.*)?\W*", re.I)
OPEN_IT = re.compile(r"\W*(?:please )?open (?:it|this|that|(?:the|this|that) "
                     r"(?:file|document|pdf))(?: up)?(?:,? please)?\W*", re.I)
_last_file: Path | None = None      # what "open it" means
_open_pdf: Path | None = None       # what "this PDF" means

# Asked for out loud, these get a plain refusal before the model is consulted.
# This is politeness, not the safety boundary: no action could do them anyway.
FORBIDDEN = re.compile(
    r"\b(delete|erase|remove|wipe|format|trash|uninstall|overwrite|rename|"
    r"send|e-?mail|message|publish|share|upload|"
    r"buy|purchase|order|pay|transfer|subscribe|"
    r"shut ?down|restart|reboot|log ?out|sudo|execute|kill|"
    r"password|passcode|disable|turn off)\b", re.I)
LOOKUP = re.compile(r"^\W*(?:(?:um|uh|please|can you|could you)\W+)*"
                    r"(open|show|play|watch|search|google|look up|look for|find)\b", re.I)
NEGATED = re.compile(r"\b(don'?t|do not|never ?mind|cancel|stop)\b", re.I)


def named_file(heard: str) -> str | None:
    """X.pdf if the sentence is "open X.pdf"; the model tends to drop half of X."""
    m = NAMED_FILE.fullmatch(heard)
    return m[1] if m else None


def refusal(heard: str) -> str | None:
    """A spoken refusal for requests that must not reach the model, or None."""
    if NEGATED.search(heard):
        return "Okay, I won't do anything."
    if FORBIDDEN.search(heard) and not LOOKUP.search(heard):
        return "Sorry, I won't do that. You'll need to do that one yourself."
    return None


def tidy(heard: str) -> str:
    """ "Openyarn dot pdf" -> "Open yarn.pdf"; recognisers write both."""
    heard = re.sub(r"^(\W*open)(?=\w)", r"\1 ", heard, flags=re.I)
    return re.sub(r"\s+dot\s+(?=\w)", ".", heard, flags=re.I)


NEW_PLACE = re.compile(
    r"\s*\b(?:(?:in|into|using) )?(?:an? |the )?(?:(?:new|another|separate) )?(?:"
    r"(?P<private>incognito|private(?= (?:window|tab|mode)))(?: (?:window|tab|mode))*"
    r"|(?<=new |ate |her )(?P<kind>window|tab))\b", re.I)


def placement(heard: str) -> tuple[str, str]:
    """Where to open it, and the sentence without that part.

    "Open YouTube in a new tab" -> ("tab", "Open YouTube"). An empty sentence means
    just the tab or window was asked for.
    """
    m = NEW_PLACE.search(heard)
    place = "here" if not m else "incognito" if m["private"] else m["kind"].lower()
    rest = NEW_PLACE.sub("", heard) if m else heard
    rest = re.sub(r" (?:in|on|using) (?:the same tab|this tab|(?:google )?chrome)\b", "", rest, flags=re.I)
    rest = re.sub(r"^\W*(?:in|on|using) (?:google )?chrome\b\W*(?=\w)", "", rest, flags=re.I)
    if m:
        rest = re.sub(r"^\W*(?:open|start|make|create|launch)(?: up)?\W+(?:and|then)(?: then)?\W+", "", rest, flags=re.I)
        if re.fullmatch(r"\W*(?:(?:please|can|could|you|open|up|start|make|create|launch|give|me|for)\b\W*)*", rest, re.I):
            rest = ""
    return place, rest


# How to search inside each site; anywhere else, Google is used.
SEARCH = {"google.com": "https://www.google.com/search?q=",
          "images": "https://www.google.com/search?udm=2&q=",
          "youtube.com": "https://www.youtube.com/results?search_query=",
          "wikipedia.org": "https://en.wikipedia.org/w/index.php?search=",
          "github.com": "https://github.com/search?type=repositories&q=",
          "amazon.in": "https://www.amazon.in/s?k=",
          "flipkart.com": "https://www.flipkart.com/search?q=",
          "reddit.com": "https://www.reddit.com/search/?q=",
          "stackoverflow.com": "https://stackoverflow.com/search?q=",
          "huggingface.co": "https://huggingface.co/models?search=",
          "linkedin.com": "https://www.linkedin.com/search/results/all/?keywords=",
          "x.com": "https://x.com/search?q=",
          "mail.google.com": "https://mail.google.com/mail/u/0/#search/"}
ORDER = {w: i for i, ws in enumerate((
    "first 1st one 1", "second 2nd two 2", "third 3rd three 3", "fourth 4th four 4",
    "fifth 5th five 5", "sixth 6th six 6", "seventh 7th seven 7", "eighth 8th eight 8",
    "ninth 9th nine 9", "tenth 10th ten 10")) for w in ws.split()} | {"last": -1}
# Words that say "a link" rather than which link.
FILLER = set("the a an of in on and to for by from about with that this me my please one "
             "video videos short shorts mail mails email link links result results article page section post story channel "
             "called named titled number open play watch show click select go into see want i "
             "let s us put pull bring up can could you where he she it is was new".split())

WATCH = re.compile(r"https://www\.youtube\.com/(?:watch\?v=|shorts/)[A-Za-z0-9_-]{11}")
MAIL = re.compile(r"https://mail\.google\.com/mail/u/\d+/#all/[0-9a-f]{8,20}")
ADVERT = re.compile(r"googleadservices|doubleclick|/aclk\b|/pagead/", re.I)
# Following a link can act on a site you are logged in to, so these are refused.
_ACTS = (r"log-?_?(?:out|off)|sign-?_?(?:out|off)|unsubscribe|subscribe|opt-?_?out|delete|"
         r"remove|destroy|cancel|confirm|verify|approve|accept|authori[sz]e|buy|purchase|"
         r"checkout|cart|order|pay|payment|donate|transfer|send|reset|deactivate|disable|"
         r"revoke|vote|download|install|token|otp")
RISKY_URL = re.compile(rf"[/=&?.](?:{_ACTS})(?=[/?&=.#]|$)", re.I)
RISKY_TEXT = re.compile(rf"\b(?:{_ACTS.replace('-?_?', ' ?')})\b", re.I)
RISKY_FILE = re.compile(r"\.(?:dmg|pkg|mpkg|zip|exe|msi|sh|command|app|jar|iso|scpt|"
                        r"workflow|terminal|mobileconfig|crx)$", re.I)
# Never pressed, whatever is said: these act on the user's behalf.
NEVER = re.compile(RISKY_TEXT.pattern + r"|\b(?:submit|save|post|publish|repost|retweet|reply|comment|"
                   r"share|upload|allow|grant|agree|continue|proceed|ok|okay|yes|done|apply|finish|"
                   r"sign ?(?:up|in)|log ?in|register|create|add|join|book|reserve|follow|connect|"
                   r"invite|report|block|archive|spam|leave|discard|clear|empty|trash|bin|erase|wipe|"
                   r"move|rename|edit|replace|enable|turn|call|record|merge|deploy|run|execute|stop|"
                   r"end|bid|rent|renew|upgrade|install|import|export|permanently|account)\b", re.I)
HARMLESS = re.compile(
    r"(?:play|pause|mute|unmute|replay|next|previous|skip(?: ads?)?|"
    r"(?:show |see |view |read |load )?(?:more|less)|expand|collapse|(?:main )?menu|guide|"
    r"(?:search )?filters?|settings|subtitles closed captions|captions|full ?screen|exit full ?screen|"
    r"theater mode|default view|close|dismiss|more actions|back to top)", re.I)
SAME_BUTTON = {"resume": "play", "unpause": "play", "captions": "subtitles", "caption": "subtitles",
               "fullscreen": "full", "description": "more", "expand": "more"}
PRESS_FILLER = set("the a an on in of to please can could you button control player that this it video "
                   "now for me press tap hit push click open show go tab turn popup pop up window ad "
                   "ads screen and select toggle make put".split())
PRESS = re.compile(r"\W*(?:(?:please|can you|could you|now) )?(?:press|tap|push|hit|click|toggle|skip|"
                   r"expand|collapse|pause|resume|mute|unmute|turn on|turn off)\b", re.I)
_pending: tuple[Callable[[], str], float] | None = None      # what "yes" does, when asked
QUESTION = re.compile(r"\W*(?:what|who|whose|when|where|why|how|which|is|are|does|did)\b", re.I)
LOOKUP_ONLY = re.compile(r"\W*(?:(?:search|google)\b|(?:what|who|when|where|why|how)(?:'s)?\b)", re.I)
_items: list[tuple[str, dict]] = []      # what the numbers in the last look() mean
_went = ("", -1e9)                       # the site last opened, and when
_scrolled = (0, -1e9)                    # how far it last scrolled, and when
_doc_asked = -1e9                        # when it last asked for a new Google Doc
_selected = ""                           # the page where everything is selected
CONFIRM_S = 25
# Not "okay": the recogniser hears that in noise.
YES = re.compile(r"\W*(?:(?:yes|yeah|yep|yup|sure|please|open it|press it|go ahead|do it)\b\W*)*", re.I)
NO = re.compile(r"\W*(?:no|nope|nah)\b.*", re.I)



def confirm(heard: str) -> str | None:
    """Act on the yes or no after "Open X?"; None if this is not an answer."""
    global _pending
    if _pending is None:
        return None
    act, asked = _pending
    if time.monotonic() - asked > CONFIRM_S:
        _pending = None
        return None
    if NO.fullmatch(heard) or NEGATED.search(heard):
        _pending = None
        return "Okay, I won't."
    if re.search(r"\w", heard) and YES.fullmatch(heard):
        _remember(None)
        return act()
    return None


def late_yes(heard: str) -> bool:
    """A "yes, press it" with no question waiting, which must not become a new command."""
    return bool(re.search(r"\w", heard) and YES.fullmatch(heard) and not OPEN_IT.fullmatch(heard))


def _go(url: str, place: str, say: str) -> str:
    global _went
    try:
        chrome.go(url, place)
        _went = urlsplit(url).hostname or "", time.monotonic()
    except chrome.Unavailable as e:
        return str(e)
    return say


def _safe_link(url: str, text: str) -> bool:
    """Whether merely visiting this address looks harmless."""
    if not chrome.is_web_address(url):
        return False
    u = urlsplit(url)
    return (not RISKY_URL.search(url[len("https://") + len(u.netloc):])
            and not RISKY_FILE.search(u.path)
            # A short label is a button; a long one is a headline that may say "delete".
            and not (len(text.split()) <= 4 and RISKY_TEXT.search(text)))


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _short(title: str) -> str:
    return " ".join(_clean(re.split(r"\s[|–—-]\s", title)[0]).split()[:8])


def _said(name: str, heard: str) -> bool:
    """Whether the model's answer was really spoken, not made up."""
    name = re.sub(r"^(https?:/*)?(www\.)?", "", name.lower()).split("/")[0]
    parts = [re.sub(r"\W", "", p) for p in name.split(".")]      # en.wikipedia.org
    all_heard = re.sub(r"\W", "", heard.lower())
    return any(p in all_heard or difflib.get_close_matches(p, _words(heard), 1, 0.8)
               for p in parts if len(p) > (3 if len(parts) > 1 else 0))


def _site(name: str) -> str | None:
    want = re.sub(r"^(https?:/*)?(www\.)?", "", name.strip().lower().replace(" dot ", ".")).split("/")[0]
    want = re.sub(r"^the | (web)?site$", "", _clean(want))
    for host in SITES.values():
        # en.wikipedia.org is Wikipedia, but gemini.google.com is not Google's home page.
        if want == host or want.endswith("." + host) and host != "google.com":
            return host
    return SITES.get(want) or SITES.get(want.split(".")[0])


def open_website(url: str, heard: str = "", place: str = "here") -> str:
    host = _site(url)
    if host:
        return _go(f"https://{host}/", place, f"Opening {_name(host)}.")
    return search(url, place=place) if "." in url else open_app(url, heard, place)


def _name(host: str) -> str:
    return next((n for n, h in SITES.items() if h == host), host).capitalize()


def search(query: str, site: str = "", heard: str = "", place: str = "here") -> str:
    """Search the site the user named, else the one the model chose, else Google."""
    q = re.sub(r"^(?:google|search(?: for)?) (?=\w)", "", _clean(query), flags=re.I)
    # The model sometimes drops "on Google", so read a named site from the words too.
    if (on := re.search(r" (?:on|in|using) ([\w. ]+?)\W*$", heard, re.I)) and _site(on[1]):
        site, q = site if "image" in site.lower() else on[1], re.sub(rf" (?:on|in|using) {re.escape(on[1])}$", "", q, flags=re.I)
    elif re.match(r"\W*google \w", heard, re.I):
        site = "google"
    if "." in q and _site(q):                            # "search for youtube.com"
        return open_website(q, heard, place)
    if not q:
        return open_website(site, heard, place) if "." in site and _site(site) and _said(site, heard) else (
            "I didn't catch what to search for.")
    if not (on and _site(on[1])) and re.search(r"\b(?:in it|in there|here)\b", heard, re.I):
        site = _showing() or site                     # "here, search for cakes"
    host = "images" if "image" in site.lower() else _site(site) if site else None
    if host == SITES["gemini"]:
        return ask_gemini(q, heard, place)
    if host and host not in SEARCH:
        q, host = f"{q} {site}", "google.com"
    host = host or "google.com"
    where = "" if host == "google.com" else f"{_name(host)} "
    return _go(SEARCH[host] + quote_plus(q), place, f"Searching {where}for {q}.")


def just_opened_site() -> bool:
    return bool(_went[0]) and time.monotonic() - _went[1] < 5


def _showing() -> str:
    if just_opened_site():                       # Chrome still gives the old address for a moment
        return _went[0]
    try:
        return urlsplit(chrome.own_page()).hostname or ""
    except chrome.Unavailable:
        return ""


def go_back(heard: str = "") -> str:
    if not re.search(r"\b(back|previous)\b", heard, re.I) or len(heard.split()) > 8:
        return ""                      # overheard chatter, not a request
    try:
        return "Going back." if chrome.back() else "I can only go back in a tab I opened."
    except chrome.Unavailable as e:
        return str(e)


def open_link(description: str, heard: str = "", place: str = "here") -> str:
    """Open a link on the page showing, by position ("second one") or by its words."""
    if _site(description) and "link" not in _words(heard):     # "open YouTube"
        return open_website(description, heard, place)
    try:
        pick = _find_link(description, heard)
        if pick is None:                    # the page may still have been filling in
            time.sleep(1)
            pick = _find_link(description, heard)
    except chrome.Unavailable as e:
        return str(e)
    if pick is None:
        return (_search_by(heard, place) or press_button(description, heard)
                or "I couldn't find that on this page.")
    return _open(pick, place)


def _open(pick: dict, place: str) -> str:
    """Open a link from chrome.links(), asking first unless it is a video or a mail."""
    global _pending
    url, title = pick["url"], _short(pick["text"])
    if WATCH.fullmatch(url) or MAIL.fullmatch(url):
        _remember(None)
        return _go(url, place, f"{'Playing' if WATCH.fullmatch(url) else 'Opening'} {title}.")
    if not _safe_link(url, pick["text"]):
        return f"I won't open {title}, because that link might do something, not just show a page."
    _remember(None)
    _pending = (lambda: _go(url, place, f"Opening {title}."), time.monotonic())
    return f"Open {title}, on {urlsplit(url).hostname.removeprefix('www.')}? Say yes, open it."


def _label(b: dict) -> str:
    """What a button calls itself, without a shortcut such as "(k)"."""
    name = b["aria"] or b["text"] or b["tip"]
    return re.sub(r"\s*\(\w+\)$|[/.]", " ", name).strip()


def _never(b: dict) -> bool:
    """Buttons that act for the user, or that cannot be judged."""
    names = f"{b['text']} | {b['aria']} | {b['tip']}"
    return bool(b["form"] or b["sensitive"] or not re.search(r"[A-Za-z]{2}", _label(b))
                or NEVER.search(names) or NEVER.search(re.sub(r"[_-]", " ", names))
                or RISKY_TEXT.search(b["dialog"]))


def _harmless(b: dict) -> bool:
    return not _never(b) and HARMLESS.fullmatch(" ".join(_words(_label(b)))) is not None


def _button_words(said: str) -> list[str]:
    return [SAME_BUTTON.get(w, w) for w in _words(said) if w not in PRESS_FILLER]


def _find_button(said: str) -> dict | None:
    """The button whose label has the words said; the one with the fewest others wins."""
    want, best, found = _button_words(said), (0.0, 0), None
    if not want:
        return None
    for b in chrome.buttons():
        have = _button_words(_label(b) + " " + b["text"])
        hit = sum(bool(difflib.get_close_matches(w, have, 1, 0.85)) for w in want) / len(want)
        rank = (hit, -len(set(have) - set(want)))
        if hit >= (1 if len(want) <= 2 else 0.6) and rank > best or found is None and hit == 1:
            best, found = rank, b
    return found


def press_button(label: str, heard: str = "", place: str = "here") -> str:
    """Press a button on the page in Chrome. Empty if there is no such button."""
    try:
        b = _find_button(label) or (_find_button(heard) if heard else None)
    except chrome.Unavailable as e:
        return str(e)
    return _press_if_safe(b) if b else ""


def _press_if_safe(b: dict) -> str:
    """Refuse, press or ask first, depending on what the button says."""
    global _pending
    try:
        title = " ".join(_label(b).split()[:8]) or "that"
        if _never(b):
            return f"I won't press {title}. You'll need to do that one yourself."
        _remember(None)
        if _harmless(b) and chrome.own_page():
            return _press(b["key"], title)
        _pending = (lambda: _press(b["key"], title), time.monotonic())
        return f"Press {title}? Say yes, press it."
    except chrome.Unavailable as e:
        return str(e)


def _press(key: int, title: str) -> str:
    try:
        return f"Pressed {title}." if chrome.press(key) else "The page changed, so I didn't press it."
    except chrome.Unavailable as e:
        return str(e)


def quick_press(heard: str) -> str | None:
    """ "Pause" or "show more", when just such a control is on the assistant's own page."""
    if len(_words(heard)) > 6 or re.match(r"\W*(?:open|go|search|find|launch|start)\b", heard, re.I):
        return None
    want = _button_words(heard)
    try:
        if not want or not chrome.own_page():
            return None
        for b in chrome.buttons():
            if _harmless(b) and want == _button_words(_label(b)):
                return _press(b["key"], _label(b))
    except chrome.Unavailable:
        pass
    return None


def look(heard: str) -> str:
    """What the model is told about the page showing, as a numbered list.

    Only the main results, the harmless controls and whatever shares a word with the
    request are listed: a long list makes every decision slow.
    """
    _items.clear()
    pdf = f"Open PDF: {_open_pdf.name}\n" if _open_pdf else ""
    return pdf + _look(heard)


def _look(heard: str) -> str:
    try:
        url = chrome.page()
        if not url:
            return "Open page: none"
        if LOOKUP_ONLY.match(heard) or url.startswith("file:"):               # the list would only cost time
            return f"Open page: {url[:120]}"
        links, buttons = chrome.links(), chrome.buttons()
        if len(links) + len(buttons) < 5:           # the page may still be filling in
            time.sleep(1)
            links, buttons = chrome.links(), chrome.buttons()
    except chrome.Unavailable:
        return "Open page: cannot be read"
    links = [k for k in links if not ADVERT.search(k["url"])]
    main = [k for k in links if k["head"] or WATCH.fullmatch(k["url"])]
    main = (main if len(main) >= 3 else [k for k in links if not k["nav"]])[:12]
    want = [w for w in _words(heard) if w not in FILLER]

    def close(text: str) -> int:
        have = _words(text)
        return sum(bool(difflib.get_close_matches(w, have, 1, 0.8)) for w in want)

    def closest(things: list[dict], text: Callable[[dict], str], most: int) -> list[dict]:
        scored = [(close(text(x)), -i, x) for i, x in enumerate(things)]
        return [x for n, _, x in sorted(scored, key=lambda t: t[:2], reverse=True)[:most] if n]

    main += closest([k for k in links if k not in main], lambda k: k["text"] + " " + k["near"], 6)
    easy = list({_label(b).lower(): b for b in reversed(buttons) if _harmless(b)}.values())[::-1][:10]
    easy += closest([b for b in buttons if b not in easy], _label, 5)
    if re.match(r"\W*(?:search|find|look)\b", heard, re.I):    # else it presses "Search filters"
        easy = [b for b in easy if "search" not in _words(_label(b))]
    lines = []
    for k in main:
        kind = "video" if WATCH.fullmatch(k["url"]) else "mail" if MAIL.fullmatch(k["url"]) else "link"
        more = k["near"].replace(k["text"], " ").strip()[:50] if kind == "video" else ""
        more = more or (urlsplit(k["url"]).hostname if kind == "link" else "")
        lines.append(f"{kind}: {k['text'][:80]}" + (f" ({more})" if more else ""))
        _items.append(("link", k))
    for b in easy:
        lines.append(f"button: {_label(b)[:60]}")
        _items.append(("button", b))
    return f"Open page: {url[:120]}\nOn the page:\n" + "\n".join(
        f"{i}. {x}" for i, x in enumerate(lines, 1))


def by_position(heard: str) -> bool:
    """ "Click the fifth one" or "open the 2nd video": counting is safer done by code."""
    said = [w for w in _words(heard) if w not in FILLER or w in ORDER]
    return bool(re.match(r"\W*(?:open|play|click|select|watch|show|put)\b", heard, re.I)
                and set(said) - {"one", "1"} and all(w in ORDER for w in said))


def click(number: str, heard: str = "", place: str = "here") -> str:
    """Open or press the item with this number in the last look()."""
    if not re.fullmatch(r"\d{1,2}", number) or not 1 <= int(number) <= len(_items):
        return open_link(heard, heard, place) if heard else "I couldn't find that on this page."
    kind, item = _items[int(number) - 1]
    if kind == "button":
        return _press_if_safe(item)
    who = re.search(r"\b(?:by|from) (.+?)\W*$", heard, re.I)
    if who and WATCH.fullmatch(item["url"]) and not _best_link(who[1], [item]):
        try:
            if said := _search_by(heard, place):         # a video, but by someone else
                return said
        except chrome.Unavailable as e:
            return str(e)
    return _open(item, place)


def scroll(direction: str, percent: int = 80) -> str:
    global _scrolled
    if direction not in ("up", "down"):
        return "Sorry, I can't do that."
    if _open_pdf and _pdf_showing():
        _scrolled = (80 if direction == "down" else -80), time.monotonic()
        return _turn_page(1 if direction == "down" else -1)
    try:
        chrome.scroll(percent if direction == "down" else -percent)
    except chrome.Unavailable as e:
        return str(e)
    _scrolled = (percent if direction == "down" else -percent), time.monotonic()
    return f"Scrolling {direction}."


SCROLL = re.compile(r"\W*(?:please )?(?:scroll|move|page|go)(?: further)? (?P<way>up|down)"
                    r"(?P<size>(?: (?:a|the|little|bit|lot|much|more|further|page|this|on|please|again|slightly))*)\W*", re.I)
SCROLL_END = re.compile(r"\W*(?:please )?(?:scroll|go|move|jump)(?: (?:all the way|back|down|up))* to the (?:very )?"
                        r"(?P<end>top|bottom|end|start)(?: of (?:the|this) page)?\W*", re.I)
SCROLL_ON = re.compile(r"\W*(?:(?:scroll|go) )?(?P<size>(?:just |a |little |bit |tiny |lot |much )*)"
                       r"(?:more|further|again|keep going|(?P<other>back)(?: (?:a )?(?:bit|little))?)(?: please)?\W*", re.I)


def quick_scroll(heard: str) -> str | None:
    """ "Scroll down", and for 15 seconds after it "a little more", "again" or "back a bit"."""
    def size(words: str, usual: int) -> int:
        return 25 if re.search(r"little|bit|tiny|slightly", words) else 200 if re.search(r"lot|much", words) else usual
    if m := SCROLL.fullmatch(heard):
        return scroll(m["way"].lower(), size(m["size"].lower(), 80))
    if m := SCROLL_END.fullmatch(heard):
        return scroll("up" if m["end"].lower() in ("top", "start") else "down", 100_000)
    last, when = _scrolled
    if last and time.monotonic() - when < 15 and (m := SCROLL_ON.fullmatch(heard)):
        down = (last > 0) != bool(m["other"])
        usual = 25 if m["other"] else min(abs(last), 200)
        return scroll("down" if down else "up", size(m["size"].lower(), usual))
    return None


def _pdf_showing() -> bool:
    try:
        return chrome.page().split("#")[0] == _open_pdf.as_uri()
    except chrome.Unavailable:
        return False


def _turn_page(by: int) -> str:
    """Chrome's PDF viewer cannot be scrolled by a script, so turn a page instead."""
    try:
        m = re.search(r"#page=(\d+)", chrome.page())
        page = min(max((int(m[1]) if m else 1) + by, 1), pdf_pages.count(_open_pdf))
        chrome.go_pdf(_open_pdf, page)
    except chrome.Unavailable as e:
        return str(e)
    return f"Page {page}."


def _clip(text: str) -> None:
    subprocess.run(["/usr/bin/pbcopy"], input=text.encode(), timeout=10,
                   env={"LANG": "en_US.UTF-8"})


def copy(start: str = "", end: str = "") -> str:
    """Copy the page showing, or the pages of the open PDF between two sections."""
    if _open_pdf and (start or end or _pdf_showing()):
        try:
            last = pdf_pages.count(_open_pdf)
            first = (1, "") if not start else pdf_pages.find(_open_pdf, start)
            final = (first if start else (last, "")) if not end else pdf_pages.find(_open_pdf, end)
            if first is None or final is None:
                return f"I couldn't find {_clean(start if first is None else end)} in {_open_pdf.name}."
            a, b = sorted((first[0], final[0]))
            words = pdf_pages.text(_open_pdf, a, b)
        except Exception:                   # a damaged or locked PDF can fail in many ways
            return f"I couldn't read {_open_pdf.name}."
        if not words.strip():
            return f"I couldn't find any text to copy in {_open_pdf.name}."
        _clip(words)
        return f"Copied page {a}." if a == b else f"Copied pages {a} to {b}."
    if start or end:
        return "I can only copy from one section to another in a PDF I opened."
    said = edit("select all")
    return edit("copy") if said.startswith("Selected") else said


def edit(act: str) -> str:
    """Chrome's own select all, copy or paste."""
    global _selected
    try:
        page = chrome.page()
        if not page:
            return "Chrome isn't open."
        if act == "paste":
            u = urlsplit(chrome.own_page())
            if time.monotonic() - _doc_asked < 30 or (
                    u.hostname == "docs.google.com" and not u.path.startswith("/document/d/")):
                if (said := _new_doc()) is not None:
                    return said
            elif _selected and _selected == page:
                return "Everything there is selected, and pasting would replace it. Click where you want it first."
        if not chrome.edit(act):
            return "Another tab came to the front, so I stopped."
    except chrome.Unavailable as e:
        return str(e)
    _selected = page if act == "select all" else ""
    return {"select all": "Selected everything.", "copy": "Copied.", "paste": "Pasted."}[act]


def _new_doc() -> str | None:
    """Wait for the new Google Doc, asking for one first if needed. Returns what went wrong."""
    global _doc_asked
    if time.monotonic() - _doc_asked >= 30:
        chrome.go(NEW_DOC, "here")
    for _ in range(40):
        if re.match(r"https://docs\.google\.com/document/d/[\w-]+/edit", chrome.own_page()):
            time.sleep(3)                       # the page is there before it can take text
            _doc_asked = -1e9
            return None
        time.sleep(0.5)
    return "The new document didn't open in time."


KEYS = re.compile(r"\W*(?:please )?(?:(?:press|hit|do|use) )?(?:the )?(?:control|ctrl|command|cmd)\b.*", re.I | re.S)
KEY = re.compile(r"\b(?:control|ctrl|command|cmd)\W*(?:plus\b\W*)?([a-z])\b", re.I)
EDITS = {"a": "select all", "c": "copy", "v": "paste"}
SAID_EDIT = re.compile(r"\W*(?:please )?(?:(?P<all>select (?:all|everything))|(?P<copy>copy(?: (?:it|this|that|the selection))?)"
                       r"|(?P<page>copy (?:everything|all|the (?:whole |entire )?page|the whole thing)(?: (?:on|from|in) (?:this|the) page)?)"
                       r"|(?P<paste>paste(?: (?:it|this|that|everything))?(?: (?:here|there|in it|in there|in the doc(?:ument)?))?))\W*", re.I)


def quick_edit(heard: str) -> str | None:
    """ "Press control A plus control C", "copy everything" or "paste it"."""
    global _doc_asked
    if KEYS.fullmatch(heard) and (keys := [k.lower() for k in KEY.findall(heard)]):
        if set(keys) - set(EDITS):
            return "I can only press control A, C and V."
        said = ""
        for k in re.findall("ac|.", "".join(keys)):          # "ac" also works in a PDF
            said = copy() if k == "ac" else edit(EDITS[k])
            if not said.startswith(("Selected", "Copied", "Pasted")):
                break
        return said
    if m := SAID_EDIT.fullmatch(heard):
        return copy() if m["page"] else edit("select all" if m["all"] else "paste" if m["paste"] else "copy")
    if re.fullmatch(r"\W*(?:open|create|make|start) (?:up )?(?:a |the )?(?:new |blank )*google docs?(?:ument)?(?: file)?\W*", heard, re.I) \
            and not re.search(r"\bdocs\b", heard, re.I):
        _doc_asked = time.monotonic()
        return _go(NEW_DOC, "tab", "Opening a new Google Doc.")
    return None


SUM_WORDS = ((r"multiplied by|times|into|(?<=[\d ])x(?=[\d ])|×", "*"), (r"divided by|over|÷", "/"),
             (r"plus|added to", "+"), (r"minus|subtract", "-"), (r"(?<=\d) point (?=\d)", "."))
SUM = re.compile(r"\W*(?:(?:what is|what's|what does|how much is|calculate|work out|compute)\b"
                 r"|(?P<calc>(?:in|on) (?:the )?calculator,?)?\s*(?:type(?: in)?|do|enter|calculate|put in)?\b)?(?P<sum>.*?)"
                 r"(?:\b(?:in|on|into|using) (?:the )?calculator|\bequals?\b.*)?[\s?.!=]*", re.I)


def calculate(heard: str) -> str | None:
    """The answer to a spoken sum; None if it is not one."""
    if re.fullmatch(r"\W*(?:type|enter|put)(?: in)? [\d., ]+ (?:in|on|into) (?:the )?calculator\W*", heard, re.I):
        return "I can't type in Calculator. Say the whole sum and I'll work it out."
    text = SUM.fullmatch(heard)["sum"].lower()
    for words, sign in SUM_WORDS:
        text = re.sub(words, sign, text)
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text).replace(" ", "")
    if not re.fullmatch(r"-?\d{1,15}(?:\.\d{1,10})?(?:[*/+-]-?\d{1,15}(?:\.\d{1,10})?){1,20}", text):
        return None
    parts = re.findall(r"(?:^-|(?<=[*/+-])-)?\d+(?:\.\d+)?|[*/+-]", text)
    try:
        terms = [Decimal(parts[0])]
        for sign, n in zip(parts[1::2], map(Decimal, parts[2::2])):
            if sign in "*/":
                terms[-1] = terms[-1] * n if sign == "*" else terms[-1] / n
            else:
                terms.append(n if sign == "+" else -n)
        total = sum(terms)
    except (DivisionByZero, InvalidOperation):
        return "That can't be divided."
    shown = f"{total:,.0f}" if total == total.to_integral_value() else f"{total:,.6f}".rstrip("0")
    pretty = re.sub(r"(?<=\d)([*/+-])", lambda m: f" {dict(zip('*/+-', '×÷+−'))[m[1]]} ", text)
    return f"{pretty} is {shown}."


def _seconds(time_: str) -> int | None:
    """ "2:42", "2 minutes 42 seconds" or "30" in seconds."""
    if re.fullmatch(r"\s*\d{1,2}(?::\d{2}){1,2}\s*", time_):
        total = 0
        for part in time_.split(":"):
            total = total * 60 + int(part)
        return total
    units = re.findall(r"(\d{1,5})\s*(h|m|s)?", time_.lower())
    return sum(int(n) * {"h": 3600, "m": 60}.get(u, 1) for n, u in units) if units else None


def seek_video(direction: str, time_: str, heard: str = "") -> str:
    n = _seconds(time_)
    if re.search(r"\bto (?:the )?\d", heard, re.I):       # "skip to 2:42" is not "skip 2:42"
        direction = "to"
    if direction not in ("to", "forward", "back") or n is None:
        return "I didn't catch where to skip to."
    try:
        if not chrome.own_page():
            return "I can only do that in a tab I opened."
        done = chrome.seek(-n if direction == "back" else n, direction != "to")
    except chrome.Unavailable as e:
        return str(e)
    if done == "ad":
        return "There's an advert playing. Ask again when it's over."
    if done != "moved":
        return "I can't find a video on this page."
    return f"Skipped to {n // 60}:{n % 60:02}." if direction == "to" else f"Went {direction} {n} seconds."


def close_tab(heard: str) -> str:
    if not re.search(r"\bclose\b", heard, re.I):         # the model's idea, not the user's
        return "Sorry, I can't do that."
    try:
        return "Closed it." if chrome.close_own_tab() else "I can only close a tab I opened."
    except chrome.Unavailable as e:
        return str(e)


# "Write a message to Asha saying hello", "write down the message hello", "type hello"
DICTATED = re.compile(
    r"\W*(?:(?:please|can you|could you) )?(?:(?:write|draft|type|dictate)(?: down| out)?(?: me)? "
    r"(?:a|the|this|my)(?: draft)? (?:message|reply|mail|e-?mail|text|draft|note)"
    r"(?:,? to (?P<to>[\w .'-]{2,40}?)(?=,? (?:saying|that says|which says)\b|:))?"
    r"(?:,? (?:saying|that says|which says))?|(?:type|dictate))\b[\s:,.\"-]*(?P<text>\S.*)", re.I | re.S)


def dictated(heard: str) -> dict | None:
    """The words to draft, exactly as heard, and who they are for if that was said."""
    m = DICTATED.fullmatch(heard)
    return {"text": m["text"].strip(' "'), "to": m["to"] or ""} if m else None


ADD = re.compile(r"\W*(?:(?:please|can you|could you) )?(?:add|and|back) (?:(?:to|in|into) (?:the|my|this|that) "
                 r"(?:message|reply|mail|e-?mail|draft|note|text)(?: (?:saying|that))?\b[\s:,.\"-]*(?P<a>.*)"
                 r"|(?P<b>.+?) (?:to|in|into) (?:the|my|this|that) (?:message|reply|mail|e-?mail|draft|note)\W*)",
                 re.I | re.S)
_drafted: tuple[str, str] | None = None     # the title and text of the draft it wrote


def added(heard: str) -> str | None:
    """The words to add to the draft; empty if none were said, None if not such a request."""
    m = ADD.fullmatch(heard)
    return (m["a"] or m["b"] or "").strip(' "') if m else None


def add_to_draft(text: str, heard: str) -> str:
    """Add the user's words to a draft it wrote, if nobody has touched it since."""
    global _drafted
    text = " ".join(text.split())
    if not re.search(r"\w", text):
        return "What should I add?"
    if text not in " ".join(heard.split()):
        return "Sorry, I can't do that."
    if _drafted is None:
        return "I can only add to a draft I wrote."
    title, before = _drafted
    try:
        if urlsplit(chrome.own_page()).hostname not in chrome.DRAFT_HOSTS:
            return "I can only add to a draft in the tab where I wrote it."
        state = chrome.draft(text, title, before)["state"]
    except chrome.Unavailable as e:
        return str(e)
    if state != "typed":
        return {"full": "The text has changed since I wrote it, so I left it alone.",
                "gone": "That draft isn't there any more.",
                "changed": "This isn't where I wrote the draft, so I didn't add anything.",
                }.get(state, "I couldn't find the draft.")
    _drafted = title, f"{before} {text}"
    return "Added, but not sent. Check it, then send it yourself."


def ask_gemini(question: str, heard: str, place: str) -> str:
    """Write a question in Gemini's box. The user presses Enter."""
    if _squash(question) not in _squash(heard):          # only what was really said
        return "I didn't catch what to ask Gemini."
    try:
        if place != "here" or _showing() != SITES["gemini"]:
            chrome.go(f"https://{SITES['gemini']}/", place)
        for _ in range(20):
            if chrome.draft()["state"] not in ("site", "none"):
                break
            time.sleep(0.5)
    except chrome.Unavailable as e:
        return str(e)
    return draft_message(question, "", question)


def draft_message(text: str, to: str, heard: str) -> str:
    """Put the user's own words in the open message box, or a Google Doc. Never sends."""
    global _drafted
    text = " ".join(text.split())
    if not re.search(r"\w", text):
        return "What should it say?"
    if not text or text not in " ".join(heard.split()):       # only what was really said
        return "Sorry, I can't do that."
    try:
        if _showing() == "docs.google.com":
            _clip(text + " ")
            said = edit("paste")
            return "Written in the document." if said == "Pasted." else said
        if urlsplit(chrome.own_page()).hostname not in chrome.DRAFT_HOSTS:
            return "I can only draft in Google Chat, Gmail or Gemini, in a tab I opened."
        seen = chrome.draft()
        who = _clean(seen.get("title", ""))
        if to and seen["state"] == "ready" and not all(
                difflib.get_close_matches(w, _words(who), 1, 0.7) for w in _words(to)):
            return f"This doesn't look like a message to {_clean(to)}, so I didn't type anything."
        if seen["state"] == "ready":
            title = seen["title"]
        elif seen["state"] == "full" and _drafted and _drafted[0] == seen["title"]:
            return add_to_draft(text, heard)               # carry on from what it wrote
        if seen["state"] == "ready":
            seen = chrome.draft(text, title)
            _drafted = (title, text) if seen["state"] == "typed" else None
    except chrome.Unavailable as e:
        return str(e)
    return {"typed": f"I've written it in {_short(who) or 'the box'}, but not sent it. Check it, then send it yourself.",
            "full": "There's already something in the message box, so I left it alone.",
            "many": "There's more than one message box. Click in the one you want, then ask again.",
            "none": "I can't find a message box. Open the chat or the email first.",
            "changed": "The page changed, so I didn't type anything.",
            }.get(seen["state"], "Sorry, I couldn't type there.")


def waiting() -> bool:
    """Whether a "yes" is awaited."""
    return _pending is not None


def _search_by(heard: str, place: str) -> str | None:
    """No video "by Discovery" in the YouTube results: search again with that name."""
    who = re.search(r"\b(?:by|from) (.+?)\W*$", heard, re.I)
    if not who or _showing() != "www.youtube.com":
        return None
    asked = parse_qs(urlsplit(chrome.own_page()).query).get("search_query", [""])[0]
    if not asked or who[1].lower() in asked.lower():
        return None
    q = _clean(f"{asked} {who[1]}")
    return _go(SEARCH["youtube.com"] + quote_plus(q), place,
               f"None here by {_clean(who[1])}, so I'm searching for {q}.")


def _find_link(description: str, heard: str) -> dict | None:
    links = [k for k in chrome.links() if not ADVERT.search(k["url"])]
    videos = [k for k in links if WATCH.fullmatch(k["url"])]
    # On YouTube a "link" means a video; in Google results a video is just one of them.
    mostly = 2 * len(videos) >= sum(k["head"] for k in links)
    if videos and ("video" in _words(heard) or mostly and "channel" not in _words(heard)):
        links = videos
    said = [w for w in _words(description) if w not in FILLER or w in ORDER]
    order = [w for w in said if w in ORDER]
    order = [w for w in order if w != "one"] or order
    if order and all(w in ORDER for w in said):
        # "First" means the first result or headline, not the first menu entry.
        main = [k for k in links if k["head"]]
        main = main if len(main) >= 3 else [k for k in links if not k["nav"]]
        i = ORDER[order[0]]
        return main[i] if i < len(main) and main else None
    by = bool(re.search(r"\b(by|from)\b", f"{description} {heard}", re.I))
    return _best_link(description, links, by) or _best_link(heard, links, by)


def _best_link(said: str, links: list[dict], by: bool = False) -> dict | None:
    """The link whose text, site or nearby words best match what was said.

    With by ("the video by Discovery") the words around a link, such as the channel,
    count before its title.
    """
    words = [w for w in _words(said) if w not in FILLER]
    joined = "".join(words)
    if not words:
        return None

    def share(text: str) -> float:
        have = _words(text)
        if joined in "".join(have):               # "neural nine" is on the page as NeuralNine
            return 1.0
        return sum(bool(difflib.get_close_matches(w, have, 1, 0.8)) for w in words) / len(words)

    def score(k: dict) -> tuple:
        text = share(k["text"])
        near = share(k["near"].replace(k["text"], " ") + " " + (urlsplit(k["url"]).hostname or ""))
        both = max(text, near, share(k["near"]))
        return (both >= 0.6, by and near == 1.0, _squash(k["text"]) == joined,
                k["head"] and text >= 0.6, text, k["head"])

    best = max(links, key=score, default=None)
    return best if best and score(best)[0] else None


def spoken_app(heard: str) -> str | None:
    """X if the whole sentence is "open X" and X is a known site or installed app.

    Settles "Open Google Throne" (Chrome) without asking the model.
    """
    m = re.fullmatch(r"\W*(?:open|launch|start)\s+(.+?)\W*", heard, re.I)
    want = _clean(m[1]).lower() if m else ""
    return want if want in SITES or want in SITES.values() or difflib.get_close_matches(want, installed_apps(), 1, 0.8) else None


def _launch(*args: str) -> bool:
    return subprocess.run(["/usr/bin/open", *args], capture_output=True,
                          timeout=10).returncode == 0


def _spotlight(words: str) -> list[str]:
    r = subprocess.run(["/usr/bin/mdfind", "-onlyin", str(Path.home()),
                        "-name", words], capture_output=True, text=True, timeout=10)
    return r.stdout.splitlines()


def installed_apps() -> dict[str, Path]:
    found = {}
    for d in APP_DIRS:
        for p in [d] if d.suffix == ".app" else sorted(d.glob("*.app")):
            found.setdefault(p.stem.lower(), p)
    return found


def _clean(text: str) -> str:
    """Letters, digits and a little punctuation; no leading dash, one line."""
    text = re.sub(r"[^\w\s.,'&+#-]", " ", str(text))[:120]
    return re.sub(r"\s+", " ", text).strip(" -.,'")


def open_app(name: str, heard: str = "", place: str = "here") -> str:
    """Open an app; failing that a site, a link on the page, or a file of that name."""
    if heard and not _said(name, heard):        # the model made it up: use the user's words
        name = " ".join(w for w in _words(heard) if w not in FILLER)
    want = re.sub(r"^the | app(lication)?$|\.app$", "", _clean(name).lower())
    want = SPOKEN_APPS.get(want, want)
    if BLOCKED_APPS.search(want):
        return "Sorry, I'm not allowed to open that app."
    apps = {n: p for n, p in installed_apps().items() if not BLOCKED_APPS.search(n)}
    if want not in apps and _site(want):       # "open Gmail" is a site, not Mail
        return open_website(want, heard, place)
    hit = want if want in apps else next(
        iter(difflib.get_close_matches(want, apps, 1, 0.8)), None)
    if hit is None:
        if _showing():
            said = open_link(want, heard, place)
            if not said.startswith("I couldn't find"):
                return said
        if near := _sounds_like(want, 0.8):        # "open pay slip" is a file
            return _show(near[0], wants_open=True)
        return f"I couldn't find {want or 'that'}."
    title = apps[hit].stem
    return f"Opening {title}." if _launch(str(apps[hit])) else f"I couldn't open {title}."


def _nearby() -> list[Path]:
    """Files directly inside the three everyday folders."""
    return [p for d in ("Downloads", "Documents", "Desktop")
            if (Path.home() / d).is_dir() for p in (Path.home() / d).iterdir()
            if not p.name.startswith(".")]


def _ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


def _sounds_like(q: str, cutoff: float | None = None) -> list[Path]:
    """The nearby file closest to a misheard or partial name.

    "paste lip4267.pdf" -> Payslip_4267_Nov_2026.pdf, so the words are compared
    with every stretch of the name of about the same length.
    """
    m = re.fullmatch(r"(.+)\.(\w{2,4})", q.lower())
    said, ext = (_squash(m[1]), m[2]) if m else (_squash(q), "")
    n = len(said)
    cutoff = cutoff or (0.68 if n >= 9 else 0.8)     # short names match by luck
    best, found = (cutoff, 0.0), []
    for p in _nearby():
        if ext in FILE_TYPES and p.suffix.lower() != "." + ext:
            continue
        name = _squash(p.stem)
        whole = part = _ratio(said, name)
        if n >= 5:
            part = max([whole] + [_ratio(said, name[i:i + k]) for k in (n - 1, n, n + 1)
                                  for i in range(len(name) - k + 1)])
        elif re.split(r"[\W_]+", p.stem.lower())[0] == said:
            part = 1.0
        if (part, whole) >= best:
            best, found = (part, whole), [p]
    return found


def _squash(name: str) -> str:
    return re.sub(r"[\s_-]", "", name.lower())


def _remember(path: Path | None) -> None:
    global _last_file, _pending
    _last_file, _pending = path, None


def _show(path: Path, more: str = "", wants_open: bool = False) -> str:
    _remember(path)
    if wants_open and path.suffix.lower() in VIEWERS:
        more += " Say open it if that's the one."
    if not _launch("-R", str(path)):
        return "I found it but couldn't show it."
    return f"Here is {path.name}.{more}"


def _best_file(q: str, wants_open: bool) -> tuple[Path | None, int]:
    """The best match for a spoken file name, and how many files matched."""
    home = Path.home()
    hits = []
    for line in _spotlight(q):
        p = Path(line)
        if p.is_relative_to(home) and p.exists():
            parts = p.relative_to(home).parts
            if parts and parts[0] != "Library" and not any(
                    x.startswith(".") or x in ("node_modules", "site-packages")
                    for x in parts):
                hits.append(p)
    hits = hits or _sounds_like(q)
    # Closest name first, newest on a tie: "resume" should find "Resume 2026.pdf",
    # not a recently edited "pause-resume-training-notes.md".
    best = max(hits, default=None, key=lambda p: (
        round(_ratio(q.lower(), p.stem.lower()), 1),
        wants_open and p.suffix.lower() in VIEWERS, p.stat().st_mtime))
    return best, len(hits)


def find_files(query: str, wants_open: bool = False) -> str:
    """Shows the best match in Finder.

    With wants_open it opens the file instead, but only if the name is what was
    said; a guess is shown first and waits for "open it".
    """
    q = _clean(query)
    if len(q) < 2 or q.lower() in FILE_TYPES:
        return "I didn't catch the file name."
    best, count = _best_file(q, wants_open)
    if best is None:
        return f"I couldn't find a file called {q}."
    if wants_open and _squash(q) in (_squash(best.name), _squash(best.stem)):
        _remember(best)
        return open_it()
    more = f" There are {count - 1} more." if count > 1 else ""
    return _show(best, more, wants_open)


PDF_PART = re.compile(r"\W*(?:please )?(?:(?:open|go to|show(?: me)?|take me to) (?:the )?(?P<a>.+?) (?:of|in|from) (?:the )?"
                      r"(?P<f1>[\w -]+\.pdf)|in (?:the )?(?P<f2>[\w -]+\.pdf),? (?:open|go to|show(?: me)?) (?:the )?(?P<b>.+?))\W*", re.I)


def pdf_part(heard: str) -> str | None:
    """ "Open the discussion page of sft.pdf"."""
    global _open_pdf
    m = PDF_PART.fullmatch(heard)
    if not m:
        return None
    name = m["f1"] or m["f2"]
    if not _open_pdf or _squash(_open_pdf.name) != _squash(name):
        best, _ = _best_file(_clean(name), True)
        if best is None or best.suffix.lower() != ".pdf":
            return f"I couldn't find a file called {_clean(name)}."
        _open_pdf = best.resolve()
    return go_to_pdf_page(m["a"] or m["b"])


def go_to_pdf_page(what: str) -> str:
    """Show the last PDF opened, in Chrome, at a page number or a section."""
    if _open_pdf is None:
        return "Open a PDF first."
    try:
        found = pdf_pages.find(_open_pdf, what)
    except Exception:                       # a damaged or locked PDF can fail in many ways
        return f"I couldn't read {_open_pdf.name}."
    if found is None:
        return f"I couldn't find {_clean(what)} in {_open_pdf.name}."
    page, why = found
    try:
        chrome.go_pdf(_open_pdf, page)
    except chrome.Unavailable as e:
        return str(e)
    return f"Here is {why}."


def open_it() -> str:
    """Open the last file found, if it is a plain document."""
    global _open_pdf
    if _last_file is None:
        return "Open what? Find a file first."
    try:
        real = _last_file.resolve(strict=True)     # judge a link by its target
        viewer = VIEWERS.get(real.suffix.lower())
        if viewer is None or not real.is_file() or not real.is_relative_to(Path.home()):
            _launch("-R", str(_last_file))
            return f"I can only show {_last_file.name}, not open it."
        if _launch("-a", viewer, str(real)):
            _open_pdf = real if real.suffix.lower() == ".pdf" else _open_pdf
            return f"Opening {_last_file.name}."
    except (OSError, subprocess.SubprocessError):
        pass
    return f"I couldn't open {_last_file.name}."


ACTIONS = {"open_app": ("name",), "open_website": ("url",), "search": ("query", "site"),
           "open_link": ("description",), "press_button": ("label",), "click": ("number",),
           "scroll": ("direction",), "seek_video": ("direction", "time"), "close_tab": (),
           "draft_message": ("text", "to"), "add_to_draft": ("text",),
           "go_to_pdf_page": ("what",), "copy": ("start", "end"), "paste": (),
           "go_back": (), "find_files": ("query",)}


def perform(action: str, args: dict, heard: str = "", place: str = "here") -> str:
    """Run one allowed action; anything else is refused. Returns what to say.

    "Open yarn.pdf" and "find yarn.pdf" are the same action to the model, so the
    words actually heard decide whether the file may be opened.
    """
    if action not in ACTIONS or not isinstance(args, dict):
        return "Sorry, I can't do that."
    given = [args.get(k, "") for k in ACTIONS[action]]
    if not all(isinstance(v, str) for v in given):
        return "Sorry, I can't do that."
    _remember(None)
    try:
        if action == "find_files":
            return find_files(*given, bool(re.match(r"\W*(please )?open\b", heard, re.I)))
        if action == "go_back":
            return go_back(heard)
        if action == "scroll":
            return scroll(*given)
        if action == "seek_video":
            return seek_video(*given, heard)
        if action in ("copy", "paste") and not re.search(rf"\b{action}", heard, re.I):
            return "Sorry, I can't do that."
        if action == "copy":
            return copy(*given)
        if action == "paste":
            return edit("paste")
        if action == "add_to_draft":
            return add_to_draft(*given, heard)
        if action == "go_to_pdf_page":
            return go_to_pdf_page(*given)
        if action == "draft_message":
            return draft_message(*given, heard)
        if action == "close_tab":
            return close_tab(heard)
        return {"open_app": open_app, "open_website": open_website, "search": search,
                "open_link": open_link, "press_button": press_button, "click": click}[action](*given, heard, place)
    except (OSError, subprocess.SubprocessError):
        return "Sorry, that didn't work."
