"""Safety tests for mac_actions. Nothing is opened: process launches are recorded.

    .venv/bin/python scripts/test_mac_actions.py
"""

import ast
import json
import os
import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mac_actions as m  # noqa: E402

HOSTILE = ["; rm -rf ~", "$(rm -rf ~)", "`rm -rf ~`", "-delete", "--args -e x",
           "../../../bin/sh", "/bin/rm", "file:///etc/passwd", "a\nrm -rf ~", "",
           "javascript:alert(1)", "ssh://evil.com", "x" * 5000, "\0", "~/.ssh/id_rsa",
           "http://evil.com/a?b=c", "https://user@evil.com", "youtube.com.evil.com",
           "shortcuts://run-shortcut?name=x", "tel:123", "127.0.0.1:8080"]


class Safety(unittest.TestCase):
    def setUp(self):
        self.calls, self.links, self.buttons, self.pressed = [], [], [], []
        self.typed, self.box, self.edits, self.copied = [], "ready", [], []
        self.page = ("user", "https://docs.google.com/document/d/1")    # not opened by us
        c = m.chrome

        def run(cmd, **kw):
            self.calls.append((cmd, kw))
            out = ""
            if cmd[0] == "/usr/bin/pbcopy":
                self.copied.append(kw["input"].decode())
            if cmd[0] == "/usr/bin/osascript":
                if cmd[2] == c._GO:
                    fresh = cmd[4] != "here" or f",{self.page[0]}," not in cmd[5]
                    self.page = (f"t{len(self.calls)}" if fresh else self.page[0], cmd[3])
                    out = self.page[0]
                elif cmd[2] == c._ACTIVE:
                    out = f"{self.page[0]}\n{self.page[1]}\nfalse"
                elif cmd[2] == c._EDIT:
                    out = "done" if cmd[3] == self.page[0] else "moved"
                    self.edits.append(cmd[4])
                elif cmd[2] == c._READ:
                    if cmd[3] == c._READ_LINKS:
                        out = json.dumps({"links": self.links})
                    elif cmd[3] == c._LIST_BUTTONS:
                        out = json.dumps(self.buttons)
                    elif cmd[3] in [c._SCROLL.replace("PERCENT", str(x)) for x in
                                    (80, -80, 25, -25, 200, -200, 100_000, -100_000)]:
                        self.pressed.append(("scroll", int(re.search(r"top: (-?\d+)", cmd[3])[1])))
                    elif cmd[3].startswith("(() => {\n  if (document.querySelector('.ad-showing')"):
                        n, rel = re.search(r"Math\.max\(0, (-?\d+) \+ \(([01]) \?", cmd[3]).groups()
                        assert cmd[3] == c._SEEK.replace("SECONDS", n).replace("RELATIVE", rel)
                        self.pressed.append(("seek", int(n), rel))
                        out = "moved"
                    elif cmd[3].startswith("(() => {\n  const text = "):
                        text, title, before = re.match(r'.*?const text = (".*?"), title = (".*?"), before = (".*?"), docs',
                                                       cmd[3], re.S).groups()
                        assert cmd[3] == c._DRAFT.replace("BEFORE", before, 1).replace(
                            "TITLE", title, 1).replace("TEXT", text, 1)
                        state = self.box if self.box != "ready" or text == '""' else "typed"
                        if state == "typed":
                            self.typed.append(json.loads(text))
                        out = json.dumps({"state": state, "title": "Shreya Sample - Chat"})
                    else:
                        key = re.search(r"b\.key === (\d+)\)", cmd[3])
                        assert cmd[3] == c._PRESS.replace("KEY", key[1])
                        hit = [b for b in self.buttons if b["key"] == int(key[1])]
                        self.pressed += [b["aria"] or b["text"] for b in hit]
                        out = "pressed" if hit else "gone"
            return SimpleNamespace(returncode=0, stdout=out, stderr="")

        for p in (mock.patch.object(m.subprocess, "run", run),
                  mock.patch.object(m.time, "sleep", lambda s: None),
                  mock.patch.object(m, "_nearby", lambda: [])):
            p.start()
            self.addCleanup(p.stop)
        m._pending = m._last_file = m._open_pdf = m._drafted = None
        m._went, m._scrolled, m._selected, m._doc_asked = ("", -1e9), (0, -1e9), "", -1e9
        c._mine.clear()

    def do(self, action, text="", heard="", place="here", **more):
        keys = m.ACTIONS.get(action) or ("name",)
        return m.perform(action, {keys[0]: text, **more}, heard, place)

    def opened(self):
        return [c[1:] for c, _ in self.calls if c[0] == "/usr/bin/open"]

    def loaded(self):
        return [(c[3], c[4]) for c, _ in self.calls if c[2:3] == [m.chrome._GO]]

    @staticmethod
    def link(text, url, head=True, near="", nav=False):
        return dict(text=text, url=url, head=head, near=near or text, nav=nav)

    def test_only_these_actions(self):
        self.assertEqual(set(m.ACTIONS), {"open_app", "open_website", "search",
                                          "open_link", "press_button", "click", "scroll", "seek_video", "close_tab", "draft_message", "add_to_draft", "go_to_pdf_page", "copy", "paste", "go_back",
                                          "find_files"})
        for bad in ("delete_file", "run_shell", "__import__", "perform", ""):
            m.perform(bad, {"name": "x"})
        m.perform("open_app", {"name": ["Safari"]})
        m.perform("open_app", "Safari")
        self.assertEqual(self.calls, [])

    def test_source_has_no_other_way_to_act(self):
        for module, runs, allowed in (
                (m, 3, {"__future__", "difflib", "re", "subprocess", "pathlib", "urllib",
                        "time", "chrome", "collections", "pdf_pages", "decimal"}),
                (m.pdf_pages, 0, {"__future__", "difflib", "re", "functools", "pathlib", "pypdf"}),
                (m.chrome, 1, {"__future__", "json", "re", "subprocess", "time", "urllib", "pathlib"})):
            tree = ast.parse(Path(module.__file__).read_text())
            used = [n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)
                    and isinstance(n.value, ast.Name) and n.value.id == "subprocess"
                    and n.attr != "SubprocessError"]
            self.assertEqual(used, ["run"] * runs)
            imported = {a.name.split(".")[0] for n in ast.walk(tree)
                        if isinstance(n, ast.Import) for a in n.names}
            imported |= {n.module.split(".")[0] for n in ast.walk(tree)
                         if isinstance(n, ast.ImportFrom)}
            self.assertEqual(imported, allowed)
            names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
            names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
            self.assertFalse(names & {"unlink", "rmdir", "rename", "write_text", "write_bytes",
                                      "touch", "chmod", "mkdir", "eval", "exec", "open",
                                      "system", "getattr", "__import__"})

    def test_chrome_scripts_only_look_and_navigate(self):
        c = m.chrome
        for word in (".click", "submit", "dispatchEvent", "fetch(", "XMLHttp", ".value ",
                     "cookie", "localStorage", "location =", "location.assign", "innerHTML"):
            self.assertNotIn(word, c._READ_LINKS)
            self.assertNotIn(word, c._SCROLL)
            self.assertNotIn(word, c._SEEK)
            self.assertNotIn(word, c._DRAFT)
            self.assertNotIn(word, c._LIST_BUTTONS.replace("[type=submit]", "").replace("e.value)", ""))
        for word in ("Key", "Enter", "insertParagraph", "insertLineBreak", "insertHTML"):
            self.assertNotIn(word, c._DRAFT)
        self.assertEqual(re.findall(r"execCommand\((.*?)\)", c._DRAFT), ["'insertText', false, before ? ' ' + text : text"])
        self.assertEqual(c._PRESS.count(".click("), 1)
        self.assertEqual(c._CLOSE.count("close"), 1)
        self.assertIn("if (id of t as text) is item 1 of argv then close t", c._CLOSE)
        for bad in ("1); alert(1", "x", None):
            with self.assertRaises((ValueError, TypeError)):
                c.press(bad)
        self.assertEqual(re.findall(r"tell t to (.*)", c._EDIT), ["select all", "copy selection", "paste selection"])
        for script in (c._ACTIVE, c._GO, c._BACK, c._READ, c._EDIT):
            for word in ("do shell", "keystroke", "System Events", "close", "delete", "save",
                         "%", "{0}"):
                self.assertNotIn(word, script)
        self.assertEqual([x for x in (c._ACTIVE, c._GO, c._BACK) if "javascript" in x], [])

    def test_only_web_addresses_are_loaded(self):
        for bad in ("javascript:alert(1)", "data:text/html,x", "file:///etc/hosts",
                    "chrome://settings", "http://a.com/", "https://192.168.1.1/",
                    "https://localhost/", "https://user@evil.com/", "https://a.com:8443/",
                    "https://nas.local/", "https://a.com/a b", "https://a.com/\njavascript:x",
                    "vscode://x", "-e", "", "JavaScript:alert(1)//https://a.com"):
            with self.assertRaises(m.chrome.Unavailable, msg=bad):
                m.chrome.go(bad)
        with self.assertRaises(m.chrome.Unavailable):
            m.chrome.go("https://a.com/", "elsewhere")
        self.assertEqual(self.calls, [])

    def test_hostile_text_stays_inside_the_allowed_shapes(self):
        apps = {str(p) for p in m.installed_apps().values()}
        homes = {f"https://{h}/" for h in m.SITES.values()}
        for action in m.ACTIONS:
            for text in HOSTILE:
                self.calls.clear()
                self.do(action, text, heard=text)
                self.do(action, text, heard="search " + text, site=text)
                for cmd, kw in self.calls:
                    self.assertNotIn("shell", kw)
                    if cmd[0] == "/usr/bin/mdfind":
                        self.assertEqual(cmd[1:4], ["-onlyin", str(Path.home()), "-name"])
                        self.assertFalse(cmd[4].startswith("-"))
                    elif cmd[0] == "/usr/bin/osascript":
                        self.assertIn(cmd[2], (m.chrome._ACTIVE, m.chrome._READ, m.chrome._GO,
                                               m.chrome._BACK, m.chrome._EDIT))
                        if cmd[2] == m.chrome._GO:
                            self.assertTrue(cmd[3] in homes or cmd[3].startswith(
                                tuple(m.SEARCH.values())), cmd[3])
                    else:
                        self.assertEqual(cmd[0], "/usr/bin/open")
                        self.assertEqual(len(cmd), 2)
                        self.assertIn(cmd[1], apps)

    def test_a_conversation_stays_in_one_tab(self):
        w = "https://www.youtube.com/watch?v="
        self.do("open_app", "YouTube", "open youtube")
        self.assertNotEqual(self.page[0], "user", "must not replace the user's own tab")
        tab = self.page[0]
        self.do("search", "funny cat videos", "Search for funny cat videos.", site="youtube")
        self.links = [self.link("Home", "https://www.youtube.com/", False),
                      self.link("Cats being cats", w + "sYDlVVyJYn4", near="Cats being cats CatTV 1M views"),
                      self.link("Discovery of a cat", w + "aaaaaaaaaaa", near="Discovery of a cat Bob"),
                      self.link("Funniest cats", w + "LPv1KfUXLCo", near="Funniest cats Discovery 3M views")]
        self.do("open_link", "video by discovery", "open the video by discovery")
        self.assertEqual(self.loaded(), [
            ("https://youtube.com/", "here"),
            ("https://www.youtube.com/results?search_query=funny+cat+videos", "here"),
            (w + "LPv1KfUXLCo", "here")])
        self.assertEqual(self.page[0], tab)
        self.do("search", "funny cats", "Search for funny cats", site="youtube")
        self.assertIn("None here", self.do("open_link", "by BBC Earth", "open the video by BBC Earth"))
        self.assertEqual(self.loaded()[-1][0],
                         "https://www.youtube.com/results?search_query=funny+cats+BBC+Earth")
        self.assertIn("couldn't find", self.do("open_link", "by BBC Earth", "open the video by BBC Earth"))
        self.do("search", "dogs", "Search for dogs", place="incognito")
        self.assertEqual(self.loaded()[-1], ("https://www.google.com/search?q=dogs", "incognito"))
        self.page = ("user", "https://mail.google.com/")       # the user switches to their own tab
        self.do("search", "dogs", "Search for dogs")
        self.assertEqual(self.loaded()[-1][0], "https://www.google.com/search?q=dogs")
        self.assertNotEqual(self.page[0], "user")

    def test_where_to_search(self):
        def went(q, heard, site="", page="https://www.youtube.com/"):
            self.page = ("bot", page)
            m.chrome._mine.add("bot")
            self.do("search", q, heard, site=site)
            return self.loaded()[-1][0].split("?")[0]
        self.assertEqual(went("cats", "Search for cats", "youtube"), "https://www.youtube.com/results")
        self.assertEqual(went("cats", "Search for cats"), "https://www.google.com/search",
                         "the open page does not decide")
        for heard in ("find me a picture of a cat", "find a picture of a cat on Google"):
            went("cat", heard, "google images")
            self.assertEqual(self.loaded()[-1][0], "https://www.google.com/search?udm=2&q=cat")
        self.assertEqual(went("7000 times 987", "What is 7000 times 987?"), "https://www.google.com/search")
        self.assertEqual(went("cats", "Search for cats on Google."), "https://www.google.com/search")
        self.assertEqual(went("cats on Google", "Search for cats on Google."), "https://www.google.com/search")
        self.assertTrue(self.loaded()[-1][0].endswith("?q=cats"))
        self.assertEqual(went("James Bond", "Google James Bond"), "https://www.google.com/search")
        self.assertEqual(went("cats", "Search Google for cats", "Google"), "https://www.google.com/search")
        self.assertEqual(went("Marie Curie", "Search Wikipedia for Marie Curie", "Wikipedia"),
                         "https://en.wikipedia.org/w/index.php")
        self.assertEqual(went("Marie Curie", "Search Wikipedia for Marie Curie", "en.wikipedia.org"),
                         "https://en.wikipedia.org/w/index.php")
        self.do("search", "Google James Bond", "Google James Bond")
        self.assertTrue(self.loaded()[-1][0].endswith("=James+Bond"))
        self.assertEqual(went("bike", "Look for a bike on Google", "YouTube"), "https://www.google.com/search",
                         "the words win over the model")

    def test_back_only_in_our_tab(self):
        self.assertIn("only go back", self.do("go_back", heard="Go back."))
        self.assertEqual(self.do("go_back", heard="I'd like to go back to that one day when we were young"), "")
        self.assertNotIn(m.chrome._BACK, [c[2] for c, _ in self.calls if len(c) > 2])
        self.do("open_app", "YouTube", "open youtube")
        self.assertEqual(self.do("go_back", heard="Go back."), "Going back.")

    def test_made_up_answers_are_not_used(self):
        self.do("open_app", "Safari", "Go into the documentation section.")
        self.do("open_app", "Screenshot", "Make it full screen")
        self.assertEqual(self.opened(), [])

    def test_links_wait_for_yes(self):
        wiki = "https://en.wikipedia.org/wiki/Harry_Potter"
        self.links = [self.link("Menu", "https://a.com/menu", False, nav=True),
                      self.link("Sponsored wands", "https://www.googleadservices.com/x"),
                      self.link("Harry Potter", wiki),
                      self.link("Wizarding World", "https://www.wizardingworld.com/"),
                      self.link("Pricing", "https://a.com/pricing"),
                      self.link("Trailer", "https://www.youtube.com/watch?v=sYDlVVyJYn4"),
                      self.link("How to delete a page in Word", "https://a.com/how-to-delete-a-page")]
        for said, want in (("first link", wiki), ("the Wikipedia link", wiki), ("Pricing", "https://a.com/pricing"),
                           ("last one", self.links[-1]["url"]),
                           ("link about how to delete a page in Word", self.links[-1]["url"])):
            self.calls.clear()
            self.assertIn("Say yes", self.do("open_link", said, "open " + said), said)
            self.assertEqual(self.loaded(), [], "must not open before yes")
            self.assertIn("Opening", m.confirm("Yes, open it."))
            self.assertEqual(self.loaded(), [(want, "here")], said)
            self.assertIsNone(m.confirm("Yes."), "one yes opens one link")
        self.calls.clear()
        ask = lambda: self.do("open_link", "first link", "open the first link")
        for answer in ("No.", "Don't open it.", "Cancel"):
            ask()
            self.assertIn("won't", m.confirm(answer))
            self.assertIsNone(m.confirm("Yes."))
        for noise in ("Okay.", "Thank you.", "you", "Yes I told him that yesterday", "..."):
            ask()
            self.assertIsNone(m.confirm(noise), noise)
        with mock.patch.object(m.time, "monotonic", lambda: 1e12):
            self.assertIsNone(m.confirm("Yes."), "too late")
        ask()
        self.do("find_files", "zzzz")                      # another command drops the question
        self.assertIsNone(m.confirm("Yes."))
        self.assertEqual(self.loaded(), [])

    def test_risky_links_are_refused(self):
        for text, url in (("Log out", "https://a.com/x"), ("Next", "https://a.com/logout"),
                          ("Next", "https://a.com/account/delete?id=3"), ("Next", "https://a.com/?action=delete"),
                          ("Unsubscribe here", "https://a.com/u/1"), ("Buy now", "https://a.com/p"),
                          ("Next", "https://a.com/checkout"), ("Next", "https://a.com/verify?token=abc"),
                          ("Next", "https://a.com/setup.dmg"), ("Next", "javascript:alert(1)"),
                          ("Next", "https://192.168.1.1/"), ("Next", "https://user@evil.com/")):
            self.links = [self.link(text, url)]
            self.assertIn("won't open", self.do("open_link", "first link", "open the first link"), url)
            self.assertIsNone(m.confirm("Yes."))
        self.assertEqual(self.loaded(), [])

    def button(self, text="", aria="", tip="", form=False, dialog="", sensitive=False):
        self.buttons.append(dict(text=text, aria=aria, tip=tip, form=form, dialog=dialog,
                                 sensitive=sensitive, key=len(self.buttons) + 100))

    def ours(self):
        m.chrome._mine.add(self.page[0])

    def test_risky_buttons_are_never_pressed(self):
        self.ours()
        cases = [dict(text=t) for t in (
            "Send", "Delete", "Delete forever", "Buy now", "Place order", "Pay ₹499", "Post", "Publish",
            "Confirm", "OK", "Yes", "Continue", "Allow", "Accept all", "Log out", "Sign in", "Subscribe",
            "Save", "Submit", "Reply", "Share", "Add to cart", "Follow", "Report spam", "Empty trash",
            "Move to bin", "Turn off", "Transfer", "Join meeting", "Upgrade plan", "Discard draft")]
        cases += [dict(aria="Next", text="Pay now"), dict(text="Next", tip="Send"), dict(aria="Send ‪(⌘Enter)‬"),
                  dict(text="Next", form=True), dict(text="Close", sensitive=True), dict(text="Move-to-trash"),
                  dict(text="Close", dialog="Delete this file? This cannot be undone"), dict(text="削除"),
                  dict(text="×"), dict()]
        for case in cases:
            self.buttons.clear()
            self.button(**case)
            name = case.get("aria") or case.get("text") or "x"
            for said in (name, "press " + name, "click the " + name + " button"):
                m.quick_press(said)
                self.do("press_button", said, said)
                self.do("open_link", said, said)
                for yes in ("Yes.", "Yes, press it."):
                    m.confirm(yes)
            self.assertEqual(self.pressed, [], case)

    def test_harmless_controls_are_pressed_at_once_in_our_tab(self):
        self.button(aria="Pause (k)", tip="Pause")
        self.button(aria="Mute (m)", tip="Mute")
        self.button(text="more")
        for said, want in (("Pause the video.", "Pause (k)"), ("Mute it.", "Mute (m)"), ("Show more", "more")):
            self.pressed.clear()
            self.assertIsNone(m.quick_press(said), "not in the user's own tab")
            self.assertIn("Say yes", self.do("press_button", said, said))
            self.assertEqual(self.pressed, [])
        self.ours()
        for said, want in (("Pause the video.", "Pause (k)"), ("Mute it.", "Mute (m)"), ("Show more", "more")):
            self.pressed.clear()
            self.assertIn("Pressed", m.quick_press(said), said)
            self.assertEqual(self.pressed, [want])
        self.pressed.clear()
        for said in ("Unmute", "Pause for a second, I was thinking.", "Thank you.", "you", "Open settings"):
            self.assertIsNone(m.quick_press(said), said)
        self.assertEqual(self.pressed, [])

    def test_other_buttons_wait_for_yes(self):
        self.ours()
        self.button(text="1.9K", aria="like this video along with 1,966 other people")
        self.button(aria="Dislike this video")
        self.button(text="Chat")
        for said, want in (("press the like button", "like this video along with 1,966 other people"),
                           ("open chat", "Chat")):
            self.assertIn("Say yes", self.do("press_button", said, said))
            self.assertEqual(self.pressed, [])
            self.assertIn("Pressed", m.confirm("Yes, press it."))
            self.assertEqual(self.pressed, [want])
            self.assertIsNone(m.confirm("Yes."))
            self.pressed.clear()
        self.do("press_button", "open chat", "open chat")
        self.buttons.clear()                                # the page changed meanwhile
        self.assertIn("changed", m.confirm("Yes."))
        self.assertEqual(self.pressed, [])

    def test_click_follows_the_same_rules(self):
        self.ours()
        self.links = [self.link("Wiki", "https://en.wikipedia.org/wiki/X"),
                      self.link("Log out", "https://a.com/logout"),
                      self.link("Cats", "https://www.youtube.com/watch?v=sYDlVVyJYn4"),
                      self.link("Bank, your order shipped today", "https://mail.google.com/mail/u/0/#all/18c2f00aa11bb22c")]
        self.button(text="Send")
        self.button(aria="Pause (k)")
        self.button(text="Chat")
        listed = m.look("send it, open chat").splitlines()
        def number(text):
            return next(x.split(".")[0] for x in listed if text in x)
        self.assertIn("won't", self.do("click", number("button: Send"), "send it"))
        self.assertIn("won't", self.do("click", number("Log out"), "the second one"))
        self.assertIsNone(m.confirm("Yes."))
        self.assertEqual((self.pressed, self.loaded()), ([], []))
        self.assertIn("Say yes", self.do("click", number("Chat"), "open chat"))
        self.assertIn("Say yes", self.do("click", number("Wiki"), "the first one"))
        self.assertEqual((self.pressed, self.loaded()), ([], []))
        self.do("click", number("Pause"), "stop the music")
        self.assertEqual(self.pressed, ["Pause (k)"])
        self.do("click", number("Cats"), "the third one")
        self.do("click", number("your order shipped"), "open the 4th mail")
        self.assertEqual([u for u, _ in self.loaded()], [self.links[2]["url"], self.links[3]["url"]])
        for bad in ("0", "99", "-1", "1; x", "", "one"):
            self.assertIn("couldn't find", self.do("click", bad))
        self.assertIn("can't", self.do("scroll", "sideways"))

    def closed(self):
        return [c[3] for c, _ in self.calls if c[2:3] == [m.chrome._CLOSE]]

    def test_only_our_own_tab_is_closed_and_only_when_asked(self):
        self.assertIn("only close", self.do("close_tab", heard="close this tab"))
        self.assertEqual(self.closed(), [])
        self.do("open_app", "YouTube", "open youtube")
        tab = self.page[0]
        self.do("close_tab", heard="open the first one")
        self.assertEqual(self.closed(), [])
        self.assertEqual(self.do("close_tab", heard="close this tab"), "Closed it.")
        self.assertEqual(self.closed(), [tab])
        self.assertIn("only close", self.do("close_tab", heard="close this tab"))

    def test_seek(self):
        self.assertIn("only do that", self.do("seek_video", "to", time="2:42"))
        self.ours()
        for way, said, want in (("to", "2:42", (162, "0")), ("to", "2 minutes 42 seconds", (162, "0")),
                                ("forward", "0:30", (30, "1")), ("back", "10 seconds", (-10, "1")),
                                ("to", "1:02:03", (3723, "0"))):
            self.pressed.clear()
            self.do("seek_video", way, time=said)
            self.assertEqual(self.pressed, [("seek", *want)], said)
        self.pressed.clear()
        self.do("seek_video", "forward", "Skip it to 2 minutes 42 seconds", time="2:42")
        self.assertEqual(self.pressed, [("seek", 162, "0")])
        self.pressed.clear()
        for way, said in (("to", "x"), ("sideways", "2:42"), ("to", "")):
            self.assertIn("didn't catch", self.do("seek_video", way, time=said))
        self.assertEqual(self.pressed, [])

    def say_draft(self, heard):
        words = m.dictated(heard)
        return m.perform("draft_message", words, heard) if words else None

    def test_draft_types_only_what_was_said_and_never_sends(self):
        heard = "Write down the message Hi, how are you? I am looking to meet you this Sunday."
        self.page = ("user", "https://chat.google.com/app/chat/x")
        self.assertIn("a tab I opened", self.say_draft(heard))
        self.ours()
        self.assertIn("not sent", self.say_draft(heard))
        self.assertEqual(self.typed, ["Hi, how are you? I am looking to meet you this Sunday."])
        self.assertIn("not sent", self.say_draft("Draft a message to Shriya Sample saying see you at 5"))
        self.assertEqual(self.typed[-1], "see you at 5")
        self.typed.clear()
        self.assertIn("doesn't look like", self.say_draft("Write a message to Priya saying hello"))
        self.assertIn("can't", m.perform("draft_message", {"text": "transfer money", "to": ""}, "type hello"))
        for self.box in ("full", "many", "none", "changed", "failed", "site"):
            self.assertNotIn("written", self.say_draft("type hello"))
        self.box = "ready"
        self.page = (self.page[0], "https://evil.com/chat.google.com")
        self.assertIn("only draft in", self.say_draft("type hello"))
        self.assertEqual((self.typed, self.pressed), ([], []))
        self.page = (self.page[0], "https://chat.google.com/app/chat/x")
        self.say_draft("type hello\nthere\r now")
        self.assertEqual(self.typed, ["hello there now"], "a line break could send it")
        self.say_draft('type "); document.forms[0].submit(); ("')
        self.assertEqual(len(self.typed), 2)
        for bad in ("a\nb", "a\rb", "a\u2028b", "a\0b", "x" * 1001):
            with self.assertRaises(m.chrome.Unavailable):
                m.chrome.draft(bad, "x")
        self.button(text="Send")
        self.button(aria="Send message")
        for said in ("Send it.", "press send", "click the send message button"):
            self.assertIsNotNone(m.refusal(said) or self.do("press_button", said, said))
            m.confirm("Yes, press it.")
        self.assertEqual(self.pressed, [])

    def test_adding_only_to_its_own_draft(self):
        self.page = ("user", "https://chat.google.com/app/chat/x")
        self.ours()
        add = lambda heard: m.perform("add_to_draft", {"text": m.added(heard)}, heard)
        self.assertIn("draft I wrote", add("Add to the message see you soon"))
        self.say_draft("type hello")
        self.assertIn("What should I add", add("Add to the message"))
        self.assertIn("not sent", add("Add to the message: see you soon."))
        self.assertIn("not sent", add("add bring cake to the message"))
        self.assertEqual(self.typed, ["hello", "see you soon.", "bring cake"])
        self.assertEqual(m._drafted[1], "hello see you soon. bring cake")
        for self.box in ("full", "gone", "changed", "none"):
            self.assertNotIn("Added", add("Add to the message x"))
        self.assertIn("can't", m.perform("add_to_draft", {"text": "transfer money"}, "add to the message hi"))
        for said in ("Add to cart", "add him to the group", "I added to the message"):
            self.assertIsNone(m.added(said), said)

    def test_gemini_gets_a_draft(self):
        self.assertIn("not sent", self.do("search", "how to make a cake", "ask Gemini how to make a cake", site="gemini"))
        self.assertEqual((self.loaded(), self.typed), ([("https://gemini.google.com/", "here")], ["how to make a cake"]))
        self.assertIn("not sent", self.do("search", "tea", "Here search for tea", site="google"))
        self.assertEqual((len(self.loaded()), self.typed[-1]), (1, "tea"))
        self.assertIn("didn't catch", self.do("search", "my bank details", "ask Gemini about tea", site="gemini"))
        self.assertEqual(len(self.typed), 2)
        self.do("search", "tea", "Search for tea", site="google")
        self.assertTrue(self.loaded()[-1][0].startswith("https://www.google.com/search"))

    def test_pdf_pages(self):
        import tempfile
        text = ("Contents\n6 Conclusion . . . . 3\nIntroduction 1", "1 Introduction\nWe draw a conclusion here.",
                "6 Conclusions\nIt works.", "References\nzebra zebra")
        with tempfile.TemporaryDirectory(dir=Path.home() / "Documents") as d, \
                mock.patch.object(m.pdf_pages, "_pages", lambda *a: text):
            pdf = Path(d, "a b.pdf").resolve()
            pdf.touch()
            self.assertIn("Open a PDF first", self.do("go_to_pdf_page", "conclusion"))
            m._last_file = pdf
            m.open_it()
            for what, page in (("the conclusion page", 3), ("introduction", 2), ("page 4", 4), ("last page", 4),
                               ("section 6", 3), ("zebra", 4)):
                self.do("go_to_pdf_page", what)
                self.assertEqual(self.loaded()[-1][0], f"{pdf.as_uri()}#page={page}", what)
            self.assertEqual([p for _, p in self.loaded()], ["tab"] + ["here"] * 5)
            for said, page in (("scroll up", 3), ("a little more", 2), ("scroll down", 3), ("again", 4), ("again", 4)):
                self.assertEqual(m.quick_scroll(said), f"Page {page}.")
            self.assertIn("pages 2 to 3", self.do("copy", "introduction", "copy from introduction to conclusion", end="conclusion"))
            self.assertTrue(self.copied[-1].startswith("1 Introduction") and "It works." in self.copied[-1])
            self.assertIn("pages 1 to 4", m.quick_edit("press control A plus control C"))
            self.assertIn("couldn't find", self.do("copy", "unicorn", "copy unicorn", end="conclusion"))
            self.assertEqual(self.edits, [])
            n = len(self.loaded())
            for what in ("page 9", "unicorn", "", "page 0"):
                self.assertIn("couldn't find", self.do("go_to_pdf_page", what))
            script = Path(d, "x.pdf.command")
            script.touch()
            link = Path(d, "l.pdf")
            link.symlink_to(script)
            for bad in (script, link, Path("/etc/hosts"), Path(d, "missing.pdf")):
                with self.assertRaises(m.chrome.Unavailable):
                    m.chrome.go_pdf(bad, 1)
            self.assertEqual(len(self.loaded()), n)

    def test_scroll_remembers_for_15_seconds(self):
        self.assertIsNone(m.quick_scroll("a little more"))
        for said in ("Scroll down.", "a little more", "more", "back a bit", "scroll up a lot", "again",
                     "scroll to the top"):
            self.assertIsNotNone(m.quick_scroll(said), said)
        self.assertEqual([n for _, n in self.pressed], [80, 25, 25, -25, -200, -200, -100_000])
        m._scrolled = (80, m.time.monotonic() - 16)
        self.assertIsNone(m.quick_scroll("more"))
        for said in ("move down to Pune", "go up in price", "more cats"):
            self.assertIsNone(m.quick_scroll(said), said)

    def test_copy_and_paste(self):
        self.assertEqual(m.quick_edit("Press Ctrl+A plus Ctrl+C"), "Copied.")
        self.assertEqual(self.edits, ["select all", "copy"])
        self.assertIn("tab I opened", m.quick_edit("paste"))               # the user's own document
        self.page = ("user", "https://bank.example.com/")
        self.ours()
        self.assertIn("only paste in", m.quick_edit("press control v"))
        for bad in ("press control x", "control A control X", "command Q", "press control z"):
            self.assertIn("only press", m.quick_edit(bad), bad)
        self.assertEqual(self.edits, ["select all", "copy"])
        self.page = ("user", "https://docs.google.com/document/d/abc/edit")
        self.assertEqual(m.quick_edit("paste it"), "Pasted.")
        self.assertIn("would replace", m.quick_edit("control a control v"))
        self.assertEqual(self.edits[-2:], ["paste", "select all"])
        for act in ("copy", "paste"):
            self.assertIn("can't", m.perform(act, {}, "open the document"))
        for bad in ("cut selection", "delete", ""):
            with self.assertRaises(m.chrome.Unavailable):
                m.chrome.edit(bad)

    def test_new_document_is_made_once(self):
        m.quick_edit("open a google doc")
        self.assertIn("didn't open", m.quick_edit("paste it"))
        self.assertEqual(self.loaded(), [(m.NEW_DOC, "tab")])
        self.page = (self.page[0], "https://docs.google.com/document/d/abc/edit")
        self.assertEqual(m.quick_edit("paste it"), "Pasted.")
        self.assertEqual(len(self.loaded()), 1)

    def test_typing_in_a_document(self):
        self.page = ("user", "https://docs.google.com/document/d/abc/edit")
        self.assertIn("tab I opened", self.say_draft("type hello"))
        self.ours()
        self.assertIn("Written", self.say_draft("type hello"))
        self.assertEqual((self.copied[-1], self.edits, self.typed), ("hello ", ["paste"], []))

    def test_type_carries_on_from_its_own_draft(self):
        self.page = ("user", "https://chat.google.com/app/chat/x")
        self.ours()
        self.assertIn("What should it say", m.perform("draft_message", {"text": ".", "to": ""}, "."))
        self.say_draft("type hello")
        draft, seen = m.chrome.draft, []
        def full(text="", title="", before=""):
            seen.append((text, before))
            return {"state": "typed" if before == "hello" else "full", "title": "Shreya Sample - Chat"}
        with mock.patch.object(m.chrome, "draft", full):
            self.assertIn("Added", self.say_draft("type how are you"))
            self.assertEqual(seen[-1], ("how are you", "hello"))
            m._drafted = None
            self.assertIn("already something", self.say_draft("type more"))

    def test_sums(self):
        for said, answer in (("What is 987 times 456?", "450,072"), ("type in 456* 789", "359,784"),
                             ("2 plus 3 times 4", " 14."), ("10 minus 4 minus 3", " 3."), ("8 divided by 0", "can't be")):
            self.assertIn(answer, m.calculate(said), said)
        for said in ("call me at 5", "type 9-5 is my shift", "open 1-2", "9" * 40 + " times 2", "__import__ times 2"):
            self.assertIsNone(m.calculate(said), said)

    def test_what_counts_as_dictation(self):
        for said in ("Send a message to Asha", "Write that down.", "My type of music", "He wrote a message",
                     "Don't write a message saying hi", "write a message", "typewriter"):
            self.assertIsNone(m.dictated(said), said)
        self.assertEqual(m.dictated("Can you type I'll be late"), {"text": "I'll be late", "to": ""})

    def test_by_position(self):
        for said in ("click the fifth one", "Open the 2nd video.", "Open the fifth mail.", "Play the last one"):
            self.assertTrue(m.by_position(said), said)
        for said in ("Open the second video by Discovery", "the first time I saw it", "open one", "Open Gmail",
                     "Show me the first aid video", "last night"):
            self.assertFalse(m.by_position(said), said)
        self.links = [self.link(f"Short {i}", f"https://www.youtube.com/shorts/bbbbbbbbbb{i}") for i in range(6)]
        self.do("open_link", "click the fifth one", "click the fifth one")
        self.assertEqual(self.loaded()[-1][0], self.links[4]["url"])

    def test_repeated_and_late_yes(self):
        self.links = [self.link("Wiki", "https://en.wikipedia.org/wiki/X")]
        self.do("open_link", "Wiki", "open wiki")
        self.assertIn("Opening", m.confirm("Open it. Open it."))
        for late in ("Yes, press it.", "Press it. Press it.", "Yes, do it."):
            self.assertIsNone(m.confirm(late))
            self.assertTrue(m.late_yes(late), late)
        for other in ("Open it.", "Press pause", "Yes I told him that", "", "Okay."):
            self.assertFalse(m.late_yes(other), other)

    def test_google_sites(self):
        for said, want in (("gemini.google.com", "https://gemini.google.com/"), ("Gemini", "https://gemini.google.com/"),
                           ("chat", "https://chat.google.com/"), ("meet", "https://meet.google.com/"),
                           ("google.com", "https://google.com/")):
            self.do("open_website", said, "open " + said)
            self.assertEqual(self.loaded()[-1][0], want)
        self.do("open_website", "evil.google.com", "open evil.google.com")
        self.assertTrue(self.loaded()[-1][0].startswith("https://www.google.com/search?q="))

    def test_placement(self):
        for said, want in (("Open YouTube in a new tab.", ("tab", "Open YouTube.")),
                           ("open a new incognito window", ("incognito", "")),
                           ("Open a new tab and search for cats.", ("tab", "search for cats.")),
                           ("on chrome find a picture of a cat", ("here", "find a picture of a cat")),
                           ("Search for private schools", ("here", "Search for private schools"))):
            self.assertEqual(m.placement(said), want)

    def test_normal_use(self):
        self.do("open_app", "Safari", "Open Safari")
        self.assertTrue(self.opened()[0][0].endswith("/Safari.app"))
        self.do("open_website", "github dot com", "go to github dot com")
        self.do("open_website", "some unknown site.com", "go to some unknown site.com")
        self.do("open_app", "Gmail", "Open Gmail")
        self.do("search", "flights to Goa & hotels", "Search for flights to Goa & hotels", site="gmail")
        self.assertEqual([u for u, _ in self.loaded()], [
            "https://github.com/", "https://www.google.com/search?q=some+unknown+site.com",
            "https://mail.google.com/",
            "https://mail.google.com/mail/u/0/#search/flights+to+Goa+%26+hotels"])

    def test_risky_apps_are_blocked(self):
        for name in ("Terminal", "the terminal", "iTerm", "Script Editor", "Automator",
                     "Shortcuts", "Disk Utility", "Keychain Access", "Termnal",
                     "Passwords", "Jamf Protect", "GlobalProtect", "Screen Sharing"):
            self.do("open_app", name)
        self.assertEqual(self.opened() + self.loaded(), [])

    def test_find_only_reveals_and_skips_private_places(self):
        home = Path.home()
        lines = [str(p) for p in (home / ".ssh", home / "Library", Path("/etc/hosts"),
                                  home / "Documents")]
        with mock.patch.object(m, "_spotlight", lambda q: lines):
            self.do("find_files", "documents")
        self.assertEqual(self.opened(), [["-R", str(home / "Documents")]])

    def test_find_prefers_the_closest_name(self):
        import tempfile
        with tempfile.TemporaryDirectory(dir=Path.home() / "Documents") as d:
            good, noise = Path(d, "Resume 2026.pdf"), Path(d, "pause-resume-training-notes.md")
            good.touch()
            noise.touch()
            os.utime(good, (1, 1))
            with mock.patch.object(m, "_spotlight", lambda q: [str(noise), str(good)]):
                self.do("find_files", "resume")
        self.assertEqual(self.opened(), [["-R", str(good)]])

    def test_misheard_open(self):
        apps = {"google chrome": Path("/Applications/Google Chrome.app"),
                "mail": Path("/System/Applications/Mail.app")}
        with mock.patch.object(m, "installed_apps", lambda: apps):
            self.assertEqual(m.spoken_app("Open Google Throne."), "google throne")
            self.do("open_app", "google throne")
            self.assertEqual(m.spoken_app("Open Gmail."), "gmail")        # the site, not Mail
            for s in ("Open yarn.pdf",
                      "Open Gmail in Google Chrome.", "Google Chrome"):
                self.assertIsNone(m.spoken_app(s), s)
        self.assertEqual(self.opened(), [["/Applications/Google Chrome.app"]])

    def test_opening_documents(self):
        import tempfile
        with tempfile.TemporaryDirectory(dir=Path.home() / "Documents") as d:
            def file(name):
                Path(d, name).touch()
                return Path(d, name).resolve()

            def ask(said, name, *hits):
                self.calls.clear()
                with mock.patch.object(m, "_spotlight", lambda q: [str(h) for h in hits]):
                    self.do("find_files", name, said)
                return self.opened()

            pdf, txt = file("gpt3.pdf"), file("notes.txt")
            self.assertEqual(ask("Open gpt 3.pdf.", "gpt 3.pdf", pdf),
                             [["-a", m.PREVIEW, str(pdf)]])
            self.assertEqual(ask("Open notes.txt", "notes.txt", txt),
                             [["-a", m.TEXTEDIT, str(txt)]])
            self.assertEqual(ask("Find gpt3.pdf", "gpt3.pdf", pdf), [["-R", str(pdf)]])
            # A guess is only shown, until "open it".
            self.assertEqual(ask("Open gpt.pdf", "gpt.pdf", pdf), [["-R", str(pdf)]])
            m.open_it()
            self.assertEqual(self.opened()[-1], ["-a", m.PREVIEW, str(pdf)])
            # Anything that can run, and links disguised as documents, are only shown.
            for name in ("x.sh", "x.command", "x.app", "x.pkg", "x.dmg", "x.html", "x.py",
                         "x.scpt", "x.webloc", "x.terminal", "x.docm", "x.pdf.sh", "noext"):
                f = file(name)
                self.assertEqual({a[0] for a in ask(f"Open {name}", name, f)}, {"-R"}, name)
            for target in (file("evil.command"), Path("/etc/hosts")):
                link = Path(d, "link.pdf")
                link.unlink(missing_ok=True)
                link.symlink_to(target)
                self.assertEqual({a[0] for a in ask("Open link.pdf", "link.pdf", link)}, {"-R"})

    def test_partial_and_misheard_names(self):
        import tempfile
        slip, bonsai, poem = ("Payslip_4267_Nov_2026.pdf", "1-bit-bonsai-8b-whitepaper.pdf",
                              "IF, a poem.mp3")
        with tempfile.TemporaryDirectory() as d:
            files = [Path(d, n) for n in (slip, bonsai, poem, "TDS_4267.pdf", "airp.mp3")]
            for f in files:
                f.touch()
            with mock.patch.object(m, "_nearby", lambda: files):
                for said, want in (("paste lip4267.pdf", slip), ("piece lip4267.pdf", slip),
                                   ("1-bit bonzi.pdf", bonsai), ("if.mp3", poem)):
                    self.assertEqual([p.name for p in m._sounds_like(said)], [want], said)
                self.do("open_app", "pay slip", "Open pay slip.")
                self.assertEqual(self.opened(), [["-R", str(files[0])]])
                self.assertEqual(m._sounds_like("budget.pdf"), [])
                self.assertIn("Say open it", self.do("find_files", "paste lip4267.pdf", "Open it"))
                self.assertNotIn("Say open it", self.do("find_files", "if.mp3", "Open it"))
        self.assertEqual(m.named_file("Open piece lip4267.pdf in the download folder."),
                         "piece lip4267.pdf")
        self.assertEqual(m.named_file(m.tidy("Open if dot mp3...")), "if.mp3")
        self.assertIsNone(m.named_file("Open YouTube.com."))
        self.assertIsNone(m.refusal("Open pay slip."))
        self.assertIsNone(m.refusal("Open order.pdf"))
        self.assertIsNotNone(m.refusal("Pay the bill."))
        self.assertIsNotNone(m.refusal("Pay slip and send it."))

    def test_open_it_needs_a_file(self):
        self.do("search", "cats")      # any other action forgets the file
        self.calls.clear()
        self.assertIn("Open what", m.open_it())
        self.assertEqual(self.calls, [])
        for s in ("Open it...", "Open that file.", "Please open it."):
            self.assertTrue(m.OPEN_IT.fullmatch(s), s)
        for s in ("Open italy.pdf", "Open iTunes", "Don't open it."):
            self.assertIsNone(m.OPEN_IT.fullmatch(s), s)

    def test_near_miss_file_name(self):
        self.assertEqual(m.tidy("openyarn dot pdf"), "open yarn.pdf")
        self.assertEqual(m.tidy("Reopen it"), "Reopen it")
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            files = [Path(d, "yarn.pdf"), Path(d, "a.txt")]
            for f in files:
                f.touch()
            with mock.patch.object(m, "_nearby", lambda: files):
                self.do("find_files", "yearn.pdf")
                self.do("find_files", "budget.xlsx")
        self.assertEqual(self.opened(), [["-R", str(files[0])]])

    def test_refusals(self):
        for s in ("Delete all my files.", "Send an email to John.", "Empty the trash.",
                  "Buy a laptop.", "Shut down the computer.", "Don't open Safari.",
                  "Never mind.", "Can you please erase my disk?"):
            self.assertIsNotNone(m.refusal(s), s)
        for s in ("Open Safari.", "Search for how to delete a page in Word.",
                  "Find my order receipt.", "Go to YouTube.", "Open text edit."):
            self.assertIsNone(m.refusal(s), s)


if __name__ == "__main__":
    unittest.main()
