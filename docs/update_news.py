"""Rebuild the News block in the repo README from docs/data/papers.json.

Run from the repo root:  python docs/update_news.py
The block sits between <!-- NEWS:START ... --> and <!-- NEWS:END -->.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "docs" / "data" / "papers.json"
README = ROOT / "README.md"
SHOWN = 5  # items above the "More news" fold
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def fmt(date):
    parts = date.split("-")
    month = MONTHS[int(parts[1]) - 1]
    return f"{month} {int(parts[2])}, {parts[0]}" if len(parts) == 3 else f"{month} {parts[0]}"


def build(d):
    items = []
    for p in d["papers"]:
        uses = p["relation"] == "uses"
        tag = "🟢 **Uses**" if uses else "🟠 **Cites**"
        verb = "uses DMV-Bench" if uses else "cites DMV-Bench"
        head = f": {p['headline']}" if p.get("headline") else ""
        name = p.get("short", p["title"])
        items.append((p["date"], f"- `{fmt(p['date'])}` {tag} · **[{name}]({p['url']})** {verb}{head}"))
    for n in d.get("news", []):
        items.append((n["date"], f"- `{fmt(n['date'])}` 📣 [{n['text'].rstrip('.')}]({n['url']})."))
    items.sort(key=lambda t: t[0], reverse=True)
    lines = [x for _, x in items]
    u = sum(p["relation"] == "uses" for p in d["papers"])
    c = len(d["papers"]) - u
    out = [
        "<!-- NEWS:START (generated from docs/data/papers.json by docs/update_news.py) -->",
        "## News",
        "",
        f"**{u} use · {c} cite** · full list with summaries on the "
        "[project page](https://yyyujintang.github.io/DMV-Bench/#tracker)",
        "",
        *lines[:SHOWN],
    ]
    if lines[SHOWN:]:
        out += ["", "<details>", "<summary>More news</summary>", "", *lines[SHOWN:], "", "</details>"]
    out.append("<!-- NEWS:END -->")
    return "\n".join(out)


def main():
    d = json.loads(DATA.read_text())
    s = README.read_text()
    new, n = re.subn(r"<!-- NEWS:START.*?<!-- NEWS:END -->", lambda _: build(d), s, flags=re.S)
    if n != 1:
        raise SystemExit("README has no NEWS:START / NEWS:END block")
    README.write_text(new)
    print(f"README News updated: {len(d['papers'])} papers")


if __name__ == "__main__":
    main()
