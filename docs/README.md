# DMV-Bench project page

Served by GitHub Pages from `main` / `docs/` at https://yyyujintang.github.io/DMV-Bench/.

- `index.html`: the page. Paper numbers (Table 2) live in `assets/site.js`.
- `data/papers.json`: the research tracker. To add a paper, append an entry with
  `title, authors, date (YYYY-MM-DD), venue, url, relation ("uses" | "cites"), tags, what, bench, perspective`
  and bump `updated`. The page sorts by date and builds the tag filter from `tags`.
  Then run `python docs/update_news.py` from the repo root to rebuild the News block in the repo README.
- Readers can propose papers through the "Add a paper" issue form (`.github/ISSUE_TEMPLATE/add-paper.yml`).

Preview locally: `cd docs && python3 -m http.server 8000`, then open http://localhost:8000.
