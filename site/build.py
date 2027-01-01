#!/usr/bin/env python3
"""Zero-dependency static docsite builder for steric.

Compiles canonical repository Markdown in `docs/*.md` (and `data/calibration/README.md`)
into Lattice-themed HTML under `site/dist/docs/`, copies landing page + assets, builds
`search-index.json`, and optionally mounts a Trunk WebGPU build into `site/dist/app/`.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE_DIR = ROOT / "site"
DOCS_DIR = ROOT / "docs"

# Ordered navigation groups: (group_title, [(repo_rel_md_path, slug, nav_title, short_desc)])
NAV_GROUPS = [
    (
        "Core Guides",
        [
            (
                "docs/PHYSICS_AND_UNITS.md",
                "physics-and-units",
                "Physics & Unit Architecture",
                "Reduced scaling, BAOAB Langevin integration, First-Law energy audit & sub-Landauer limits.",
            ),
            (
                "docs/PDK_AND_EDA.md",
                "pdk-and-eda",
                "Mechanical PDKs & EDA",
                "PDK-0 / PDK-1 / PDK-2 rules, Verilog/Yosys/Janus synthesis, 3D P&R, DRC & split-plate STLs.",
            ),
            (
                "docs/REVERSIBLE_COMPUTING_PLAN.md",
                "reversible-computing",
                "Reversible Computing Plan",
                "8-phase SCRL clocking, 2-Tier 3D Mirror uncompute P&R, Pendulum CPUs & resonant flywheels.",
            ),
            (
                "data/calibration/README.md",
                "calibration",
                "MD & Macro Calibration",
                "LAMMPS AIREBO H-diamond(100), eutactic neural Δ-NN & reference FDM PLA incline-plane fits.",
            ),
        ],
    ),
    (
        "Architecture & Roadmaps",
        [
            (
                "docs/M1_SPEC.md",
                "m1-spec",
                "Architecture & M1 Spec",
                "Mechanical SPICE core, 2D steric SDF contacts, clocking schedules & CAD workbench.",
            ),
            (
                "docs/PHASE2_ROADMAP.md",
                "phase2-roadmap",
                "Phase 2 Roadmap",
                "LAMMPS AIREBO anharmonic wall calibration, rotary PDK-1 & flywheel recycling.",
            ),
            (
                "docs/PHASE3_ROADMAP.md",
                "phase3-roadmap",
                "Phase 3 Roadmap",
                "WGSL GPU compute (1M rods), mechanical SRAM, streaming CPUs & Silicon MEMS.",
            ),
            (
                "docs/PHASE4_ROADMAP.md",
                "phase4-roadmap",
                "Phase 4 Roadmap",
                "Autonomous Janus computer, eutactic co-design, PDK-2 GDSII tapeout & tactile authoring.",
            ),
        ],
    ),
]

MD_TO_SLUG = {}
for _, _items in NAV_GROUPS:
    for _rel, _slug, _, _ in _items:
        MD_TO_SLUG[_rel] = _slug
        MD_TO_SLUG[Path(_rel).name] = _slug
        if _rel.startswith("docs/"):
            MD_TO_SLUG[_rel.removeprefix("docs/")] = _slug

ORDERED_PAGES = [item for _, items in NAV_GROUPS for item in items]

BRAND_SVG = """<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <rect x="2.5" y="9.5" width="19" height="5" rx="1.2" stroke="#38C6D4" />
          <rect x="9.5" y="2.5" width="5" height="19" rx="1.2" stroke="#38C6D4" />
          <rect x="9.8" y="9.8" width="4.4" height="4.4" rx="0.8" fill="#38C6D4" stroke="none" />
        </svg>"""


def slugify(text: str) -> str:
    plain = re.sub(r"`([^`]*)`", r"\1", text)
    plain = re.sub(r"\*\*([^*]+)\*\*", r"\1", plain)
    plain = re.sub(r"\*([^*]+)\*", r"\1", plain)
    plain = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", plain)
    plain = re.sub(r"<[^>]+>", "", plain)
    s = re.sub(r"[^a-z0-9]+", "-", plain.lower()).strip("-")
    return s or "section"


def strip_md(text: str) -> str:
    t = re.sub(r"`([^`]*)`", r"\1", text)
    t = re.sub(r"\*\*([^*]+)\*\*", r"\1", t)
    t = re.sub(r"\*([^*]+)\*", r"\1", t)
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)
    t = re.sub(r"\$\$?([^$]+)\$\$?", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()


def rewrite_href(url: str, source_dir_rel: str = "docs") -> str:
    if url.startswith(("http://", "https://", "mailto:", "#")):
        return url
    base, frag = (url.split("#", 1) + [""])[:2]
    clean = base.removeprefix("./").removeprefix("../")
    if clean in MD_TO_SLUG:
        out = f"./{MD_TO_SLUG[clean]}.html"
        return f"{out}#{frag}" if frag else out
    if clean.removeprefix("docs/") in MD_TO_SLUG:
        out = f"./{MD_TO_SLUG[clean.removeprefix('docs/')]}.html"
        return f"{out}#{frag}" if frag else out
    if clean.startswith("assets/"):
        return f"../{clean}"
    if clean.startswith("docs/assets/"):
        return f"../{clean.removeprefix('docs/')}"
    if clean in (
        "CHANGELOG.md",
        "LICENSE-MIT",
        "LICENSE-APACHE",
        "THIRD_PARTY_NOTICES.md",
        "README.md",
    ) or clean.startswith(("examples/", "data/", "crates/", "web/")):
        return f"https://github.com/fenwyk/steric/blob/main/{clean}"
    # Fallback for sibling data files (e.g. CSV/JSON in data/calibration/)
    candidate = (ROOT / source_dir_rel / base).resolve()
    try:
        rel_to_root = candidate.relative_to(ROOT).as_posix()
        if candidate.exists():
            return f"https://github.com/fenwyk/steric/blob/main/{rel_to_root}"
    except ValueError:
        pass
    return url


def render_inline(raw: str, source_dir_rel: str = "docs") -> str:
    tokens: list[str] = []

    def stash(html_str: str) -> str:
        idx = len(tokens)
        tokens.append(html_str)
        return f"\x00T{idx}\x00"

    s = re.sub(
        r"`([^`]+)`",
        lambda m: stash(f"<code>{html.escape(m.group(1))}</code>"),
        raw,
    )
    s = re.sub(
        r"\$\$(.+?)\$\$",
        lambda m: stash(f"\\[{html.escape(m.group(1))}\\]"),
        s,
    )
    s = re.sub(
        r"(?<!\\)\$([^$\n]+?)(?<!\\)\$",
        lambda m: stash(f"\\({html.escape(m.group(1))}\\)"),
        s,
    )

    def repl_img(m: re.Match[str]) -> str:
        alt = html.escape(m.group(1))
        src = html.escape(rewrite_href(m.group(2).strip(), source_dir_rel))
        return stash(f'<img src="{src}" alt="{alt}" loading="lazy" />')

    s = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", repl_img, s)

    def repl_link(m: re.Match[str]) -> str:
        label = render_inline(m.group(1), source_dir_rel)
        href = rewrite_href(m.group(2).strip(), source_dir_rel)
        extra = ' target="_blank" rel="noopener"' if href.startswith(("http://", "https://")) else ""
        return stash(f'<a href="{html.escape(href)}"{extra}>{label}</a>')

    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", repl_link, s)

    s = html.escape(s)
    s = s.replace(r"\|", "|")
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", s)

    for idx in range(len(tokens) - 1, -1, -1):
        s = s.replace(f"\x00T{idx}\x00", tokens[idx])
    return s


def split_table_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in re.split(r"(?<!\\)\|", s)]


def is_table_sep(line: str) -> bool:
    s = line.strip()
    if "|" not in s:
        return False
    cells = split_table_row(s)
    return bool(cells) and all(re.fullmatch(r":?-{2,}:?", c.replace(" ", "")) for c in cells)


def render_markdown(
    md: str, source_dir_rel: str = "docs"
) -> tuple[str, list[tuple[int, str, str]], list[tuple[str, str, str]]]:
    lines = md.splitlines()
    out: list[str] = []
    toc: list[tuple[int, str, str]] = []
    seen_ids: dict[str, int] = {}
    search_chunks: list[tuple[str, str, str]] = []
    cur_heading_id = ""
    cur_heading_title = ""
    cur_text_buf: list[str] = []

    def flush_search() -> None:
        if cur_heading_title and cur_text_buf:
            excerpt = " ".join(cur_text_buf)[:180].strip()
            search_chunks.append((cur_heading_id, cur_heading_title, excerpt))

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped.startswith("```"):
            lang = stripped[3:].strip() or "text"
            code_lines: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            code_html = html.escape("\n".join(code_lines))
            out.append(
                f'<div class="code-block"><div class="code-head"><span>{html.escape(lang)}</span>'
                f'<button type="button" class="copy-btn">Copy</button></div>'
                f'<pre><code class="language-{html.escape(lang)}">{code_html}</code></pre></div>'
            )
            continue

        if stripped == "$$":
            math_lines: list[str] = []
            i += 1
            while i < n and lines[i].strip() != "$$":
                math_lines.append(lines[i])
                i += 1
            i += 1
            body = html.escape("\n".join(math_lines))
            out.append(f'<div class="math-block">\\[\n{body}\n\\]</div>')
            continue

        if re.fullmatch(r"[-*_]{3,}", stripped):
            out.append("<hr />")
            i += 1
            continue

        hm = re.match(r"^(#{1,4})\s+(.*)$", line)
        if hm:
            flush_search()
            cur_text_buf = []
            level = len(hm.group(1))
            raw_title = hm.group(2).strip()
            base_id = slugify(raw_title)
            count = seen_ids.get(base_id, 0)
            seen_ids[base_id] = count + 1
            hid = base_id if count == 0 else f"{base_id}-{count}"
            plain_title = strip_md(raw_title)
            if level in (2, 3):
                toc.append((level, hid, plain_title))
            cur_heading_id = hid
            cur_heading_title = plain_title
            out.append(f'<h{level} id="{hid}">{render_inline(raw_title, source_dir_rel)}</h{level}>')
            i += 1
            continue

        if stripped.startswith(">"):
            bq_lines: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                bq_lines.append(re.sub(r"^>\s?", "", lines[i].strip()))
                i += 1
            inner_html = "<p>" + " ".join(render_inline(l, source_dir_rel) for l in bq_lines if l) + "</p>"
            out.append(f"<blockquote>{inner_html}</blockquote>")
            cur_text_buf.append(strip_md(" ".join(bq_lines)))
            continue

        if "|" in line and i + 1 < n and is_table_sep(lines[i + 1]):
            headers = split_table_row(line)
            aligns_raw = split_table_row(lines[i + 1])
            aligns: list[str] = []
            for a in aligns_raw:
                if a.startswith(":") and a.endswith(":"):
                    aligns.append("center")
                elif a.endswith(":"):
                    aligns.append("right")
                else:
                    aligns.append("left")
            i += 2
            rows: list[list[str]] = []
            while i < n and lines[i].strip() and "|" in lines[i]:
                rows.append(split_table_row(lines[i]))
                i += 1
            thead = "".join(
                f'<th style="text-align:{aligns[c] if c < len(aligns) else "left"}">{render_inline(h, source_dir_rel)}</th>'
                for c, h in enumerate(headers)
            )
            tbody_rows: list[str] = []
            for r in rows:
                tds = "".join(
                    f'<td style="text-align:{aligns[c] if c < len(aligns) else "left"}">{render_inline(cell, source_dir_rel)}</td>'
                    for c, cell in enumerate(r)
                )
                tbody_rows.append(f"<tr>{tds}</tr>")
                cur_text_buf.append(strip_md(" ".join(r)))
            out.append(
                f'<div class="table-wrap tabular"><table><thead><tr>{thead}</tr></thead>'
                f'<tbody>{"".join(tbody_rows)}</tbody></table></div>'
            )
            continue

        if re.match(r"^(\s*)([-*+]|\d+\.)\s+", line):
            ordered = bool(re.match(r"^\s*\d+\.\s+", line))
            tag = "ol" if ordered else "ul"
            items: list[str] = []
            while i < n and lines[i].strip():
                lm = re.match(r"^(\s*)([-*+]|\d+\.)\s+(.*)$", lines[i])
                if lm:
                    items.append(lm.group(3).strip())
                    i += 1
                elif lines[i].startswith(("  ", "\t")) and items:
                    items[-1] += " " + lines[i].strip()
                    i += 1
                else:
                    break
            li_html = "".join(f"<li>{render_inline(it, source_dir_rel)}</li>" for it in items)
            out.append(f"<{tag}>{li_html}</{tag}>")
            cur_text_buf.append(strip_md(" ".join(items)))
            continue

        para_lines: list[str] = [stripped]
        i += 1
        while (
            i < n
            and lines[i].strip()
            and not lines[i].strip().startswith(("#", "```", ">", "$$"))
            and not re.match(r"^(\s*)([-*+]|\d+\.)\s+", lines[i])
            and not re.fullmatch(r"[-*_]{3,}", lines[i].strip())
            and not ("|" in lines[i] and i + 1 < n and is_table_sep(lines[i + 1]))
        ):
            para_lines.append(lines[i].strip())
            i += 1
        para_text = " ".join(para_lines)
        cur_text_buf.append(strip_md(para_text))
        out.append(f"<p>{render_inline(para_text, source_dir_rel)}</p>")

    flush_search()
    return "\n".join(out), toc, search_chunks


def render_doc_page(
    slug: str,
    title: str,
    desc: str,
    body_html: str,
    toc: list[tuple[int, str, str]],
    prev_page: tuple[str, str, str, str] | None,
    next_page: tuple[str, str, str, str] | None,
) -> str:
    sidebar_parts: list[str] = []
    for group_title, items in NAV_GROUPS:
        links = "".join(
            f'<a class="sidebar-link{" active" if s == slug else ""}" href="./{s}.html">{html.escape(t)}</a>'
            for (_, s, t, _) in items
        )
        sidebar_parts.append(
            f'<div class="sidebar-group"><div class="sidebar-group-title">{html.escape(group_title)}</div>{links}</div>'
        )
    sidebar_html = "\n".join(sidebar_parts)

    toc_items = "".join(
        f'<li><a class="toc-h{lvl}" href="#{hid}">{html.escape(htitle)}</a></li>'
        for (lvl, hid, htitle) in toc
    )

    pager_html = ""
    if prev_page or next_page:
        prev_card = (
            f'<a class="pager-card prev" href="./{prev_page[1]}.html">'
            f'<span class="pager-label">← Previous</span>'
            f'<span class="pager-title">{html.escape(prev_page[2])}</span></a>'
            if prev_page
            else "<div></div>"
        )
        next_card = (
            f'<a class="pager-card next" href="./{next_page[1]}.html">'
            f'<span class="pager-label">Next →</span>'
            f'<span class="pager-title">{html.escape(next_page[2])}</span></a>'
            if next_page
            else "<div></div>"
        )
        pager_html = f'<nav class="doc-pager" aria-label="Pagination">{prev_card}{next_card}</nav>'

    def nav_active(target: str) -> str:
        return ' class="active"' if slug == target else ""

    return f"""<!DOCTYPE html>
<html lang="en" data-theme="dark" data-base="../">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(title)} — steric Docs</title>
  <meta name="description" content="{html.escape(desc)}" />
  <link rel="icon" type="image/svg+xml" href="../favicon.svg" />
  <link rel="stylesheet" href="../style.css" />
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" crossorigin="anonymous" />
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js" crossorigin="anonymous"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js" crossorigin="anonymous"
    onload="renderMathInElement(document.body, {{delimiters:[{{left:'\\\\[',right:'\\\\]',display:true}},{{left:'\\\\(',right:'\\\\)',display:false}}],throwOnError:false}});"></script>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <button type="button" class="icon-btn mobile-menu-btn" id="mobile-menu-btn" aria-label="Toggle navigation">Menu</button>
      <a class="brand" href="../">
        {BRAND_SVG}
        <span>steric</span>
      </a>
      <nav class="nav-links" aria-label="Primary">
        <a href="./physics-and-units.html"{nav_active("physics-and-units")}>Physics</a>
        <a href="./pdk-and-eda.html"{nav_active("pdk-and-eda")}>PDKs &amp; EDA</a>
        <a href="./reversible-computing.html"{nav_active("reversible-computing")}>Reversible CPUs</a>
        <a href="./calibration.html"{nav_active("calibration")}>Calibration</a>
        <a href="./phase4-roadmap.html"{nav_active("phase4-roadmap")}>Roadmap</a>
      </nav>
      <div class="topbar-spacer"></div>
      <div class="topbar-actions">
        <button type="button" class="icon-btn" id="search-open-btn" aria-label="Search documentation">
          <span>Search</span><kbd>⌘K</kbd>
        </button>
        <button type="button" class="icon-btn" id="theme-toggle-btn">Light</button>
        <a class="icon-btn" href="https://github.com/fenwyk/steric" target="_blank" rel="noopener">GitHub</a>
        <a class="btn btn-primary btn-sm" href="../app/">Launch WebGPU App →</a>
      </div>
    </div>
  </header>

  <div class="docs-shell">
    <aside class="docs-sidebar" id="docs-sidebar" aria-label="Documentation navigation">
      {sidebar_html}
    </aside>
    <main class="docs-main">
      <article class="prose">
        {body_html}
      </article>
      {pager_html}
    </main>
    <aside class="docs-toc" aria-label="On this page">
      <div class="toc-title">On This Page</div>
      <ul class="toc-list">
        {toc_items}
      </ul>
    </aside>
  </div>

  <div class="search-backdrop" id="search-backdrop" role="dialog" aria-modal="true" aria-label="Search documentation">
    <div class="search-modal">
      <div class="search-input-row">
        <input type="search" id="search-input" placeholder="Search Mechanical SPICE, Janus, PDK-2 MEMS, STL, Landauer…" autocomplete="off" />
        <kbd>Esc</kbd>
      </div>
      <div class="search-results" id="search-results"></div>
    </div>
  </div>

  <script src="../site.js"></script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the steric static landing & docs site.")
    parser.add_argument("--out", type=Path, default=SITE_DIR / "dist", help="Output directory")
    parser.add_argument("--web-dist", type=Path, default=None, help="Optional Trunk web/dist directory to copy into <out>/app/")
    args = parser.parse_args()

    out_dir: Path = args.out.resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "docs").mkdir(parents=True, exist_ok=True)

    for fname in ("index.html", "gift.html", "style.css", "site.js", "favicon.svg"):
        shutil.copy2(SITE_DIR / fname, out_dir / fname)

    assets_src = DOCS_DIR / "assets"
    if assets_src.exists():
        shutil.copytree(assets_src, out_dir / "assets")

    search_index: list[dict[str, str]] = []
    for idx, (rel_path, slug, title, desc) in enumerate(ORDERED_PAGES):
        md_path = ROOT / rel_path
        if not md_path.exists():
            raise FileNotFoundError(f"Missing doc source: {md_path}")
        source_dir_rel = Path(rel_path).parent.as_posix()
        body_html, toc, chunks = render_markdown(md_path.read_text(encoding="utf-8"), source_dir_rel)
        prev_page = ORDERED_PAGES[idx - 1] if idx > 0 else None
        next_page = ORDERED_PAGES[idx + 1] if idx + 1 < len(ORDERED_PAGES) else None
        page_html = render_doc_page(slug, title, desc, body_html, toc, prev_page, next_page)
        (out_dir / "docs" / f"{slug}.html").write_text(page_html, encoding="utf-8")

        search_index.append(
            {
                "title": title,
                "section": "Guide",
                "href": f"docs/{slug}.html",
                "excerpt": desc,
            }
        )
        for hid, htitle, excerpt in chunks:
            if htitle.lower() == title.lower():
                continue
            search_index.append(
                {
                    "title": htitle,
                    "section": title,
                    "href": f"docs/{slug}.html#{hid}",
                    "excerpt": excerpt,
                }
            )

    (out_dir / "docs" / "index.html").write_text(
        '<!DOCTYPE html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=./physics-and-units.html"><a href="./physics-and-units.html">Physics &amp; Units Docs</a>',
        encoding="utf-8",
    )

    (out_dir / "search-index.json").write_text(
        json.dumps(search_index, ensure_ascii=False), encoding="utf-8"
    )

    app_out = out_dir / "app"
    if args.web_dist and args.web_dist.exists():
        shutil.copytree(args.web_dist, app_out)
    else:
        app_out.mkdir(parents=True, exist_ok=True)
        (app_out / "index.html").write_text(
            '<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>steric WebGPU Workbench</title>'
            '<body style="background:#0B0F14;color:#E6EDF3;font-family:system-ui;padding:48px;max-width:620px;margin:auto;">'
            '<h1>WebGPU Workbench (Local Build Required)</h1>'
            '<p>Run <code>(cd web &amp;&amp; trunk build --release --public-url ./)</code> and re-run '
            '<code>python3 site/build.py --web-dist web/dist</code> to bundle the WASM app into <code>/app/</code>.</p>'
            '<p><a href="../" style="color:#38C6D4;">← Back to Overview</a></p></body></html>',
            encoding="utf-8",
        )

    (out_dir / ".nojekyll").write_text("", encoding="utf-8")
    print(f"Built steric docsite ({len(ORDERED_PAGES)} docs, {len(search_index)} search entries) -> {out_dir}")


if __name__ == "__main__":
    main()
