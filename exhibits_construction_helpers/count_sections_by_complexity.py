#!/usr/bin/env python3
"""
Count exhibit sections (exhibition areas) per layout, grouped by layout complexity.

A layout's sections are the distinct values of the `Section` column in its
exhibits.csv, the same definition semantic_validator uses for the category
checks (exhibits_by_section).

Prints two Markdown tables:
  1. Summary per complexity: number of layouts, sections per layout
     (min / mean / median / max) and distinct section names across layouts.
  2. Distribution: how many layouts have N sections, per complexity.

Optional outputs: --latex FILE (both tables as LaTeX tabulars) and
--per-layout-csv FILE (one row per layout, for checking).

Usage (from the repo root):
    python exhibits_construction_helpers/count_sections_by_complexity.py
    python exhibits_construction_helpers/count_sections_by_complexity.py \\
        --latex sections_by_complexity.tex --per-layout-csv sections_per_layout.csv
"""

import argparse
import csv
import statistics
import sys
from collections import Counter
from pathlib import Path

COMPLEXITY_ORDER = ['simple', 'complex']


def read_layout_sections(exhibits_csv):
    """Return (sections: Counter of section -> exhibit count, blank_rows: int)."""
    sections, blank = Counter(), 0
    with open(exhibits_csv, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        if 'Section' not in (reader.fieldnames or []):
            raise ValueError(f"{exhibits_csv} has no 'Section' column")
        for row in reader:
            section = (row.get('Section') or '').strip()
            if section:
                sections[section] += 1
            else:
                blank += 1
    return sections, blank


def collect(floorplan_dir):
    layouts = []
    for complexity_dir in sorted(Path(floorplan_dir).iterdir()):
        if not complexity_dir.is_dir():
            continue
        for layout_dir in sorted(complexity_dir.glob('layout_*')):
            exhibits_csv = layout_dir / 'exhibits.csv'
            if not exhibits_csv.exists():
                print(f"Warning: no exhibits.csv in {layout_dir}", file=sys.stderr)
                continue
            sections, blank = read_layout_sections(exhibits_csv)
            if blank:
                print(f"Warning: {blank} exhibit(s) without a Section in {exhibits_csv} (not counted)",
                      file=sys.stderr)
            layouts.append({
                'complexity': complexity_dir.name,
                'layout': layout_dir.name,
                'num_sections': len(sections),
                'num_exhibits': sum(sections.values()) + blank,
                'sections': sections,
            })
    return layouts


def complexity_order(layouts):
    found = {l['complexity'] for l in layouts}
    return [c for c in COMPLEXITY_ORDER if c in found] + sorted(found - set(COMPLEXITY_ORDER))


def summary_rows(layouts):
    rows = []
    groups = [(c, [l for l in layouts if l['complexity'] == c]) for c in complexity_order(layouts)]
    groups.append(('All', layouts))
    for name, group in groups:
        counts = [l['num_sections'] for l in group]
        distinct = set().union(*(l['sections'].keys() for l in group)) if group else set()
        rows.append([
            name.capitalize() if name != 'All' else 'All',
            len(group),
            min(counts), f"{statistics.mean(counts):.2f}", f"{statistics.median(counts):g}", max(counts),
            len(distinct),
        ])
    return rows


SUMMARY_HEADER = ['Complexity', 'Layouts', 'Min', 'Mean', 'Median', 'Max', 'Distinct sections']


def distribution_rows(layouts):
    order = complexity_order(layouts)
    by_n = Counter((l['num_sections'], l['complexity']) for l in layouts)
    rows = []
    for n in sorted({l['num_sections'] for l in layouts}):
        per = [by_n[(n, c)] for c in order]
        rows.append([n] + per + [sum(per)])
    totals = [sum(1 for l in layouts if l['complexity'] == c) for c in order]
    rows.append(['Total'] + totals + [sum(totals)])
    return rows, ['Sections per layout'] + [c.capitalize() for c in order] + ['All']


def markdown(header, rows):
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '|'.join(['---'] * len(header)) + '|']
    lines += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return '\n'.join(lines)


def latex(header, rows, caption, label):
    cols = 'l' + 'c' * (len(header) - 1)
    lines = [r'\begin{table}[htbp]', r'\centering', rf'\caption{{{caption}}}', rf'\label{{{label}}}',
             rf'\begin{{tabular}}{{{cols}}}', r'\hline',
             ' & '.join(rf'\textbf{{{h}}}' for h in header) + r' \\', r'\hline']
    for i, r in enumerate(rows):
        if i == len(rows) - 1 and str(r[0]) in ('All', 'Total'):
            lines.append(r'\hline')
        lines.append(' & '.join(str(c) for c in r) + r' \\')
    lines += [r'\hline', r'\end{tabular}', r'\end{table}']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(
        description='Count exhibit sections per layout, grouped by layout complexity.',
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument('--floorplan-dir', default='floorplans',
                        help='Base directory for floorplans (default: floorplans)')
    parser.add_argument('--latex', default=None, help='Also write both tables as LaTeX to this file')
    parser.add_argument('--per-layout-csv', default=None, help='Also write one row per layout to this CSV')
    args = parser.parse_args()

    layouts = collect(args.floorplan_dir)
    if not layouts:
        sys.exit(f"ERROR: no layouts with exhibits.csv found under {args.floorplan_dir}")

    s_rows = summary_rows(layouts)
    d_rows, d_header = distribution_rows(layouts)

    print('Exhibit sections per layout, by layout complexity\n')
    print(markdown(SUMMARY_HEADER, s_rows))
    print('\nNumber of layouts with N exhibit sections\n')
    print(markdown(d_header, d_rows))

    if args.latex:
        Path(args.latex).write_text(
            latex(SUMMARY_HEADER, s_rows, 'Exhibit sections per layout by layout complexity',
                  'tab:sections_by_complexity') + '\n\n' +
            latex(d_header, d_rows, 'Number of layouts by number of exhibit sections',
                  'tab:sections_distribution') + '\n', encoding='utf-8')
        print(f"\nLaTeX written to {args.latex}")

    if args.per_layout_csv:
        with open(args.per_layout_csv, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['complexity', 'layout', 'num_sections', 'num_exhibits', 'sections'])
            for l in layouts:
                w.writerow([l['complexity'], l['layout'], l['num_sections'], l['num_exhibits'],
                            '; '.join(f"{s} ({n})" for s, n in sorted(l['sections'].items()))])
        print(f"Per-layout CSV written to {args.per_layout_csv}")


if __name__ == '__main__':
    main()
