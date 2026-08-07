"""Single-file HTML report. No CDN, no build step — opens from disk."""

from __future__ import annotations

import html
import json
from pathlib import Path

CSS = """
:root{--ink:#1a1a18;--mut:#6b6a64;--line:#e2e0d8;--bg:#faf9f5;--acc:#1d9e75;--warn:#993c1d}
*{box-sizing:border-box}
body{font:15px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,sans-serif;
 color:var(--ink);background:var(--bg);margin:0;padding:40px 24px}
main{max-width:960px;margin:0 auto}
h1{font-size:24px;font-weight:600;margin:0 0 4px}h2{font-size:17px;font-weight:600;margin:36px 0 12px}
.sub{color:var(--mut);margin:0 0 28px}
.cards{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:8px}
.card{flex:1;min-width:130px;background:#fff;border:1px solid var(--line);border-radius:10px;padding:14px}
.card b{display:block;font-size:22px;font-weight:600}.card span{color:var(--mut);font-size:12px}
table{width:100%;border-collapse:collapse;background:#fff;border:1px solid var(--line);border-radius:10px;overflow:hidden}
th,td{padding:9px 11px;text-align:left;border-bottom:1px solid var(--line);font-size:13px;vertical-align:top}
th{background:#f3f1ea;font-weight:600;color:var(--mut);font-size:11px;text-transform:uppercase;letter-spacing:.04em}
tr:last-child td{border-bottom:none}
.bar{height:7px;background:var(--line);border-radius:4px;overflow:hidden;min-width:70px}
.bar i{display:block;height:100%;background:var(--acc)}
.tag{display:inline-block;padding:1px 7px;border-radius:20px;background:#f3f1ea;color:var(--mut);font-size:11px;margin-right:4px}
.pos{color:var(--acc)}.neg{color:var(--warn)}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px}
.note{background:#fff;border-left:3px solid var(--warn);padding:10px 14px;margin:10px 0;font-size:13px}
a{color:#185fa5}
"""


def _bar(v: float, mx: float = 4.0) -> str:
    return f'<div class="bar"><i style="width:{100*min(v/mx,1):.0f}%"></i></div>'


def build_report(sel_apps, trace, meta, rubric, balance, disagreement,
                 topk_apps, rejected_n, faultline, out_path) -> Path:
    dk = rubric.direction_keys
    tr = {t["index_id"]: t for t in trace}

    rows = []
    for a in sel_apps:
        t = tr.get(a.id, {})
        dirs = sorted(a.directions.items(), key=lambda kv: -kv[1])[:3]
        why = ("strength" if t.get("novelty_term", 0) > -0.25 else
               f"covers {dirs[0][0]}" if dirs else "coverage")
        rows.append(f"""<tr><td>{t.get('step','')+1 if t else ''}</td>
<td><b>{html.escape(a.name or a.id)}</b><br><span class="mono">{html.escape(a.id)}</span>
{f'<br><span class="tag">{html.escape(a.city)}</span>' if a.city else ''}</td>
<td>{rubric.quality_scalar(a.quality):.2f}</td>
<td>{' '.join(f'<span class="tag">{html.escape(k)} {v:.0f}</span>' for k, v in dirs if v > 0)}</td>
<td class="mono">{t.get('quality_term',0):+.2f} <span class="{'neg' if t.get('novelty_term',0)<-0.25 else 'pos'}">
{t.get('novelty_term',0):+.2f}</span></td>
<td>{why}</td>
<td>{'<br>'.join(f'<a href="{html.escape(x["url"])}">{html.escape(x["url"][:44])}</a>' for x in a.verified_artifacts[:2])}</td></tr>""")

    cov = {k: max((float(a.directions.get(k) or 0) for a in sel_apps), default=0) for k in dk}
    cov_rows = "".join(
        f"<tr><td>{html.escape(rubric.directions[k]['label'])}</td><td>{_bar(v)}</td>"
        f"<td class='mono'>{v:.1f}</td>"
        f"<td>{sum(1 for a in sel_apps if float(a.directions.get(k) or 0)>=3)}</td></tr>"
        for k, v in cov.items())

    bal_rows = "".join(
        f"<tr><td>{html.escape(k.replace('_',' '))}</td><td>{b['before_pct']}%</td>"
        f"<td>{b['after_pct']}%</td><td class=\"{'neg' if b['biased'] else 'pos'}\">{b['delta']:+.1f}</td></tr>"
        for k, b in balance.items())
    biased = [k for k, b in balance.items() if b["biased"]]
    bal_note = (f'<div class="note">Gate looks modality-biased on: '
                f'{", ".join(html.escape(b) for b in biased)}. Applicants whose evidence lives '
                f'there are being removed disproportionately — loosen the Tier 0 thresholds for '
                f'those modalities before trusting the batch.</div>' if biased else "")

    sel_ids = {a.id for a in sel_apps}
    swaps = [a for a in topk_apps if a.id not in sel_ids]
    swap_rows = "".join(
        f"<tr><td>{html.escape(a.name or a.id)}</td><td>{rubric.quality_scalar(a.quality):.2f}</td>"
        f"<td>{' '.join(f'<span class=\"tag\">{html.escape(k)}</span>' for k, v in sorted(a.directions.items(), key=lambda kv:-kv[1])[:2] if v>0)}</td></tr>"
        for a in swaps) or "<tr><td colspan=3>No difference from quality ranking.</td></tr>"

    dis_rows = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{v['override_rate_pct']}%</td><td>{v['mean_abs_delta']}</td></tr>"
        for k, v in disagreement.items()) or "<tr><td colspan=3>No human overrides recorded.</td></tr>"

    doc = f"""<!doctype html><html><head><meta charset="utf-8">
<title>Batch composition report</title><style>{CSS}</style></head><body><main>
<h1>Batch composition report</h1>
<p class="sub">Pool of {meta['n_pool']} scored · {rejected_n} filtered at Tier 0 · {len(sel_apps)} selected</p>
<div class="cards">
<div class="card"><b>{len(sel_apps)}</b><span>selected</span></div>
<div class="card"><b>{meta['n_pool']}</b><span>qualified pool</span></div>
<div class="card"><b>{len(swaps)}</b><span>differ from quality rank</span></div>
<div class="card"><b>{sum(1 for v in cov.values() if v>=3)}/{len(dk)}</b><span>directions covered at 3+</span></div>
<div class="card"><b>{meta['logdet']:.1f}</b><span>log det (batch volume)</span></div>
<div class="card"><b>{meta['shrinkage_alpha']:.2f}</b><span>shrinkage intensity</span></div>
</div>

<h2>Selected batch, in pick order</h2>
<table><tr><th>#</th><th>Applicant</th><th>q</th><th>Top directions</th>
<th>quality + novelty</th><th>Why in</th><th>Evidence</th></tr>{''.join(rows)}</table>

<h2>Direction coverage</h2>
<table><tr><th>Direction</th><th></th><th>Best in batch</th><th>Members at 3+</th></tr>{cov_rows}</table>

<h2>Gate neutrality check — evidence modality</h2>{bal_note}
<p class="sub">Tier 0 assigns no direction scores, so direction bias is structurally
impossible. Modality bias is not: this checks whether the gate quietly favours
applicants whose evidence happens to live on a code host.</p>
<table><tr><th>Modality</th><th>Share before gate</th><th>After gate</th><th>Δ</th></tr>{bal_rows}</table>

<h2>Subgroup faultline</h2>
<p class="sub">A batch can cover every direction and still split into two cliques that
never talk. Cross-cutting variety is what you want; aligned variety is not.</p>
<div class="cards"><div class="card"><b>{faultline['fg']:.2f}</b>
<span>{html.escape(faultline['interpretation'])}</span></div></div>

<h2>Where this disagrees with ranking by quality alone</h2>
<table><tr><th>Would have been taken on quality</th><th>q</th><th>Directions</th></tr>{swap_rows}</table>

<h2>Model vs human disagreement</h2>
<table><tr><th>Rubric item</th><th>Override rate</th><th>Mean |Δ|</th></tr>{dis_rows}</table>
</main></body></html>"""

    p = Path(out_path)
    p.write_text(doc, encoding="utf-8")
    return p


def write_json(obj, path) -> Path:
    p = Path(path)
    p.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    return p
