#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict, deque
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"
GRAPH_DIR = BASE_DIR.parent / "graph"
CRATES_CSV = DATA_DIR / "crates.csv"
DEPENDENCIES_CSV = DATA_DIR / "dependencies.csv"
DOWNLOADS_CSV = DATA_DIR / "crate_downloads.csv"
VERSIONS_CSV = DATA_DIR / "versions.csv"
OUT_HTML = GRAPH_DIR / "dependency_graph_weight_illustration.html"
OUT_PNG = GRAPH_DIR / "dependency_graph_weight_illustration.png"
OUT_EPS = GRAPH_DIR / "dependency_graph_weight_illustration.eps"

FOCAL_CRATE = "serde"
MAX_HOPS = 4
MAX_DISPLAY_NODES = 52
MAX_EDGES_PER_NODE = 6
W, H = 1900, 1250


def raise_csv_limit():
    n = sys.maxsize
    while n:
        try:
            csv.field_size_limit(n)
            return
        except OverflowError:
            n //= 10
    raise RuntimeError("Unable to raise csv.field_size_limit")


def human(v):
    if v >= 1_000_000_000:
        return f"{v / 1_000_000_000:.1f}B"
    if v >= 1_000_000:
        return f"{v / 1_000_000:.1f}M"
    if v >= 1_000:
        return f"{v / 1_000:.1f}K"
    return f"{v:.0f}"


def short(s, n):
    return s if len(s) <= n else s[: n - 1] + "."


def load_names():
    id_to_name, name_to_id = {}, {}
    with CRATES_CSV.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        for r in csv.DictReader(f):
            try:
                cid = int(r["id"])
            except Exception:
                continue
            name = (r.get("name") or "").strip()
            if name:
                id_to_name[cid] = name
                name_to_id.setdefault(name.lower(), cid)
    return id_to_name, name_to_id


def load_downloads():
    out = defaultdict(int)
    with DOWNLOADS_CSV.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        for r in csv.DictReader(f):
            try:
                out[int(r["crate_id"])] = int(float(r["downloads"] or 0))
            except Exception:
                pass
    return dict(out)


def load_version_to_crate():
    out = {}
    with VERSIONS_CSV.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        for r in csv.DictReader(f):
            try:
                out[int(r["id"])] = int(r["crate_id"])
            except Exception:
                pass
    return out


def load_edges():
    # dependency graph logic reused from the dump schema:
    # dependent = versions.crate_id, dependency = dependencies.crate_id.
    v2c = load_version_to_crate()
    deps, rdeps = defaultdict(set), defaultdict(set)
    with DEPENDENCIES_CSV.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        for r in csv.DictReader(f):
            try:
                dependent = v2c.get(int(r["version_id"]))
                dependency = int(r["crate_id"])
            except Exception:
                continue
            if dependent is None or dependent == dependency:
                continue
            deps[dependent].add(dependency)
            rdeps[dependency].add(dependent)
    return deps, rdeps


def neighbourhood(focal, deps, rdeps, downloads):
    hop = {focal: 0}
    chosen = {focal}
    q = deque([focal])
    links = set()
    while q and len(chosen) < MAX_DISPLAY_NODES:
        node = q.popleft()
        depth = hop[node]
        if depth >= MAX_HOPS:
            continue
        ns = sorted(
            deps.get(node, set()) | rdeps.get(node, set()),
            key=lambda c: downloads.get(c, 0),
            reverse=True,
        )[:MAX_EDGES_PER_NODE]
        for n in ns:
            hop[n] = min(hop.get(n, 99), depth + 1)
            if n not in chosen and len(chosen) < MAX_DISPLAY_NODES:
                chosen.add(n)
                q.append(n)
            if n in chosen:
                if n in deps.get(node, set()):
                    links.add((node, n))
                if n in rdeps.get(node, set()):
                    links.add((n, node))
    for s in list(chosen):
        for t in deps.get(s, set()):
            if t in chosen:
                links.add((s, t))
    return {n: hop.get(n, MAX_HOPS) for n in chosen}, links


def radius(downloads, max_downloads):
    # Log-log area encoding: circle area is proportional to log10(log10(downloads + 10) + 1).
    max_value = math.log10(math.log10(max_downloads + 10) + 1) if max_downloads else 1
    value = math.log10(math.log10(max(downloads, 0) + 10) + 1)
    return 28 + math.sqrt(value / max_value) * 54 if max_value else 34


def layer_x(depth):
    return 185 + depth * 390


def layout(hop, downloads):
    pos = {}
    for depth in range(MAX_HOPS + 1):
        nodes = sorted([n for n, h in hop.items() if h == depth], key=lambda n: downloads.get(n, 0), reverse=True)
        if not nodes:
            continue
        x = layer_x(depth)
        if depth == 0:
            pos[nodes[0]] = (x, H / 2)
            continue
        usable = H - 230
        step = usable / max(1, len(nodes) - 1)
        y0 = (H - usable) / 2
        for i, n in enumerate(nodes):
            y = H / 2 if len(nodes) == 1 else y0 + i * step
            if depth % 2:
                y += 28 * math.sin(i * 1.7)
            else:
                y += 24 * math.cos(i * 1.4)
            pos[n] = (x, y)
    return pos


def grey_for_depth(depth):
    if depth == 0:
        return "#111111", "#000000", "code"
    if depth >= MAX_HOPS:
        return "#F7F7F7", "#BBBBBB", "distant"
    shades = {1: "#6F6F6F", 2: "#9A9A9A", 3: "#C8C8C8"}
    strokes = {1: "#4B4B4B", 2: "#707070", 3: "#969696"}
    return shades.get(depth, "#DADADA"), strokes.get(depth, "#A0A0A0"), "outsider"


def payload():
    raise_csv_limit()
    names, name_to_id = load_names()
    downloads = load_downloads()
    deps, rdeps = load_edges()
    focal = name_to_id.get(FOCAL_CRATE)
    if focal is None:
        raise RuntimeError(f"Central crate not found: {FOCAL_CRATE}")
    hop, links = neighbourhood(focal, deps, rdeps, downloads)
    pos = layout(hop, downloads)
    maxd = max(downloads.get(n, 0) for n in hop)
    nodes = []
    for n, d in sorted(hop.items(), key=lambda x: (x[1], -downloads.get(x[0], 0))):
        name = names.get(n, str(n))
        dl = downloads.get(n, 0)
        fill, stroke, typ = grey_for_depth(d)
        x, y = pos[n]
        nodes.append({
            "id": str(n),
            "name": name,
            "label": short(name, 15),
            "downloadLabel": human(dl),
            "downloads": dl,
            "depth": d,
            "type": typ,
            "fill": fill,
            "stroke": stroke,
            "radius": radius(dl, maxd),
            "x": x,
            "y": y,
            "showDownload": True,
        })
    ids = {n["id"] for n in nodes}
    return {
        "width": W,
        "height": H,
        "layers": [{"depth": d, "x": layer_x(d)} for d in range(MAX_HOPS + 1)],
        "nodes": nodes,
        "links": [{"source": str(s), "target": str(t)} for s, t in sorted(links) if str(s) in ids and str(t) in ids],
        "focalCrate": {"name": names.get(focal, str(focal)), "downloads": downloads.get(focal, 0)},
    }


def html_doc(data):
    j = json.dumps(data, ensure_ascii=False)
    return rf'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Dependency Graph Layout</title><style>
body{{margin:0;background:#f4f5f7;font-family:Arial,Helvetica,sans-serif}}.toolbar{{display:flex;gap:10px;padding:12px 16px;background:white;border-bottom:1px solid #d0d7de;position:sticky;top:0;z-index:5}}button{{border:1px solid #8c959f;background:white;border-radius:6px;padding:7px 11px;cursor:pointer}}.stage{{width:min(100vw,1900px);margin:0 auto;padding:14px}}svg{{width:100%;height:auto;background:white;border:1px solid #d0d7de}}.node{{cursor:move}}.node text{{pointer-events:none;text-anchor:middle;dominant-baseline:middle}}.name{{font-size:15px;font-weight:700}}.download{{font-size:10px;fill:#222;pointer-events:none}}.codeDownload{{fill:white}}.layer{{stroke:#DFDFDF;stroke-width:1.4;stroke-dasharray:8 8}}.edge{{stroke:#555;stroke-width:1.65;stroke-opacity:.68;marker-end:url(#arrow)}}.edge.distant{{stroke:#A8A8A8;stroke-width:1.25;stroke-opacity:.56}}
</style></head><body><div class="toolbar"><button id="png">Save current layout as PNG</button><button id="eps">Save current layout as EPS</button><button id="reset">Reset layout</button></div><div class="stage"><svg id="g" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg"><defs><marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="8" markerHeight="8" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#555"/></marker></defs><rect width="{W}" height="{H}" fill="white"/><g id="layers"></g><g id="edges"></g><g id="nodes"></g></svg></div><script>
const data={j},svg=document.getElementById('g'),L=document.getElementById('layers'),E=document.getElementById('edges'),N=document.getElementById('nodes'),byId=new Map(data.nodes.map(n=>[n.id,n])),orig=new Map(data.nodes.map(n=>[n.id,{{x:n.x,y:n.y}}]));
function ep(s,t){{let dx=t.x-s.x,dy=t.y-s.y,l=Math.hypot(dx,dy)||1;return{{x1:s.x+dx/l*(s.radius+3),y1:s.y+dy/l*(s.radius+3),x2:t.x-dx/l*(t.radius+9),y2:t.y-dy/l*(t.radius+9)}}}}
function render(){{L.innerHTML='';for(const layer of data.layers.slice(1)){{let ln=document.createElementNS('http://www.w3.org/2000/svg','line');ln.setAttribute('x1',layer.x);ln.setAttribute('x2',layer.x);ln.setAttribute('y1',70);ln.setAttribute('y2',data.height-70);ln.setAttribute('class','layer');L.appendChild(ln)}}E.innerHTML='';for(const e of data.links){{let s=byId.get(e.source),t=byId.get(e.target);if(!s||!t)continue;let p=ep(s,t),line=document.createElementNS('http://www.w3.org/2000/svg','line');line.setAttribute('x1',p.x1);line.setAttribute('y1',p.y1);line.setAttribute('x2',p.x2);line.setAttribute('y2',p.y2);line.setAttribute('class',Math.max(s.depth,t.depth)>=4?'edge distant':'edge');E.appendChild(line)}}N.innerHTML='';for(const n of data.nodes){{let g=document.createElementNS('http://www.w3.org/2000/svg','g');g.setAttribute('class','node');g.dataset.id=n.id;g.setAttribute('transform',`translate(${{n.x}},${{n.y}})`);let c=document.createElementNS('http://www.w3.org/2000/svg','circle');c.setAttribute('r',n.radius);c.setAttribute('fill',n.fill);c.setAttribute('stroke',n.stroke);c.setAttribute('stroke-width',n.type==='code'?2.4:1.35);g.appendChild(c);let nm=document.createElementNS('http://www.w3.org/2000/svg','text');nm.textContent=n.label;nm.setAttribute('y',-6);nm.setAttribute('class','name');nm.setAttribute('fill',n.type==='code'?'white':'#111');g.appendChild(nm);let dl=document.createElementNS('http://www.w3.org/2000/svg','text');dl.textContent=n.downloadLabel;dl.setAttribute('y',13);dl.setAttribute('class',n.type==='code'?'download codeDownload':'download');g.appendChild(dl);g.addEventListener('pointerdown',down);N.appendChild(g)}}}}
let active=null,off={{x:0,y:0}};function pt(ev){{let p=svg.createSVGPoint();p.x=ev.clientX;p.y=ev.clientY;return p.matrixTransform(svg.getScreenCTM().inverse())}}function down(ev){{active=byId.get(ev.currentTarget.dataset.id);let p=pt(ev);off={{x:active.x-p.x,y:active.y-p.y}};ev.currentTarget.setPointerCapture(ev.pointerId);svg.addEventListener('pointermove',move);svg.addEventListener('pointerup',up,{{once:true}})}}function move(ev){{if(!active)return;let p=pt(ev);active.x=Math.max(active.radius,Math.min(data.width-active.radius,p.x+off.x));active.y=Math.max(active.radius,Math.min(data.height-active.radius,p.y+off.y));render()}}function up(){{svg.removeEventListener('pointermove',move);active=null}}
function svgText(){{let c=svg.cloneNode(true);c.setAttribute('xmlns','http://www.w3.org/2000/svg');c.setAttribute('width',data.width);c.setAttribute('height',data.height);return new XMLSerializer().serializeToString(c)}}function blob(name,type,txt){{let b=new Blob([txt],{{type}}),u=URL.createObjectURL(b),a=document.createElement('a');a.href=u;a.download=name;document.body.appendChild(a);a.click();a.remove();URL.revokeObjectURL(u)}}
function savePng(){{let img=new Image(),u=URL.createObjectURL(new Blob([svgText()],{{type:'image/svg+xml'}}));img.onload=()=>{{let scale=2,can=document.createElement('canvas');can.width=data.width*scale;can.height=data.height*scale;let ctx=can.getContext('2d');ctx.fillStyle='white';ctx.fillRect(0,0,can.width,can.height);ctx.scale(scale,scale);ctx.drawImage(img,0,0);URL.revokeObjectURL(u);can.toBlob(b=>{{let uu=URL.createObjectURL(b),a=document.createElement('a');a.href=uu;a.download='dependency_graph_weight_illustration_current.png';document.body.appendChild(a);a.click();a.remove();URL.revokeObjectURL(uu)}})}};img.src=u}}
function esc(s){{return String(s).replace(/\\/g,'\\\\').replace(/\(/g,'\\(').replace(/\)/g,'\\)')}}function rgb(h){{h=h.replace('#','');return[parseInt(h.slice(0,2),16)/255,parseInt(h.slice(2,4),16)/255,parseInt(h.slice(4,6),16)/255]}}function epsLine(s,t){{let p=ep(s,t),x1=p.x1,y1=data.height-p.y1,x2=p.x2,y2=data.height-p.y2,a=Math.atan2(y2-y1,x2-x1),sz=10,h1=x2+sz*Math.cos(a+2.58),k1=y2+sz*Math.sin(a+2.58),h2=x2+sz*Math.cos(a-2.58),k2=y2+sz*Math.sin(a-2.58),g=Math.max(s.depth,t.depth)>=4?.66:.32,w=Math.max(s.depth,t.depth)>=4?1.25:1.65;return`${{g}} setgray ${{w}} setlinewidth\nnewpath ${{x1.toFixed(2)}} ${{y1.toFixed(2)}} moveto ${{x2.toFixed(2)}} ${{y2.toFixed(2)}} lineto stroke\nnewpath ${{x2.toFixed(2)}} ${{y2.toFixed(2)}} moveto ${{h1.toFixed(2)}} ${{k1.toFixed(2)}} lineto ${{h2.toFixed(2)}} ${{k2.toFixed(2)}} lineto closepath fill\n`}}function epsNode(n){{let [r,g,b]=rgb(n.fill),[sr,sg,sb]=rgb(n.stroke),y=data.height-n.y,out=`${{r}} ${{g}} ${{b}} setrgbcolor\nnewpath ${{n.x.toFixed(2)}} ${{y.toFixed(2)}} ${{n.radius.toFixed(2)}} 0 360 arc closepath fill\n${{sr}} ${{sg}} ${{sb}} setrgbcolor 1.1 setlinewidth\nnewpath ${{n.x.toFixed(2)}} ${{y.toFixed(2)}} ${{n.radius.toFixed(2)}} 0 360 arc closepath stroke\n`;let tc=n.type==='code'?[1,1,1]:[0,0,0];out+=`${{tc[0]}} ${{tc[1]}} ${{tc[2]}} setrgbcolor /Helvetica-Bold findfont 13 scalefont setfont\n${{n.x.toFixed(2)}} ${{(y+3).toFixed(2)}} moveto (${{esc(n.label)}}) dup stringwidth pop -2 div 0 rmoveto show\n${{tc[0]}} ${{tc[1]}} ${{tc[2]}} setrgbcolor /Helvetica findfont 9 scalefont setfont\n${{n.x.toFixed(2)}} ${{(y-15).toFixed(2)}} moveto (${{esc(n.downloadLabel)}}) dup stringwidth pop -2 div 0 rmoveto show\n`;return out}}function saveEps(){{let eps=`%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 ${{data.width}} ${{data.height}}\n%%EndComments\n1 setgray newpath 0 0 moveto ${{data.width}} 0 lineto ${{data.width}} ${{data.height}} lineto 0 ${{data.height}} lineto closepath fill\n`;for(const e of data.links){{let s=byId.get(e.source),t=byId.get(e.target);if(s&&t)eps+=epsLine(s,t)}}for(const n of data.nodes)eps+=epsNode(n);eps+='showpage\n%%EOF\n';blob('dependency_graph_weight_illustration_current.eps','application/postscript',eps)}}
document.getElementById('png').onclick=savePng;document.getElementById('eps').onclick=saveEps;document.getElementById('reset').onclick=()=>{{for(const n of data.nodes){{let o=orig.get(n.id);n.x=o.x;n.y=o.y}}render()}};render();
</script></body></html>'''


def save_static(data):
    fig, ax = plt.subplots(figsize=(15.2, 10.0))
    ax.set_xlim(0, data["width"])
    ax.set_ylim(data["height"], 0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")
    by_id = {node["id"]: node for node in data["nodes"]}

    for layer in data.get("layers", [])[1:]:
        ax.plot([layer["x"], layer["x"]], [70, data["height"] - 70], color="#DFDFDF", linewidth=1.4, linestyle=(0, (8, 8)), zorder=0)

    def endpoint(source, target):
        dx = target["x"] - source["x"]
        dy = target["y"] - source["y"]
        length = math.hypot(dx, dy) or 1.0
        return (
            source["x"] + dx / length * (source["radius"] + 3),
            source["y"] + dy / length * (source["radius"] + 3),
            target["x"] - dx / length * (target["radius"] + 9),
            target["y"] - dy / length * (target["radius"] + 9),
        )

    for link in data["links"]:
        source = by_id.get(link["source"])
        target = by_id.get(link["target"])
        if not source or not target:
            continue
        x1, y1, x2, y2 = endpoint(source, target)
        distant = max(source["depth"], target["depth"]) >= MAX_HOPS
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={
                "arrowstyle": "-|>",
                "color": "#A8A8A8" if distant else "#555555",
                "lw": 1.25 if distant else 1.65,
                "alpha": 0.56 if distant else 0.68,
                "mutation_scale": 10,
            },
            zorder=1,
        )

    for node in data["nodes"]:
        circle = mpatches.Circle((node["x"], node["y"]), node["radius"], facecolor=node["fill"], edgecolor=node["stroke"], linewidth=2.4 if node["type"] == "code" else 1.35, zorder=3)
        ax.add_patch(circle)
        text_color = "white" if node["type"] == "code" else "#111111"
        ax.text(node["x"], node["y"] - 7, node["label"], ha="center", va="center", color=text_color, fontsize=9.0, fontweight="bold", zorder=4)
        ax.text(node["x"], node["y"] + 13, node["downloadLabel"], ha="center", va="center", color=text_color, fontsize=6.8, zorder=4)

    fig.savefig(OUT_PNG, dpi=600, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT_EPS, format="eps", dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def main():
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    data = payload()
    OUT_HTML.write_text(html_doc(data), encoding="utf-8")
    save_static(data)
    print(f"Central crate: {data['focalCrate']['name']} ({data['focalCrate']['downloads']:,} downloads)")
    print(f"Displayed nodes: {len(data['nodes']):,}")
    print(f"Displayed edges: {len(data['links']):,}")
    print(f"Saved: {OUT_HTML}")
    print(f"Saved: {OUT_PNG}")
    print(f"Saved: {OUT_EPS}")


if __name__ == "__main__":
    main()
