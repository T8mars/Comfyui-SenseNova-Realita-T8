"""Local fixed-region color trace for a static shot (no re-encoding)."""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import av
import numpy as np


def trace(path, boxes):
    # Each point uses a fixed grid, independent of frame brightness or skin tone.
    with av.open(str(path)) as f:
        stream = f.streams.video[0]
        fps = float(stream.average_rate)
        frames = []
        for frame in f.decode(video=0):
            rgb = frame.to_ndarray(format="rgb24")[::4, ::4]
            row = []
            for x, y, w, h in boxes:
                crop = rgb[y//4:(y+h)//4, x//4:(x+w)//4]
                if not crop.size:
                    raise ValueError("empty region")
                r, g, b = crop.mean((0,1))
                row.append(round(float(b-r), 3))
            frames.append(row)
    return np.array(frames), fps


def report(path, output, regions):
    values, fps = trace(path, list(regions.values()))
    if len(values) < round(fps):
        raise ValueError("Need at least one second of material")
    relative = values - values[:round(fps)].mean(0)
    size = max(1, int(np.abs(relative).max()+2))
    colors = ["#128171","#bb6231","#7350b1","#446fb7"]
    points = []
    for i, series in enumerate(relative.T):
        coords = " ".join(f"{j*900/(len(values)-1):.1f},{131-v*117/size:.1f}" for j,v in enumerate(series))
        points.append(f'<polyline points="{coords}" stroke="{colors[i%4]}" stroke-width="2" fill="none"/>')
    rows = []
    for i in range(int(len(values)/fps)):
        mu = values[round(i*fps):round((i+1)*fps)].mean(0)
        rows.append(f'<tr><td><button data-time="{i}">{i}–{i+1} 秒</button></td>' +
                    "".join(f"<td>{v:.1f}</td>" for v in mu) + "</tr>")
    headers = "".join(f'<th style="color:{colors[i%4]}">{html.escape(n)}</th>'
                      for i,n in enumerate(regions))
    legend = "".join(f'<span style="color:{colors[i%4]}">● {html.escape(n)}</span>'
                     for i,n in enumerate(regions))
    source = html.escape(path.resolve().as_uri(), quote=True)
    doc = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Realita · 色偏检查</title><style>
*{{box-sizing:border-box}}body{{font:15px/1.7 "Microsoft YaHei",sans-serif;color:#182d38;background:#f3f6f6;margin:3% auto;width:min(1120px,94%)}}
section{{background:white;border:1px solid #dce5e5;padding:22px;border-radius:14px;margin:15px 0}}
h1,h2,p{{margin:.3em 0}}h2{{font-size:18px}}small,p{{color:#48636a}}video{{width:100%;background:#102d38;border-radius:10px;display:block}}main{{display:grid;grid-template-columns:1.45fr 1fr;gap:18px}}@media(max-width:800px){{main{{display:block}}}}
table{{border-collapse:collapse;width:100%;text-align:right;font-variant-numeric:tabular-nums}}th,td{{padding:4px;border-bottom:1px solid #ebefef}}td:first-child,th:first-child{{text-align:left}}button{{border:0;color:#0b7069;background:#e9f6f2;border-radius:4px;padding:4px 7px;cursor:pointer}}tr.active{{background:#edf6f5}}span{{margin-right:15px}}svg{{width:100%;overflow:visible}}output{{color:#0d6f62;font-weight:700}}</style>
<h1>Realita · 录音驱动视频色偏检查</h1><p>{len(values)} 帧　·　{fps:g} fps　·　原片本地播放　·　点选表格时间跳转</p>
<main><section><video id="film" controls preload="metadata" src="{source}"></video>
<h2>相对首秒的变化　<output id="stamp">0.00 秒</output></h2>
<div>{legend}</div>
<svg id="plot" viewBox="0 0 900 275"><path d="M0 14H900 M0 131H900 M0 248H900" stroke="#cdd9d9" fill="none"/>
{''.join(points)}<path id="cursor" d="M0 0V259" stroke="#152936" stroke-width="2"/></svg>
<p>中线为首秒均值，上下两条浅线分别对应 +{size} 和 −{size}。曲线越高，蓝色相对红色增加越多。可点击曲线定位。</p>
</section><section><h2>各秒平均蓝减红</h2><table><thead><tr><th>时间</th>{headers}</tr></thead>
<tbody>{''.join(rows)}</tbody></table></section></main>
<section><h2>如何读图</h2><p>使用同一 RGB 解码方式，每 4 像素取样。表格给出 8 位蓝通道减红通道的均值，图中各区域分别减去首秒的均值。只统计完整秒的表格，曲线包含全部帧。</p><p>固定区域不跟随人物移动，表情、遮挡和灯光也能改变读数。这个指标用于检查偏色趋势，不能换算为色温或单独判定成因。区域坐标均为左上角 x、y、宽、高。</p><small>{html.escape(str(regions))}</small></section>
<script>
const film=document.getElementById('film'), plot=document.getElementById('plot'), buttons=[...document.querySelectorAll('button')];
function update(){{
const t=film.currentTime;document.getElementById('stamp').textContent=t.toFixed(2)+' 秒';
document.getElementById('cursor').setAttribute('transform','translate('+Math.min(900,t*900*{fps}/{len(values)-1})+',0)');
buttons.forEach((b,i)=>b.closest('tr').classList.toggle('active',Math.floor(t)===i))}}
film.ontimeupdate=update;film.onseeked=update;buttons.forEach(b=>b.onclick=()=>{{film.currentTime=Number(b.dataset.time)+0.5}});
plot.onclick=e=>{{const rect=plot.getBoundingClientRect();film.currentTime=(e.clientX-rect.left)/rect.width*{len(values)/fps}}};
</script></html>'''
    with output.open("x", encoding="utf-8") as f:
        f.write(doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--regions", required=True, help="JSON object mapping region names to x,y,w,h in pixels")
    args = parser.parse_args()
    report(args.video, args.output, json.loads(args.regions))
