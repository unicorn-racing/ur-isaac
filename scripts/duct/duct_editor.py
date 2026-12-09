"""Duct track editor in the browser: drag the ducts over the room's floor plan, save, and the sim uses the new layout.

    python scripts/duct/duct_editor.py --layout i104_alu_v1 [--port 8765] [--host 0.0.0.0]
    -> open http://<this machine>:8765 (Mac, laptop: same lab network)

Shows the world of the layout (room_i104: walls, pillars, furniture from sim-assets room_i104/*.json; scale bar,
1 m grid) and the layout's ducts as the sim will build them (centripetal Catmull-Rom through the control points,
true duct width), the car's centre line (dashed) and the start pose.

Mouse: drag a point; click on a duct to add a point there; double-click a point (or select + Delete) to remove it;
drag empty space to pan, wheel to zoom. Buttons: new duct (click points, Enter / double-click to finish), closed
on/off, delete duct, diameter, undo (Ctrl+Z), save (Ctrl+S: writes the track.json; the old one is kept as
<name>.track.json.bak-<time>). Red rings = a duct closer than 3 cm to a wall/pillar/furniture box or to another duct;
the lane width (narrowest gap between different ducts along the centre line) is shown at the top.

Stdlib only (http.server). The layout's yaml is not changed; the start is the centre line's first point.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from unicorn_sim import paths  # noqa: E402
from unicorn_sim.worlds.duct.layout import find_layout  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--layout", required=True)
ap.add_argument("--port", type=int, default=8765)
ap.add_argument("--host", default="0.0.0.0")
args = ap.parse_args()


def world_info(hall: str) -> dict:
    d = os.path.join(paths.assets_root(), hall)
    spec_p, obj_p = os.path.join(d, f"{hall}_spec.json"), os.path.join(d, f"{hall}_objects.json")
    out = {"polygon": [], "pillars": [], "objects": [], "openings": []}
    if os.path.isfile(spec_p):
        s = json.load(open(spec_p))
        out["polygon"] = s.get("polygon", [])
        out["pillars"] = [p["box"] for p in s.get("pillars", [])]
        out["walls"] = s.get("walls", [])
        out["openings"] = s.get("openings", [])
    if os.path.isfile(obj_p):
        for o in json.load(open(obj_p)).get("objects", []):
            out["objects"].append({"name": o["name"], "kind": o["kind"], "center": o["center"], "size": o["size"][:2],
                                   "yaw_deg": o.get("yaw_deg", 0.0), "radius": o.get("radius")})
    return out


yaml_path = find_layout(args.layout)
import yaml  # noqa: E402

Y = yaml.safe_load(open(yaml_path))
track_path = Y["track"] if os.path.isabs(Y["track"]) else os.path.join(os.path.dirname(yaml_path), Y["track"])
WORLD = world_info(Y["hall"])


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        b = body.encode() if isinstance(body, str) else body
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(b)

    def log_message(self, fmt, *a):
        pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self._send(200, PAGE, "text/html; charset=utf-8")
        if self.path == "/api/state":
            return self._send(200, json.dumps({"layout": Y.get("name", args.layout), "hall": Y["hall"], "world": WORLD,
                                               "track": json.load(open(track_path)),
                                               "transform": Y.get("transform", {})}))
        self._send(404, "{}")

    def do_POST(self):
        if self.path != "/api/save":
            return self._send(404, "{}")
        n = int(self.headers.get("Content-Length", 0))
        try:
            track = json.loads(self.rfile.read(n))
            assert isinstance(track.get("runs"), list)
        except Exception as e:  # noqa: BLE001
            return self._send(400, json.dumps({"error": str(e)}))
        bak = f"{track_path}.bak-{time.strftime('%Y%m%d-%H%M%S')}"
        shutil.copyfile(track_path, bak)
        with open(track_path, "w") as f:
            json.dump(track, f, indent=1)
        print(f"[duct_editor] saved {track_path} (backup {os.path.basename(bak)})", flush=True)
        self._send(200, json.dumps({"saved": track_path, "backup": bak}))


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>duct editor</title>
<style>
body{margin:0;font:14px sans-serif;display:flex;height:100vh;overflow:hidden}
#side{flex:0 0 270px;padding:10px;background:#f4f4f6;overflow:auto;border-right:1px solid #ccc}
#side button{margin:2px 0;width:100%;padding:6px}
#wrap{flex:1;position:relative;min-width:0}
#c{position:absolute;inset:0;width:100%;height:100%;cursor:crosshair}
.run{padding:4px;margin:2px 0;border:1px solid #ccc;cursor:pointer;background:#fff}
.run.sel{border-color:#d33;background:#fee}
#stat{font-size:12px;color:#333;white-space:pre-wrap}
</style></head><body>
<div id="side">
<b id="title">duct editor</b>
<div id="runs"></div>
<button id="new">새 덕트 그리기 (점 클릭, Enter로 끝)</button>
<button id="closed">닫힘(고리) 켜기/끄기</button>
<button id="del">선택한 덕트 지우기</button>
<label>지름 [m] <input id="dia" type="number" step="0.01" style="width:70px"></label><br>
<label><input id="showc" type="checkbox" checked> 차 중심선 보기/편집</label><br>
<button id="undo">되돌리기 (Ctrl+Z)</button>
<button id="save" style="font-weight:bold">저장 (Ctrl+S)</button>
<div id="stat"></div>
<p style="font-size:12px;color:#555">점 끌기: 이동 · 덕트 위 클릭: 점 추가 · 점 더블클릭/Delete: 점 삭제 · 빈 곳 끌기: 화면 이동 · 휠: 확대</p>
</div>
<div id="wrap"><canvas id="c"></canvas></div>
<script>
let S=null, W=null, sel=0, drag=null, pan=null, hist=[], drawing=null, scale=40, ox=0, oy=0, selPt=-1;
const cv=document.getElementById('c'), cx=cv.getContext('2d');
function tx(p){return [ox+p[0]*scale, oy-p[1]*scale]}
function inv(x,y){return [(x-ox)/scale,(oy-y)/scale]}
function spline(c,closed,step){ // centripetal Catmull-Rom, same as layout.spline
  const n=c.length; if(n<3) return c.slice();
  let P, segs; const sub=(a,b)=>[a[0]-b[0],a[1]-b[1]];
  if(closed){P=[c[n-1],...c,c[0],c[1]];segs=n}else{P=[[2*c[0][0]-c[1][0],2*c[0][1]-c[1][1]],...c,[2*c[n-1][0]-c[n-2][0],2*c[n-1][1]-c[n-2][1]]];segs=n-1}
  const out=[], L=v=>Math.max(Math.hypot(v[0],v[1]),1e-6);
  const lerp=(a,b,ta,tb,t)=>[(tb-t)/(tb-ta)*a[0]+(t-ta)/(tb-ta)*b[0],(tb-t)/(tb-ta)*a[1]+(t-ta)/(tb-ta)*b[1]];
  for(let i=0;i<segs;i++){const p0=P[i],p1=P[i+1],p2=P[i+2],p3=P[i+3];
    const t0=0,t1=t0+Math.sqrt(L(sub(p1,p0))),t2=t1+Math.sqrt(L(sub(p2,p1))),t3=t2+Math.sqrt(L(sub(p3,p2)));
    const m=Math.max(2,Math.ceil(L(sub(p2,p1))/(step||0.05)));
    for(let k=0;k<m;k++){const t=t1+(t2-t1)*k/m;
      const a1=lerp(p0,p1,t0,t1,t),a2=lerp(p1,p2,t1,t2,t),a3=lerp(p2,p3,t2,t3,t);
      const b1=lerp(a1,a2,t0,t2,t),b2=lerp(a2,a3,t1,t3,t); out.push(lerp(b1,b2,t1,t2,t));}}
  if(!closed) out.push(c[n-1]); return out;}
function items(){const r=S.runs.map((r,i)=>({kind:'run',i,obj:r,closed:!!r.closed}));
  if(document.getElementById('showc').checked && S.centerline_control) r.push({kind:'cl',i:-1,obj:{control:S.centerline_control,name:'centerline'},closed:true}); return r}
function ctrl(it){return it.obj.control}
function snap(){hist.push(JSON.stringify(S)); if(hist.length>100) hist.shift()}
function boxes(){ // obstacles as polygons (room frame)
  const b=[]; for(const p of W.pillars) b.push([[p[0],p[2]],[p[1],p[2]],[p[1],p[3]],[p[0],p[3]]]);
  for(const o of W.objects){ if(o.radius){const q=[];for(let k=0;k<16;k++){const a=k/16*2*Math.PI;q.push([o.center[0]+o.radius*Math.cos(a),o.center[1]+o.radius*Math.sin(a)])}b.push(q);continue}
    const a=o.yaw_deg*Math.PI/180,c=Math.cos(a),s=Math.sin(a),hx=o.size[0]/2,hy=o.size[1]/2;
    b.push([[-hx,-hy],[hx,-hy],[hx,hy],[-hx,hy]].map(([u,v])=>[o.center[0]+c*u-s*v,o.center[1]+s*u+c*v]))} return b}
function segDist(p,a,b){const dx=b[0]-a[0],dy=b[1]-a[1],l=dx*dx+dy*dy;let t=l>0?((p[0]-a[0])*dx+(p[1]-a[1])*dy)/l:0;t=Math.max(0,Math.min(1,t));return Math.hypot(p[0]-a[0]-t*dx,p[1]-a[1]-t*dy)}
function polyDist(p,q,closed){let d=1e9;for(let i=0;i<q.length-(closed?0:1);i++)d=Math.min(d,segDist(p,q[i],q[(i+1)%q.length]));return d}
function inside(p,q){let c=false;for(let i=0,j=q.length-1;i<q.length;j=i++){if((q[i][1]>p[1])!=(q[j][1]>p[1])&&p[0]<(q[j][0]-q[i][0])*(p[1]-q[i][1])/(q[j][1]-q[i][1])+q[i][0])c=!c}return c}
function draw(){cv.width=cv.clientWidth;cv.height=cv.clientHeight;cx.fillStyle='#fff';cx.fillRect(0,0,cv.width,cv.height);
  cx.strokeStyle='#eee';cx.lineWidth=1;const [x0,y1]=inv(0,0),[x1,y0]=inv(cv.width,cv.height);
  for(let x=Math.floor(x0);x<=x1;x++){const a=tx([x,0])[0];cx.beginPath();cx.moveTo(a,0);cx.lineTo(a,cv.height);cx.stroke()}
  for(let y=Math.floor(y0);y<=y1;y++){const a=tx([0,y])[1];cx.beginPath();cx.moveTo(0,a);cx.lineTo(cv.width,a);cx.stroke()}
  if(W.polygon.length){cx.fillStyle='#f0efe8';cx.strokeStyle='#222';cx.lineWidth=3;cx.beginPath();W.polygon.forEach((p,i)=>{const q=tx(p);i?cx.lineTo(...q):cx.moveTo(...q)});cx.closePath();cx.fill();cx.stroke()}
  cx.fillStyle='#bbb';cx.strokeStyle='#888';cx.lineWidth=1;
  for(const q of boxes()){cx.beginPath();q.forEach((p,i)=>{const r=tx(p);i?cx.lineTo(...r):cx.moveTo(...r)});cx.closePath();cx.fill();cx.stroke()}
  cx.fillStyle='#666';cx.font='10px sans-serif';for(const o of W.objects){if(o.kind!=='clutter'){const r=tx(o.center);cx.fillText(o.name,r[0]-20,r[1])}}
  const D=S.duct.diameter, bx=boxes(), dense=items().map(it=>spline(ctrl(it),it.closed,0.05));
  const all=items(); let warn=[];
  all.forEach((it,k)=>{const pts=dense[k]; if(it.kind==='cl'){cx.setLineDash([8,6]);cx.strokeStyle='#36c';cx.lineWidth=2}
    else{cx.setLineDash([]);cx.strokeStyle=(k===sel)?'#c88':'#9aa3ad';cx.lineWidth=Math.max(2,D*scale);cx.lineCap='round';cx.lineJoin='round'}
    cx.beginPath();pts.forEach((p,i)=>{const q=tx(p);i?cx.lineTo(...q):cx.moveTo(...q)});if(it.closed)cx.closePath();cx.stroke();cx.setLineDash([]);
    if(it.kind==='run'){ for(let i=0;i<pts.length;i+=4){const p=pts[i];let bad=false;
        if(W.polygon.length && (!inside(p,W.polygon)||polyDist(p,W.polygon,true)<D/2+0.03)) bad=true;
        for(const q of bx){if(inside(p,q)||polyDist(p,q,true)<D/2+0.03){bad=true;break}}
        dense.forEach((o,j)=>{if(j!==k&&all[j].kind==='run'&&polyDist(p,o,all[j].closed)<D+0.03)bad=true});
        if(bad)warn.push(p)}}
    ctrl(it).forEach((p,i)=>{const q=tx(p);cx.fillStyle=(k===sel&&i===selPt)?'#d00':(it.kind==='cl'?'#36c':'#333');cx.beginPath();cx.arc(q[0],q[1],5,0,7);cx.fill()})});
  cx.strokeStyle='#e00';cx.lineWidth=2;for(const p of warn){const q=tx(p);cx.beginPath();cx.arc(q[0],q[1],7,0,7);cx.stroke()}
  if(S.centerline_control&&S.centerline_control.length>1){const c=spline(S.centerline_control,true),p=c[0],q=c[3]||c[1],h=Math.atan2(q[1]-p[1],q[0]-p[0]);
    const r=tx(p);cx.save();cx.translate(r[0],r[1]);cx.rotate(-h);cx.fillStyle='#1a7f37';cx.fillRect(-0.25*scale,-0.15*scale,0.5*scale,0.3*scale);cx.fillStyle='#fff';cx.fillRect(0.12*scale,-0.05*scale,0.1*scale,0.1*scale);cx.restore()}
  // lane width along the centre line
  let lane='';if(S.centerline_control){const c=spline(S.centerline_control,true,0.2);let mn=1e9,at=null;
    for(const p of c){const ds=dense.filter((_,j)=>all[j].kind==='run').map((o,j)=>polyDist(p,o,S.runs[j].closed));ds.sort((a,b)=>a-b);
      if(ds.length>=2){const w=ds[0]+ds[1]-D;if(w<mn){mn=w;at=p}}}
    if(at){lane=`좁은 곳 차로 폭 ${mn.toFixed(2)} m (${at[0].toFixed(1)}, ${at[1].toFixed(1)})`;const q=tx(at);cx.strokeStyle='#f80';cx.lineWidth=3;cx.beginPath();cx.arc(q[0],q[1],10,0,7);cx.stroke()}}
  cx.fillStyle='#000';cx.fillRect(20,cv.height-30,scale,4);cx.fillText('1 m',20,cv.height-36);
  const lens=S.runs.map((r,k)=>{const p=dense[k];let L=0;for(let i=1;i<p.length;i++)L+=Math.hypot(p[i][0]-p[i-1][0],p[i][1]-p[i-1][1]);return `${r.name}: ${L.toFixed(1)} m`});
  document.getElementById('stat').textContent=`${lens.join('\n')}\n${lane}\n경고 ${warn.length}곳 (빨간 고리)${drawing?'\n그리는 중: 점 클릭, Enter로 끝':''}`;
  renderRuns()}
function renderRuns(){const el=document.getElementById('runs');el.innerHTML='';S.runs.forEach((r,i)=>{const d=document.createElement('div');d.className='run'+(i===sel?' sel':'');
  d.textContent=`${r.name} (${r.control.length}점${r.closed?', 고리':''})`;d.onclick=()=>{sel=i;selPt=-1;draw()};el.appendChild(d)});document.getElementById('dia').value=S.duct.diameter}
function hit(m){const it=items();for(let k=it.length-1;k>=0;k--){const c=ctrl(it[k]);for(let i=0;i<c.length;i++){const q=tx(c[i]);if(Math.hypot(q[0]-m[0],q[1]-m[1])<8)return [k,i]}}return null}
function hitCurve(m){const p=inv(...m);const it=items();let best=null;it.forEach((t,k)=>{const c=ctrl(t);const n=c.length;
  for(let i=0;i<n-(t.closed?0:1);i++){const d=segDist(p,c[i],c[(i+1)%n]);if(d*scale<10&&(!best||d<best[2]))best=[k,i+1,d]}});return best}
cv.onmousedown=e=>{const m=[e.offsetX,e.offsetY];
  if(drawing){drawing.control.push(inv(...m));draw();return}
  const h=hit(m);if(h){snap();sel=h[0];selPt=h[1];drag=h;draw();return}
  const c=hitCurve(m);if(c){snap();ctrl(items()[c[0]]).splice(c[1],0,inv(...m));sel=c[0];selPt=c[1];drag=[c[0],c[1]];draw();return}
  pan=[m[0]-ox,m[1]-oy]};
cv.onmousemove=e=>{const m=[e.offsetX,e.offsetY];if(drag){const p=inv(...m);ctrl(items()[drag[0]])[drag[1]]=[+p[0].toFixed(3),+p[1].toFixed(3)];draw()}else if(pan){ox=m[0]-pan[0];oy=m[1]-pan[1];draw()}};
cv.onmouseup=()=>{drag=null;pan=null};
cv.ondblclick=e=>{if(drawing){finishDraw();return}const h=hit([e.offsetX,e.offsetY]);if(h){const c=ctrl(items()[h[0]]);if(c.length>2){snap();c.splice(h[1],1);selPt=-1;draw()}}};
cv.onwheel=e=>{e.preventDefault();const f=e.deltaY<0?1.15:1/1.15,m=[e.offsetX,e.offsetY],p=inv(...m);scale*=f;ox=m[0]-p[0]*scale;oy=m[1]+p[1]*scale;draw()};
function finishDraw(){if(drawing.control.length>=2){snap();S.runs.push(drawing);sel=S.runs.length-1}drawing=null;draw()}
document.onkeydown=e=>{if(e.target.tagName==='INPUT')return;
  if(e.key==='Enter'&&drawing)finishDraw();
  if((e.key==='Delete'||e.key==='Backspace')&&selPt>=0){const it=items()[sel];if(it&&ctrl(it).length>2){snap();ctrl(it).splice(selPt,1);selPt=-1;draw()}}
  if(e.ctrlKey&&e.key==='z'){if(hist.length){S=JSON.parse(hist.pop());draw()}e.preventDefault()}
  if(e.ctrlKey&&e.key==='s'){save();e.preventDefault()}};
document.getElementById('new').onclick=()=>{drawing={name:'duct'+(S.runs.length+1),closed:false,control:[]};draw()};
document.getElementById('closed').onclick=()=>{const r=S.runs[sel];if(r){snap();r.closed=!r.closed;draw()}};
document.getElementById('del').onclick=()=>{if(S.runs[sel]&&confirm(S.runs[sel].name+' 지울까요?')){snap();S.runs.splice(sel,1);sel=0;draw()}};
document.getElementById('dia').onchange=e=>{snap();S.duct.diameter=+e.target.value;draw()};
document.getElementById('showc').onchange=draw;
document.getElementById('undo').onclick=()=>{if(hist.length){S=JSON.parse(hist.pop());draw()}};
async function save(){if(S.centerline_control)S.centerline=spline(S.centerline_control,true,0.05).map(p=>[+p[0].toFixed(4),+p[1].toFixed(4)]);
  const r=await fetch('/api/save',{method:'POST',body:JSON.stringify(S)});const j=await r.json();
  alert(r.ok?'저장했습니다: '+j.saved:'저장 실패: '+j.error)}
document.getElementById('save').onclick=save;
fetch('/api/state').then(r=>r.json()).then(j=>{S=j.track;W=j.world;document.getElementById('title').textContent=j.layout+' ('+j.hall+')';
  for(const r of S.runs) if(!r.control){r.control=r.points.filter((_,i)=>i%10===0);delete r.points}
  const xs=[],ys=[];S.runs.forEach(r=>r.control.forEach(p=>{xs.push(p[0]);ys.push(p[1])}));xs.push(Math.min(...xs)-2,Math.max(...xs)+2);ys.push(Math.min(...ys)-2,Math.max(...ys)+2);
  const cw=cv.clientWidth,ch=cv.clientHeight;scale=Math.min(cw/(Math.max(...xs)-Math.min(...xs)+1),ch/(Math.max(...ys)-Math.min(...ys)+1));
  ox=cw/2-scale*(Math.max(...xs)+Math.min(...xs))/2;oy=ch/2+scale*(Math.max(...ys)+Math.min(...ys))/2;draw()});
window.onresize=draw;
</script></body></html>"""

if __name__ == "__main__":
    srv = ThreadingHTTPServer((args.host, args.port), H)
    print(f"[duct_editor] {yaml_path}\n  open http://<this machine>:{args.port}  (Ctrl+C to stop)", flush=True)
    srv.serve_forever()
