"""Local integration console. Run with python -m patrol_vn.console --help.

Loopback only by default. The optional image root should contain evidence only.
The standalone process tracks externally executed rechecks. In-process use can
bind EventStore(mission=...) to the navigation controller for live feedback.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
from dataclasses import asdict, is_dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from numbers import Integral, Real
from pathlib import Path
from time import monotonic
from urllib.parse import parse_qs, unquote, urlsplit

from .contracts import MALL_CATEGORIES, RIVER_CATEGORIES, RIVER_STEPS, RecheckResult
from .event_store import (Conflict, EventStore, _canonical_image_ref, event_from_dict, event_to_dict,
                          request_from_dict)


def _json_value(value):
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value)
    raise TypeError("not serializable")


class ConsoleHandler(BaseHTTPRequestHandler):
    @property
    def store(self):
        return self.server.store

    def _send(self, code, data, mime="application/json; charset=utf-8"):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False, default=_json_value, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'unsafe-inline'; "
                         "style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(data)

    def _evidence(self, ref):
        root = self.server.image_root
        if root is None:
            raise KeyError("image root disabled")
        try:
            path = Path(_canonical_image_ref(ref, root))
        except ValueError as exc:
            raise KeyError("invalid image reference") from exc
        if root not in path.parents or path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
            raise KeyError("invalid image reference")
        if not path.is_file():
            raise KeyError("missing image")
        self._send(200, path.read_bytes(), mimetypes.guess_type(path.name)[0])

    def _get(self, path, query):
        if not path:
            return self._send(200, DASHBOARD.encode(), "text/html; charset=utf-8")
        if path == ["api", "evidence"]:
            return self._evidence(query["ref"][0])
        if path == ["api", "mission", "status"]:
            return self._send(200, self.store.feedback())
        if path == ["api", "events"]:
            with self.store._io_lock:
                data = dict(events=[event_to_dict(e) for e in self.store.events()],
                            stats={k: self.store.stats(synthetic=v) for k, v in
                                   (("synthetic", True), ("real", False))},
                            categories={"mall": MALL_CATEGORIES, "river": RIVER_CATEGORIES},
                            river_steps=RIVER_STEPS)
            return self._send(200, data)
        if path[:2] == ["api", "events"] and len(path) == 4:
            return self._send(200, event_to_dict(self.store.get(*path[2:])))
        if path[:2] == ["api", "rechecks"] and len(path) == 3:
            return self._send(200, self.store.recheck(path[2]))
        raise KeyError("route")

    def _post(self, path, body):
        clock = getattr(self.server, "clock", None)
        # Use one time base for dispatch and evidence. Embedded controllers
        # may run on a simulated clock.
        if clock is None and self.store._external:
            clock = monotonic
        if path == ["api", "system", "recover-persistence"]:
            return {"recovered": self.store.clear_persistence_fault(clock=clock)}
        if path == ["api", "events"]:
            event = self.store.add(event_from_dict(body), clock=clock)
        elif path[:2] == ["api", "events"] and len(path) == 5 and path[4] in ("review", "steps"):
            scene, key = path[2:4]
            e = self.store.get(scene, key)
            if body.get("synthetic", e.synthetic) is not e.synthetic:
                raise Conflict("wrong source")
            if path[4] == "review":
                event = self.store.review(scene, key, body["decision"], category=body.get("category"),
                                          time_s=body.get("time_s"), assigned_to=body.get("assigned_to"),
                                          clock=clock)
            elif scene == "river":
                event = self.store.river_step(key, body["action"], body["time_s"], clock=clock)
            else:
                raise ValueError("not a river event")
        elif path == ["api", "rechecks"]:
            req = request_from_dict(body)
            with self.store._io_lock:
                self.store.request_recheck(req, clock=clock)
                return self.store.recheck(req.request_id)
        elif path[:2] == ["api", "rechecks"] and len(path) == 4 and path[3] == "result":
            try:
                self.store.recheck(path[2])
            except KeyError:
                # Distinguish an unknown resource from a missing JSON field.
                raise KeyError(("recheck", path[2])) from None
            if body["request_id"] != path[2]:
                raise Conflict("request_id mismatch")
            if "synthetic" not in body:
                raise ValueError("missing synthetic flag")
            event = self.store.finish_recheck(RecheckResult(**body), clock=clock,
                                              image_root=getattr(self.server, "image_root", None))
        else:
            raise KeyError("route")
        return event_to_dict(event)

    def _handle(self, post=False):
        url = urlsplit(self.path)
        path = [unquote(p) for p in url.path.strip("/").split("/") if p]
        try:
            if not post:
                return self._get(path, parse_qs(url.query))
            if self.headers.get_content_type() != "application/json":
                return self._send(415, {"error": "application/json required"})
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 2**20:
                return self._send(413, {"error": "invalid body length"})
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("JSON object required")
            self._send(200, self._post(path, body))
        except Conflict as exc:
            self._send(409, {"error": str(exc)})
        except KeyError as exc:
            self._send(404 if not post or isinstance(exc.args[0], tuple) or exc.args[0] == "route"
                       else 400, {"error": f"missing {exc}"})
        except (TypeError, ValueError, AttributeError, OverflowError, RecursionError) as exc:
            self._send(400, {"error": str(exc)})
        except OSError:
            self._send(500, {"error": "storage unavailable"})

    def do_GET(self):
        self._handle()

    def do_POST(self):
        self._handle(post=True)


def make_server(store, host="127.0.0.1", port=8080, *, image_root=None, bind_and_activate=True,
                clock=None):
    if clock is not None and not callable(clock):
        raise ValueError("invalid server clock")
    server = ThreadingHTTPServer((host, port), ConsoleHandler, bind_and_activate=bind_and_activate)
    server.store = store
    server.clock = clock if clock is not None else store._clock
    server.image_root = Path(image_root).resolve() if image_root is not None else store.image_root
    return server


DASHBOARD = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Omega 巡检台</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6f7;color:#183343;font:15px/1.6 system-ui,sans-serif}
header{background:#122f42;color:white}nav,main{max-width:1180px;margin:auto;padding:18px 4vw}
nav,.row{display:flex;align-items:center;flex-wrap:wrap;gap:10px}nav b{font-size:20px;letter-spacing:1px;margin-right:auto}
button,select,input{font:inherit;border:1px solid #ced9dc;border-radius:7px;padding:7px 12px;background:white;color:inherit;cursor:pointer}
input{min-width:0;width:11em;cursor:text}
button:hover,button.active{border-color:#008875;background:#e0f4ef;color:#096254}button.primary{background:#057365;color:#fff}
select{color:#173743}article,aside,#stats>div{background:white;border:1px solid #dce4e7;border-radius:12px;padding:18px}
#stats,.grid,.photos{display:grid;gap:14px}#stats{grid-template-columns:repeat(4,1fr);margin:18px 0}
#stats b{display:block;font:600 26px system-ui}small,figcaption,#task{color:#56707f;overflow-wrap:anywhere}
.grid{grid-template-columns:30% minmax(0,1fr);align-items:start}aside{padding:10px;max-height:72vh;overflow:auto}
aside button{display:block;text-align:left;width:100%;margin:4px 0;border-color:transparent;overflow-wrap:anywhere}
aside small{display:block}h2,h3,p,figure{margin:0 0 12px}h3{font-size:16px;margin-top:20px}
.photos{grid-template-columns:repeat(auto-fit,minmax(min(100%,220px),1fr))}
img{width:100%;max-height:270px;background:#edf3f4;object-fit:contain;border-radius:9px}
article{overflow-wrap:anywhere}#alert{color:#ae3827}#alert:empty{display:none}hr{border:0;border-top:1px solid #dce4e7;margin:20px 0}
@media(max-width:720px){.grid{grid-template-columns:1fr}aside{max-height:220px}#stats{grid-template-columns:1fr 1fr}}
</style>
<header><nav><b>OMEGA　巡检台</b><select id="source" aria-label="数据来源"><option value="synthetic">合成演练</option>
<option value="real">实测记录</option></select><button id="refresh" style="color:#173743">刷新</button></nav></header>
<main><div id="task"></div><div id="stats"></div><p id="alert" role="alert"></p>
<div class="grid"><aside id="list"></aside><article id="detail"></article></div></main>
<script>
const $=id=>document.getElementById(id), enc=encodeURIComponent;
let data,selected;
function add(parent,tag,text,cls){
 const node=document.createElement(tag); if(text!=null)node.textContent=text;
 if(cls)node.className=cls;parent.append(node);return node;
}
async function api(path,body){
 const r=await fetch('/api/'+path,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{});
 const x=await r.json();if(!r.ok)throw Error(x.error);return x;
}
function action(row,label,path,payload,cls){
 const button=add(row,'button',label,cls);
 button.onclick=async()=>{button.disabled=true;try{await api(path,payload());await refresh()}
 catch(e){$('alert').textContent=e.message;button.disabled=false}};
}
function photo(row,label,ref){
 const f=add(row,'figure');const im=add(f,'img');im.alt=label;im.src='/api/evidence?ref='+enc(ref);
 im.onerror=()=>im.hidden=true;add(f,'figcaption',label+' · '+ref);
}
function render(){
 const source=$('source').value,s=data.stats[source],stats=$('stats'),list=$('list'),d=$('detail');
 stats.replaceChildren();list.replaceChildren();d.replaceChildren();
 for(const [label,v] of [['派单',s.orders_created],['退回整改',s.returned_checks],['销项',s.orders_closed],
 ['销项率',s.closure_rate==null?'—':(100*s.closure_rate).toFixed(1)+'%']]){
 const tile=add(stats,'div');add(tile,'small',label);add(tile,'b',v)}
 const rows=data.events.filter(e=>e.synthetic===(source==='synthetic')).reverse();
 if(!rows.length){add(list,'small','暂无事件');add(d,'p','等待巡检上报图像与观察位。');return}
 const key=e=>JSON.stringify([e.location.scene,e.id]);
 const e=rows.find(x=>key(x)===selected)||rows[0];selected=key(e);
 for(const x of rows){
 const b=add(list,'button',x.category,key(x)===selected?'active':'');
 add(b,'small',(x.location.scene==='mall'?'商圈':'滨江')+' / '+x.id+' · '+(x.work_order?.status||x.review?.decision||'待复核'));
 b.onclick=()=>{selected=key(x);render()}}
 const scene=e.location.scene, path='events/'+scene+'/'+enc(e.id),wo=e.work_order;
 add(d,'small',e.location.waypoint+'　/　'+e.id+'　/　'+e.time_s+' s');
 add(d,'h2',(e.urgent?'紧急 · ':'')+e.category);
 add(d,'p',[e.sub_category,e.loc_status==='verified'?'已定位':'待核查',e.review_reason,
 e.target_xy_m?.map(v=>v.toFixed(2)).join(', ')].filter(Boolean).join(' · '));
 if(e.urgent||e.category==='落水')add(d,'p','立即通知救援 · '+(e.river_segment||e.location.waypoint)+
 (e.bearing_rad==null?'':' · 方位 '+e.bearing_rad.toFixed(2)+' rad')+' · 禁止向水边靠近');
 const photos=add(d,'div',null,'photos');photo(photos,'首次证据',e.image);
 for(const ref of e.evidence_refs)if(ref!==e.image)photo(photos,'关联图像',ref);
 for(const a of wo?.attempts||[])photo(photos,'第 '+a.attempt_no+' 次复查 · '+a.outcome,a.image_ref);
 add(d,'hr');
 const time=add(d,'input');time.type='number';time.step='any';time.min=Math.max(e.time_s,e.steps.at(-1)?.time_s||0);
 time.value=time.min;time.setAttribute('aria-label','任务时间（秒）');
 if(!e.review||(scene==='river'&&e.steps.length<data.river_steps.length))add(d,'small',' 操作时间（任务秒）');
 else time.hidden=true;
 function stamp(){
 if(!time.value||!time.checkValidity())throw Error('请填写有效的任务时间');
 return {time_s:time.valueAsNumber,synthetic:e.synthetic};
 }
 if(!e.review){
 add(d,'h3','人工复核');const row=add(d,'div',null,'row');
 action(row,'确认',path+'/review',()=>({decision:'确认',...stamp()}),'primary');
 const sel=add(row,'select');for(const c of data.categories[scene])if(c!==e.category)add(sel,'option',c);
 action(row,'改判',path+'/review',()=>({decision:'改判',category:sel.value,...stamp()}));
 action(row,'误报',path+'/review',()=>({decision:'误报',...stamp()}));
 }else add(d,'p',e.review.decision+' · 原类别 '+e.review.original_category);
 if(scene==='river'&&e.review?.decision!=='误报'){
 add(d,'h3','滨江处置');add(d,'p',e.steps.map(x=>x.action).join(' → '));
 const next=data.river_steps[e.steps.length];
 if(next)action(d,'记录'+next,path+'/steps',()=>({action:next,...stamp()}));
 }
 if(wo){
 add(d,'h3',wo.id+' · '+wo.assigned_to+' · '+wo.status);
 if(!['销项','复查中'].includes(wo.status)&&!e.urgent&&e.category!=='落水'&&e.recheck_pose&&
 e.loc_status==='verified'&&e.review.original_category!=='落水'&&
 (scene!=='river'||e.steps.length===data.river_steps.length)){
 const id=crypto.randomUUID();
 action(d,'发起指定复巡','rechecks',()=>({request_id:id,event_id:e.id,scene,synthetic:e.synthetic,
 attempt_no:wo.attempts.length+1,recheck_pose:e.recheck_pose,target_xy_m:e.target_xy_m,
 expected_category:e.category,map_epoch:e.map_epoch,
 original_category:e.review.decision==='改判'?e.review.original_category:null}),'primary');
 }}
}
async function statusLine(){
 const f=await api('mission/status');
 $('task').textContent=[f.synthetic?'合成任务':'实测任务',f.mission_mode,f.motion_state,
 '已完成 '+f.completed_occurrences.length,'剩余 '+f.remaining_occurrences.length,
 '复巡 '+(f.active_recheck_id||'—'),'排队 '+f.queued_recheck_ids.length,
 f.safety_latched?'安全锁定 '+f.active_inhibits.join(' / '):'',f.blockage_reason].filter(Boolean).join('　·　');
}
async function refresh(){
 try{data=await api('events');render();await statusLine();$('alert').textContent=''}
 catch(e){$('alert').textContent=e.message}
}
$('source').onchange=refresh;$('refresh').onclick=refresh;refresh();
setInterval(()=>statusLine().catch(e=>$('task').textContent=e.message),3000);
</script></html>"""


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--store", default="build/patrol/events.json")
    cli.add_argument("--image-root", type=Path)
    cli.add_argument("--port", type=int, default=8080)
    args = cli.parse_args()
    store = EventStore(args.store, clock=monotonic)
    with make_server(store, port=args.port, image_root=args.image_root, clock=monotonic) as server:
        print(f"Omega console  http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
