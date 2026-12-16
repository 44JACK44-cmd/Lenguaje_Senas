"""M14 live training dashboard (stdlib only, no external dependencies).

GET  /                     dashboard page (polls APIs every 2s)
GET  /api/runs             all run states (runs/<exp>/state.json)
GET  /api/run/<exp>        state + history.jsonl rows for one run
GET  /api/inventory        results/inventory.json (if built)
POST /api/train/start      {dataset,arch,profile} -> launches trainer subprocess (whitelist-validated, no shell)
POST /api/train/pause      {exp} -> writes runs/<exp>/PAUSE (trainer pauses between epochs)
POST /api/train/resume     {exp} -> removes PAUSE
POST /api/train/stop       {exp} -> writes runs/<exp>/STOP (trainer exits gracefully, best checkpoint kept)
The dashboard never modifies datasets or historical results; controls act only
on flag files inside M14/runs/<exp>/.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

M14 = Path(__file__).resolve().parents[1]
RUNS = M14 / "runs"
TRAINER = M14 / "training" / "train_isolated_m14.py"
ALLOWED = {
    "dataset": {"dgi", "aprendo", "asl_alpha"},
    "arch": {"mlp", "tcn", "bilstm", "cnn"},
    "profile": {"fast", "standard", "extended"},
}

PAGE = """<!doctype html><html lang="es"><head><meta charset="utf-8"><title>M14 Monitor de Entrenamiento</title>
<style>body{font-family:system-ui;margin:1.2rem;max-width:1100px}canvas{border:1px solid #ccc;background:#fff;width:100%;height:180px}.card{border:1px solid #ddd;padding:.7rem;margin:.6rem 0}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:3px 7px}button{margin:2px}</style></head>
<body><h1>M14 · Monitorización de entrenamiento en tiempo real</h1>
<div class="card"><b>Nuevo entrenamiento</b>
<label>Dataset <select id="ds"><option>dgi</option><option>aprendo</option><option>asl_alpha</option></select></label>
<label>Arquitectura <select id="arch"><option>tcn</option><option>bilstm</option><option>mlp</option><option>cnn</option></select></label>
<label>Perfil <select id="prof"><option>fast</option><option selected>standard</option><option>extended</option></select></label>
<button id="start">Iniciar</button><span id="startmsg"></span>
<div><button id="pause">Pausar</button><button id="resume">Reanudar</button><button id="stop">Detener</button>
<span id="ctlmsg"></span></div></div>
<div class="card"><b>Ejecuciones</b> <select id="run"></select> <span id="summary"></span>
<table><tr><th>Run</th><th>Estado</th><th>Época</th><th>Val F1</th><th>Mejor</th><th>ETA</th><th>Dispositivo</th></tr><tbody id="runs"></tbody></table></div>
<div class="card"><b>Train / Validation loss</b><canvas id="cLoss" width="1000" height="180"></canvas>
<b>Validation Accuracy / Macro-F1</b><canvas id="cMet" width="1000" height="180"></canvas>
<b>Learning rate</b><canvas id="cLr" width="1000" height="120"></canvas>
<div id="detail"></div></div>
<div class="card"><b>Inventario de datasets</b><pre id="inv">cargando…</pre></div>
<script>
let cur=null;
function draw(id,series){const c=document.getElementById(id),x=c.getContext('2d');x.clearRect(0,0,c.width,c.height);
 const vals=series.flatMap(s=>s[1]);if(!vals.length)return;let mn=Math.min(...vals),mx=Math.max(...vals);if(mx===mn)mx=mn+1e-9;
 x.strokeStyle='#ddd';for(let i=0;i<4;i++){const y=8+i*(c.height-16)/3;x.beginPath();x.moveTo(30,y);x.lineTo(c.width-5,y);x.stroke();}
 const cols=['#2563eb','#dc2626','#059669','#d97706'];
 series.forEach((s,si)=>{x.strokeStyle=cols[si%cols.length];x.beginPath();s[1].forEach((v,i)=>{const px=30+i*Math.max(1,(c.width-40)/Math.max(1,s[1].length-1));const py=c.height-8-(v-mn)/(mx-mn)*(c.height-16);i?x.lineTo(px,py):x.moveTo(px,py);});x.stroke();x.fillStyle=cols[si%cols.length];x.fillText(s[0]+' (min '+mn.toFixed(3)+' max '+mx.toFixed(3)+')',35,14+si*14);});}
async function loadRuns(){try{const d=await(await fetch('/api/runs')).json();const sel=document.getElementById('run');const curSel=sel.value;
 sel.innerHTML='';(d.runs||[]).forEach(r=>{const o=document.createElement('option');o.value=r.experiment;o.textContent=r.experiment+' ['+(r.status||'?')+']';sel.appendChild(o);});
 if(curSel)sel.value=curSel; if(sel.value)cur=sel.value;
 document.getElementById('runs').innerHTML=(d.runs||[]).map(r=>'<tr><td>'+r.experiment+'</td><td>'+(r.status||'')+'</td><td>'+(r.epoch||0)+'/'+(r.epochs_total||'')+'</td><td>'+((r.last&&r.last.val_macro_f1!=null)?Number(r.last.val_macro_f1).toFixed(4):'')+'</td><td>'+(r.best_epoch||'')+' ('+(r.best_val_macro_f1!=null?Number(r.best_val_macro_f1).toFixed(4):'')+')</td><td>'+(r.eta_s!=null?Math.round(r.eta_s)+'s':'')+'</td><td>'+(r.device||'')+'</td></tr>').join('');
}catch(e){}}
async function loadRun(){if(!cur)return;try{const d=await(await fetch('/api/run/'+encodeURIComponent(cur))).json();const h=d.history||[];
 draw('cLoss',[['train_loss',h.map(r=>r.train_loss)],['val_loss',h.map(r=>r.val_loss)]]);
 draw('cMet',[['val_accuracy',h.map(r=>r.val_accuracy)],['val_macro_f1',h.map(r=>r.val_macro_f1)]]);
 draw('cLr',[['lr',h.map(r=>r.lr)]]);
 const s=d.state||{};document.getElementById('summary').textContent=cur+' · '+(s.status||'')+' · época '+(s.epoch||0)+'/'+(s.epochs_total||'')+' · mejor época '+(s.best_epoch||'-')+' · transcurrido '+Math.round(s.elapsed_s||0)+'s'+(s.eta_s!=null?' · ETA '+Math.round(s.eta_s)+'s':'')+' · params '+(s.n_parameters||'');
 document.getElementById('detail').textContent=JSON.stringify({dataset:s.dataset,branch:s.branch,arch:s.arch,profile:s.profile,updated_at:s.updated_at,error:s.error||null},null,1);
}catch(e){}}
async function post(path,body){const r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});return await r.json();}
document.getElementById('start').onclick=async()=>{const d=await post('/api/train/start',{dataset:document.getElementById('ds').value,arch:document.getElementById('arch').value,profile:document.getElementById('prof').value});document.getElementById('startmsg').textContent=JSON.stringify(d);loadRuns();};
document.getElementById('pause').onclick=async()=>{document.getElementById('ctlmsg').textContent=JSON.stringify(await post('/api/train/pause',{exp:cur}));};
document.getElementById('resume').onclick=async()=>{document.getElementById('ctlmsg').textContent=JSON.stringify(await post('/api/train/resume',{exp:cur}));};
document.getElementById('stop').onclick=async()=>{document.getElementById('ctlmsg').textContent=JSON.stringify(await post('/api/train/stop',{exp:cur}));};
document.getElementById('run').onchange=e=>{cur=e.target.value;loadRun();};
(async()=>{const inv=await(await fetch('/api/inventory')).json();document.getElementById('inv').textContent=JSON.stringify(inv,null,1).slice(0,4000);})();
loadRuns();setInterval(async()=>{await loadRuns();await loadRun();},2000);loadRun();
</script></body></html>"""


def read_history(run_dir: Path):
    rows = []
    p = run_dir / "history.jsonl"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    return rows


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # quieter
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _json(self, payload, code=200):
        body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body_json(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0:
            return {}
        try:
            return json.loads(self.rfile.read(n).decode("utf-8"))
        except Exception:
            return {}

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if parsed.path == "/api/runs":
            runs = []
            if RUNS.exists():
                for d in sorted(p for p in RUNS.iterdir() if p.is_dir()):
                    sp = d / "state.json"
                    if sp.exists():
                        try:
                            runs.append(json.loads(sp.read_text(encoding="utf-8")))
                        except Exception:
                            pass
            self._json({"runs": runs})
            return
        if parsed.path.startswith("/api/run/"):
            exp = parsed.path.split("/")[-1]
            run_dir = RUNS / Path(exp).name
            sp = run_dir / "state.json"
            if not sp.exists():
                self._json({"error": "run not found"}, 404)
                return
            self._json({"state": json.loads(sp.read_text(encoding="utf-8")), "history": read_history(run_dir)})
            return
        if parsed.path == "/api/inventory":
            p = M14 / "results" / "inventory.json"
            self._json(json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"error": "inventory not built yet"}, 200 if p.exists() else 404)
            return
        self._json({"error": "not found"}, 404)

    def do_POST(self):
        parsed = urlparse(self.path)
        body = self._body_json()
        if parsed.path == "/api/train/start":
            dataset, arch, profile = body.get("dataset"), body.get("arch"), body.get("profile", "standard")
            if dataset not in ALLOWED["dataset"] or arch not in ALLOWED["arch"] or profile not in ALLOWED["profile"]:
                self._json({"error": "invalid dataset/arch/profile"}, 400); return
            if dataset == "asl_alpha" and arch != "cnn":
                self._json({"error": "asl_alpha requires arch=cnn"}, 400); return
            if dataset != "asl_alpha" and arch == "cnn":
                self._json({"error": "cnn arch reserved for asl_alpha"}, 400); return
            exp = f"m14_{dataset}_{arch}_{profile}"
            if (M14 / "checkpoints" / exp / "checkpoint_best.pt").exists():
                self._json({"error": f"experiment {exp} already has a checkpoint; choose another profile/arch (no overwriting)"}, 409); return
            if (RUNS / exp / "state.json").exists():
                st = json.loads((RUNS / exp / "state.json").read_text(encoding="utf-8"))
                if st.get("status") in ("training", "paused", "resumed"):
                    self._json({"error": f"experiment {exp} already running"}, 409); return
            log_path = M14 / "logs" / f"dashboard_{exp}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            lf = open(log_path, "a", encoding="utf-8")
            cmd = [sys.executable, str(TRAINER), "--dataset", dataset, "--arch", arch, "--profile", profile, "--exp", exp]
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(M14))
            (RUNS / exp).mkdir(parents=True, exist_ok=True)
            (RUNS / exp / "dashboard_pid.json").write_text(json.dumps({"pid": proc.pid, "exp": exp, "cmd": cmd}), encoding="utf-8")
            self._json({"started": exp, "pid": proc.pid})
            return
        if parsed.path in ("/api/train/pause", "/api/train/resume", "/api/train/stop"):
            exp = Path(str(body.get("exp") or "")).name
            if not exp or not (RUNS / exp).is_dir():
                self._json({"error": "unknown exp"}, 400); return
            if parsed.path.endswith("pause"):
                (RUNS / exp / "PAUSE").write_text("paused\n", encoding="utf-8")
                self._json({"paused": exp})
            elif parsed.path.endswith("stop"):
                (RUNS / exp / "STOP").write_text("stop\n", encoding="utf-8")
                self._json({"stop_requested": exp})
            else:
                p = RUNS / exp / "PAUSE"
                if p.exists():
                    p.unlink()
                self._json({"resumed": exp})
            return
        self._json({"error": "not found"}, 404)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8770)
    args = ap.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"M14 dashboard on http://127.0.0.1:{args.port} runs={RUNS}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
