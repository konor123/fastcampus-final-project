#!/usr/bin/env python3
"""Local web viewer for the wrist D455F.

  ~/doosan_ws/.venv_cal/bin/python camera_view.py      # then open http://localhost:8080

/color.mjpg  color stream with ArUco (4X4_50) outlines, IDs and distance
/depth.mjpg  depth stream (colormap, aligned to color)
/raw.mjpg    color stream without overlay
/snapshot    one PNG frame (raw color)
"""
import argparse, json, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2, numpy as np, pyrealsense2 as rs

MARKER = 0.060
DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
PARAMS = cv2.aruco.DetectorParameters_create()
H = MARKER / 2
OBJ = np.array([[-H, H, 0], [H, H, 0], [H, -H, 0], [-H, -H, 0]], np.float64)

PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8"><title>D455F 손목 카메라</title>
<style>
body{margin:0;background:#111;color:#ddd;font:14px system-ui,sans-serif}
header{display:flex;gap:16px;align-items:center;padding:10px 16px;background:#1b1b1b}
header b{color:#fff} button{background:#2a2a2a;color:#ddd;border:1px solid #444;padding:5px 12px;border-radius:4px;cursor:pointer}
button.on{background:#2f5d8a;border-color:#3d74ab;color:#fff}
main{display:flex;gap:8px;padding:8px;flex-wrap:wrap} img{max-width:100%;border:1px solid #333}
#info{margin-left:auto;color:#9a9a9a}
</style>
<header><b>D455F %SERIAL%</b>
<button id="ov" class="on" onclick="tog('ov')">마커 표시</button>
<button id="dp" onclick="tog('dp')">깊이 영상</button>
<a href="/snapshot" download="snapshot.png"><button>스냅샷</button></a>
<span id="info"></span></header>
<main><img id="c" src="/color.mjpg"><img id="d" style="display:none"></main>
<script>
function tog(k){const b=document.getElementById(k);b.classList.toggle('on');const on=b.classList.contains('on');
 if(k=='ov'){document.getElementById('c').src=on?'/color.mjpg':'/raw.mjpg'}
 else{const d=document.getElementById('d');d.style.display=on?'':'none';d.src=on?'/depth.mjpg':''}}
setInterval(async()=>{try{const s=await (await fetch('/status')).json();
 document.getElementById('info').textContent=`${s.fps.toFixed(1)} fps · 마커 ${s.ids.length?s.ids.join(', '):'없음'}`+(s.dist?` · 평균 거리 ${s.dist} mm`:'')}catch(e){}},500);
</script></html>"""


class Cam:
    def __init__(self):
        self.p = rs.pipeline(); c = rs.config()
        c.enable_stream(rs.stream.color, 1280, 800, rs.format.bgr8, 30)
        c.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 30)
        prof = self.p.start(c)
        self.serial = prof.get_device().get_info(rs.camera_info.serial_number)
        i = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.K = np.array([[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1]]); self.D = np.array(i.coeffs)
        self.align = rs.align(rs.stream.color)
        self.cmap = rs.colorizer()
        self.lock = threading.Condition()
        self.jpg = {}; self.seq = 0; self.status = dict(fps=0.0, ids=[], dist=None)
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        t0, n = time.time(), 0
        while True:
            fs = self.align.process(self.p.wait_for_frames())
            col = np.asanyarray(fs.get_color_frame().get_data())
            dep = np.asanyarray(self.cmap.colorize(fs.get_depth_frame()).get_data())
            ov = col.copy()
            cs, ids, _ = cv2.aruco.detectMarkers(cv2.cvtColor(col, cv2.COLOR_BGR2GRAY), DICT, parameters=PARAMS)
            idl, ds = [], []
            if ids is not None:
                cv2.aruco.drawDetectedMarkers(ov, cs, ids)
                for c, i in zip(cs, ids.ravel()):
                    ok, rv, tv = cv2.solvePnP(OBJ, c[0].astype(np.float64), self.K, self.D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
                    cv2.drawFrameAxes(ov, self.K, self.D, rv, tv, MARKER * 0.6, 2)
                    d = float(np.linalg.norm(tv)) * 1000; idl.append(int(i)); ds.append(d)
                    x, y = c[0].mean(0).astype(int)
                    cv2.putText(ov, f'{d:.0f}mm', (x - 30, y + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            n += 1
            if time.time() - t0 >= 1:
                self.status['fps'] = n / (time.time() - t0); t0, n = time.time(), 0
            self.status['ids'] = sorted(idl); self.status['dist'] = round(np.mean(ds)) if ds else None
            enc = lambda im: cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
            with self.lock:
                self.jpg = dict(color=enc(ov), raw=enc(col), depth=enc(dep))
                self.raw = col
                self.seq += 1; self.lock.notify_all()

    def wait(self, last):
        with self.lock:
            self.lock.wait_for(lambda: self.seq != last, timeout=2)
            return self.seq, self.jpg


CAM = None


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, body, ctype):
        self.send_response(200); self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        path = self.path.split('?')[0]
        if path == '/':
            return self.send(PAGE.replace('%SERIAL%', CAM.serial).encode(), 'text/html; charset=utf-8')
        if path == '/status':
            return self.send(json.dumps(CAM.status).encode(), 'application/json')
        if path == '/snapshot':
            return self.send(cv2.imencode('.png', CAM.raw)[1].tobytes(), 'image/png')
        key = {'/color.mjpg': 'color', '/raw.mjpg': 'raw', '/depth.mjpg': 'depth'}.get(path)
        if not key:
            return self.send_error(404)
        self.send_response(200)
        self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=f'); self.end_headers()
        seq = -1
        try:
            while True:
                seq, j = CAM.wait(seq)
                b = j[key]
                self.wfile.write(b'--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n' % len(b) + b + b'\r\n')
        except (BrokenPipeError, ConnectionResetError):
            pass


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--host', default='127.0.0.1'); ap.add_argument('--port', type=int, default=8080)
    a = ap.parse_args()
    CAM = Cam()
    print(f'open http://localhost:{a.port}  (camera {CAM.serial})', flush=True)
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()
