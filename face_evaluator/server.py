"""Run the face rater on this computer and use it from a phone browser.

    pip install opencv-python numpy aiohttp
    python server.py                 # then open http://localhost:8000 on this computer

Phones only allow camera access over HTTPS, so for a phone also run, in a second terminal:

    cloudflared tunnel --url http://localhost:8000 --allowed-mail you@example.com

(without --allowed-mail, anyone with the link can use it) and open the https://....trycloudflare.com address it prints.

The phone shows its own video and sends one small JPEG at a time over a WebSocket.
All detection and rating happens here. Pictures stay in memory and are never saved.
"""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from aiohttp import WSMsgType, web

import face_evaluator as fe

fe.WINDOW = 15          # fewer pictures arrive than with a local webcam
MIN_SAMPLES = 5
MAX_CLIENTS = 5
MAX_BYTES = 400_000     # largest picture accepted
MAX_SIDE = 1280

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Face rating</title>
<style>
body{margin:0;background:#161616;color:#eee;font:16px system-ui,sans-serif;text-align:center}
#stage{position:relative;max-width:640px;margin:auto}
video{display:block;width:100%;transform:scaleX(-1)}
canvas{position:absolute;inset:0;width:100%;height:100%}
#score{font-size:56px;font-weight:700;margin:12px 0 0}#info{color:#ccc;min-height:1.5em}
#net{color:#999;font-size:13px;margin:8px}
button{font:inherit;padding:12px 24px;margin:12px;border:0;border-radius:8px;background:#5ad26e;color:#111}
</style>
<div id="stage"><video id="v" playsinline muted></video><canvas id="c"></canvas></div>
<div id="score">&ndash;</div><div id="info">Press Start and look at the camera</div>
<button id="b">Start</button><div id="net"></div>
<script>
const $=id=>document.getElementById(id), v=$('v'), c=$('c'), g=c.getContext('2d');
const small=document.createElement('canvas'); let ws, sent=0, timer;
const INTERVAL=200;                       // at most 5 pictures per second
function send(){
  if(!ws||ws.readyState!==1) return;
  if(document.hidden||!v.videoWidth){timer=setTimeout(send,500);return}
  const k=Math.min(1,480/Math.max(v.videoWidth,v.videoHeight));
  small.width=Math.round(v.videoWidth*k); small.height=Math.round(v.videoHeight*k);
  small.getContext('2d').drawImage(v,0,0,small.width,small.height);
  small.toBlob(b=>{if(b&&ws.readyState===1){sent=performance.now();ws.send(b)}},'image/jpeg',.8);
}
function show(r){
  c.width=v.clientWidth; c.height=v.clientHeight;
  if(!r.box){$('score').textContent='\\u2013';$('info').textContent='No face detected';return}
  const [x,y,w,h]=r.box; g.lineWidth=3; g.strokeStyle=r.hint?'#f5c83c':'#5ad26e';
  g.strokeRect((1-x-w)*c.width,y*c.height,w*c.width,h*c.height);
  $('score').textContent=r.score?r.score.toFixed(1)+' / 10':'...';
  $('info').textContent=r.hint||(r.score?`Rated above ${r.pct}% of the reference faces`:`Measuring ${r.n}/${r.need}`);
}
function connect(){
  ws=new WebSocket((location.protocol==='https:'?'wss://':'ws://')+location.host+'/ws');
  ws.onopen=send;
  ws.onmessage=e=>{                       // the next picture goes only after this answer
    const ms=performance.now()-sent, r=JSON.parse(e.data); show(r);
    $('net').textContent=`round trip ${ms.toFixed(0)} ms, server ${r.ms} ms`;
    timer=setTimeout(send,Math.max(0,INTERVAL-ms));
  };
  ws.onclose=e=>{clearTimeout(timer);$('info').textContent=e.reason||'Disconnected, retrying...';setTimeout(connect,2000)};
}
$('b').onclick=async()=>{
  if(ws){if(ws.readyState===1)ws.send('reset');return}
  if(!navigator.mediaDevices){$('info').textContent='The camera needs an https:// address';return}
  try{v.srcObject=await navigator.mediaDevices.getUserMedia({video:{facingMode:'user',width:{ideal:640},height:{ideal:480}}});
    await v.play();$('b').textContent='Restart measurement';connect();
  }catch(e){$('info').textContent='Camera error: '+e.message}
};
</script></html>"""

pool = ThreadPoolExecutor(1)      # one worker: the OpenCV models are not thread-safe
clients = set()


def process(data, tracks, rater):
    """JPEG bytes -> (updated tracks, result for the largest face)."""
    start = cv2.getTickCount()
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    result = {}
    if frame is not None and max(frame.shape[:2]) <= MAX_SIDE:
        tracks = fe.update_tracks(tracks, frame, rater)
        visible = [t for t in tracks if t.missed == 0]
        if visible:
            t = max(visible, key=lambda t: t.box[2] * t.box[3])
            h, w = frame.shape[:2]
            result = {"box": (t.box / (w, h, w, h)).round(4).tolist(), "hint": t.hint,
                      "n": len(t.samples), "need": MIN_SAMPLES}
            if len(t.samples) >= MIN_SAMPLES:
                score, pct = rater.summary(t.ratings())
                result.update(score=round(score, 1), pct=round(pct))
    result["ms"] = round(1000 * (cv2.getTickCount() - start) / cv2.getTickFrequency())
    return tracks, result


async def socket(request):
    ws = web.WebSocketResponse(max_msg_size=MAX_BYTES, heartbeat=30)
    await ws.prepare(request)
    if len(clients) >= MAX_CLIENTS:
        await ws.close(code=1013, message=b"Server is full, retrying...")
        return ws
    clients.add(ws)
    tracks, loop = [], asyncio.get_running_loop()
    try:
        async for msg in ws:
            if msg.type == WSMsgType.TEXT and msg.data == "reset":
                tracks = []
            elif msg.type == WSMsgType.BINARY:
                tracks, result = await loop.run_in_executor(pool, process, msg.data, tracks, request.app["rater"])
                await ws.send_json(result)
    except ConnectionError:
        pass                      # the phone went away mid-reply
    finally:
        clients.discard(ws)
    return ws


async def page(_):
    return web.Response(text=PAGE, content_type="text/html")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Face rating server for phone browsers")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to accept other machines directly")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    app = web.Application()
    app["rater"] = fe.FaceRater()
    app.add_routes([web.get("/", page), web.get("/ws", socket)])
    web.run_app(app, host=args.host, port=args.port)
