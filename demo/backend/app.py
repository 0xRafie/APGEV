"""APGEV web demo (FastAPI). Run from the repository root:

    python demo/backend/app.py              ->  http://127.0.0.1:8000

Inference, post-processing and overhang come from the apgev package (demo/backend/pipeline.py). To save RAM on a
small server the model loads when needed (startup, a health ping, or a detection) and is released after
BS_IDLE_UNLOAD seconds without a detection (default 600; 0 keeps it loaded).
Env: APGEV_WEIGHTS (checkpoint, default apgev_final.pt in the repository root), BS_ORIGINS (comma-separated origins
allowed by CORS when the frontend is served elsewhere), BS_IDLE_UNLOAD, HOST, PORT."""
from __future__ import annotations
import asyncio, base64, ctypes, gc, glob, io, os, time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi import Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, UnidentifiedImageError

from pipeline import REPO, Pipeline
from apgev.data import crop_box, mask_to_coords

DEMO = Path(__file__).resolve().parents[1]
FRONTEND = DEMO / "frontend"
MINI = DEMO / "samples"                 # 8 PBD5K images: 6 test frames and 2 tall training crops
WEIGHTS = Path(os.environ.get("APGEV_WEIGHTS", REPO / "apgev_final.pt"))
ANODE, CATHODE = (217, 130, 74), (127, 182, 214)     # the landing page's anode copper and cathode blue
ALLOWED = {"PNG", "JPEG", "BMP"}
MAX_BYTES = 15 * 1024 * 1024          # upload size limit
MAX_PIXELS = 25_000_000               # checked explicitly: PIL only raises above twice its own limit
MAX_SIDE = 6000                       # PBD5K images and tall crops stay well under this
Image.MAX_IMAGE_PIXELS = MAX_PIXELS
VIEW_MAX_W = 3000                     # the page view of a crop never grows wider than this
UPLOADS_PER_IP = (20, 600)            # at most 20 detections per client IP per 10 minutes
MAX_WAITING = 3                       # requests allowed to queue behind the one being computed

IDLE_UNLOAD = int(os.environ.get("BS_IDLE_UNLOAD", 600))   # seconds without a detection before the model is released

_pipe: Pipeline | None = None
_last_use = 0.0
MODEL_INFO: dict = {}


def _model() -> Pipeline:
    """The loaded pipeline; loads it (about 0.4 GB, a few seconds on a small server) when it was released. Call under _busy."""
    global _pipe, _last_use, MODEL_INFO
    if _pipe is None:
        _pipe = Pipeline(WEIGHTS)
        MODEL_INFO = dict(_pipe.info)
        _last_use = time.monotonic()
    return _pipe


def _predict(img, box):
    global _last_use
    try:
        return _model().predict_image(img, box)
    finally:
        _last_use = time.monotonic()


def _release():
    """Drop the model and hand the freed heap back to the OS (glibc keeps it otherwise)."""
    global _pipe
    _pipe = None
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:                            # not glibc (macOS): nothing to trim
        pass


_model()                                       # load once at startup so broken weights fail the deploy, not a visitor


ORDER = {"regular": 0, "difficult": 1, "tough": 2}


def _samples():
    out = []
    T = MINI / "PBD5K_test_data"
    for f in sorted(glob.glob(str(T / "neg_location/*/*.npy")), key=lambda f: (ORDER.get(Path(f).parent.name, 9), f)):
        n, g = Path(f).stem, Path(f).parent.name
        out.append(dict(id=n, group=g.capitalize(), label=g.capitalize(), img=glob.glob(str(T / "img" / (n + ".*")))[0],
                        mask=glob.glob(str(T / "crop_mask" / (n + ".*")))[0],
                        gt=(np.load(f), np.load(T / "pos_location" / g / (n + ".npy")))))
    for f in sorted(glob.glob(str(MINI / "train_data/img_crop/*.png"))):
        n = Path(f).stem
        # tall crops: over 70 plates at high resolution, which PBD5K defines as tough; the demo
        # names only the difficulty, not the split
        if Image.open(f).height >= 1800:
            out.append(dict(id=n, group="Tough", label="Tough", img=f, mask=None,
                            gt=(mask_to_coords(MINI / "train_data/neg_point_mask_crop" / (n + ".png")),
                                mask_to_coords(MINI / "train_data/pos_point_mask_crop" / (n + ".png")))))
    return {s["id"]: s for s in out}


SAMPLES = _samples()
app = FastAPI(title="APGEV", docs_url=None, redoc_url=None, openapi_url=None)   # no public API docs
_origins = [o.strip() for o in os.environ.get("BS_ORIGINS", "").split(",") if o.strip()]
if _origins:          # the frontend is served from another origin; locally everything is same-origin
    app.add_middleware(CORSMiddleware, allow_origins=_origins, allow_methods=["GET", "POST"], allow_headers=["*"])


# Abuse limits per client IP. Behind Cloudflare, CF-Connecting-IP holds the visitor's address; otherwise the
# socket address is used.
_hits = defaultdict(deque)
_busy = asyncio.Semaphore(1)
_waiting = 0


async def _load_in_background():
    async with _busy:
        await run_in_threadpool(_model)


async def _idle_reaper():
    while True:
        await asyncio.sleep(30)
        if _pipe is not None and time.monotonic() - _last_use > IDLE_UNLOAD and not _busy.locked():
            async with _busy:
                if _pipe is not None and time.monotonic() - _last_use > IDLE_UNLOAD:
                    await run_in_threadpool(_release)


@app.on_event("startup")
async def _start_reaper():
    if IDLE_UNLOAD > 0:
        asyncio.create_task(_idle_reaper())


def _client(request: Request) -> str:
    return request.headers.get("cf-connecting-ip") or (request.client.host if request.client else "?")


def _allow(ip: str) -> bool:
    n, window = UPLOADS_PER_IP
    q, now = _hits[ip], time.monotonic()
    while q and now - q[0] > window:
        q.popleft()
    if len(q) >= n:
        return False
    q.append(now)
    return True


@app.middleware("http")
async def _size_guard(request: Request, call_next):
    """Refuse oversized bodies before the multipart parser spools them."""
    length = request.headers.get("content-length")
    if request.method == "POST" and length and length.isdigit() and int(length) > MAX_BYTES + 64 * 1024:
        return JSONResponse({"detail": "Berkas lebih dari 15 MB. Unggah citra yang lebih kecil."}, status_code=413)
    return await call_next(request)


@app.get("/api/health")
async def health():
    """Cheap ping. The landing and /app call it on open, so a released model starts loading before the first upload."""
    if _pipe is None and not _busy.locked():
        asyncio.create_task(_load_in_background())
    return {"ok": True}


def _view(img, box):
    """The crop plus a 12 px margin, upscaled to at least 700 px tall; returns it with the mapping from image pixels."""
    l, t, r, b = box
    m = 12
    view = img.convert("RGB").crop((max(l - m, 0), max(t - m, 0), min(r + m, img.width), min(b + m, img.height)))
    ox, oy = max(l - m, 0), max(t - m, 0)
    s = max(1.0, 700 / view.height) if view.height < 700 else 1.0
    s = min(s, VIEW_MAX_W / view.width)          # a very wide, short crop must not blow up to hundreds of MB
    view = view.resize((round(view.width * s), round(view.height * s)), Image.LANCZOS)
    return view, ox, oy, s


def _png(im):
    buf = io.BytesIO(); im.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _draw(img, box, anode, cathode):
    """The crop view with rings on the endpoints: copper for anodes, blue for cathodes (the downloadable PNG)."""
    view, ox, oy, s = _view(img, box)
    d = ImageDraw.Draw(view)
    k = max(4, round(view.height / 120))
    for pts, col in ((anode, ANODE), (cathode, CATHODE)):
        for (x, y) in pts:
            x, y = (x - ox) * s, (y - oy) * s
            d.ellipse([x - k, y - k, x + k, y + k], outline=col, width=2)
    return _png(view)


def _diff(pred, gt):
    """Display only, not an evaluation metric: which plates the prediction has too many or too few of.
    Both lists are walked top to bottom (y order, as the evaluator pairs them) and aligned like two sequences: a pair
    costs |dy| + 0.1 |dx|, leaving a point unpaired costs one label spacing of that class (median y gap). So a point
    displaced by less than about two spacings stays paired (the side-by-side view shows the displacement), and a stray
    or missing plate becomes unpaired. Returns unpaired predictions as indices into the y-sorted prediction list
    ("berlebih") and unpaired label points as coordinates ("terlewat")."""
    pred, gt = np.asarray(pred, float).reshape(-1, 2), np.asarray(gt, float).reshape(-1, 2)
    gt = gt[np.argsort(gt[:, 1])]
    if not len(pred) or not len(gt):
        return {"extra": list(range(len(pred))), "missed": gt.tolist()}
    gap = float(np.median(np.diff(gt[:, 1]))) if len(gt) > 1 else 10.0
    n, m = len(pred), len(gt)
    cost = np.abs(pred[:, None, 1] - gt[None, :, 1]) + .1 * np.abs(pred[:, None, 0] - gt[None, :, 0])
    dp = np.zeros((n + 1, m + 1)); dp[:, 0] = np.arange(n + 1) * gap; dp[0, :] = np.arange(m + 1) * gap
    back = np.zeros((n + 1, m + 1), np.int8)                  # 0 pair, 1 skip a prediction, 2 skip a label point
    back[1:, 0], back[0, 1:] = 1, 2
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            opts = (dp[i - 1, j - 1] + cost[i - 1, j - 1], dp[i - 1, j] + gap, dp[i, j - 1] + gap)
            back[i, j] = int(np.argmin(opts)); dp[i, j] = opts[back[i, j]]
    extra, missed, i, j = [], [], n, m
    while i or j:
        if back[i, j] == 0: i, j = i - 1, j - 1
        elif back[i, j] == 1: extra.append(i - 1); i -= 1
        else: missed.append(gt[j - 1].tolist()); j -= 1
    return {"extra": sorted(extra), "missed": missed[::-1]}


def _box(text, img):
    """'l,t,r,b' from the page's drawn rectangle, clipped to the image; None means the whole image."""
    if not text:
        return None
    try:
        l, t, r, b = (int(round(float(v))) for v in text.split(","))
    except ValueError:
        raise HTTPException(400, "Kotak area tidak valid.")
    l, t, r, b = max(0, min(l, r)), max(0, min(t, b)), min(img.width, max(l, r)), min(img.height, max(t, b))
    if r - l < 16 or b - t < 16:
        raise HTTPException(400, "Kotak area terlalu kecil. Tarik kotak yang mencakup ujung plate.")
    return (l, t, r, b)


app.mount("/static", StaticFiles(directory=FRONTEND), name="static")


@app.get("/")
def landing():
    return FileResponse(FRONTEND / "landing.html")


@app.get("/app")
def index():
    return FileResponse(FRONTEND / "index.html")


@app.get("/api/info")
def info():
    return {"model": MODEL_INFO, "samples": [{"id": s["id"], "label": s["label"], "group": s["group"],
                                             "gt": [len(s["gt"][0]), len(s["gt"][1])]} for s in SAMPLES.values()]}


@app.get("/api/thumb/{sid}")
def thumb(sid: str):
    s = SAMPLES.get(sid) or (_ for _ in ()).throw(HTTPException(404, "Citra contoh tidak ditemukan."))
    img = Image.open(s["img"]).convert("L")
    if s["mask"]:
        img = img.crop(crop_box(s["mask"]))
    img.thumbnail((160, 160)); buf = io.BytesIO(); img.save(buf, "PNG")
    return Response(buf.getvalue(), media_type="image/png")


@app.post("/api/predict")
async def predict(request: Request, file: UploadFile | None = File(None), sample: str | None = Form(None), box: str | None = Form(None)):
    global _waiting
    if not _allow(_client(request)):
        raise HTTPException(429, "Terlalu banyak deteksi dari alamat ini. Coba lagi beberapa menit lagi.")
    if _waiting >= MAX_WAITING:
        raise HTTPException(429, "Server sedang sibuk memproses citra lain. Coba lagi sebentar lagi.")
    gt, note = None, None
    if sample:
        s = SAMPLES.get(sample)
        if not s:
            raise HTTPException(404, "Citra contoh tidak ditemukan.")
        img, name = Image.open(s["img"]), Path(s["img"]).name
        box = crop_box(s["mask"]) if s["mask"] else None
        gt = s["gt"]
        note = "Crop dari crop_mask PBD5K." if s["mask"] else "Citra sudah berupa crop sel."
    elif file is not None:
        data = await file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "Berkas lebih dari 15 MB. Unggah citra yang lebih kecil.")
        try:
            img = Image.open(io.BytesIO(data))          # reads the header only; pixels are decoded by load()
            if img.width * img.height > MAX_PIXELS or max(img.size) > MAX_SIDE:
                raise HTTPException(413, f"Citra terlalu besar ({img.width} × {img.height}). Batasnya {MAX_SIDE} piksel per sisi dan 25 juta piksel.")
            img.load()
        except Image.DecompressionBombError:
            raise HTTPException(413, "Citra terlalu besar. Batasnya 25 juta piksel.")
        except (UnidentifiedImageError, OSError):
            raise HTTPException(400, "Berkas tidak dapat dibaca sebagai citra. Unggah satu citra PNG atau JPEG.")
        if img.format not in ALLOWED:
            raise HTTPException(400, f"Format {img.format} tidak didukung. Unggah citra PNG atau JPEG.")
        name, box = file.filename, _box(box, img)
        note = ("Area dari kotak yang ditarik." if box else
                "Tanpa kotak area: seluruh citra diperlakukan sebagai crop sel. Hasil paling andal bila kotak hanya mencakup ujung plate.")
    else:
        raise HTTPException(400, "Pilih citra contoh atau unggah satu citra.")
    _waiting += 1
    try:
        async with _busy:                      # one inference at a time; the CPU work runs off the event loop
            res = await run_in_threadpool(_predict, img, box)
    finally:
        _waiting -= 1
    res.update(name=name, note=note, size=[img.width, img.height])
    res["annotated_png"] = _draw(img, res["box"], res["anode"], res["cathode"])
    # the plain crop view and its mapping, so the page draws the endpoints itself (zoom, hover, table link)
    view, ox, oy, sc = _view(img, res["box"])
    res["view_png"], res["view"] = _png(view), {"ox": ox, "oy": oy, "s": sc, "w": view.width, "h": view.height}
    if gt is not None:
        off = np.array(res["box"][:2], float) if s["mask"] is None else np.zeros(2)
        ga, gc = np.asarray(gt[0]) + off, np.asarray(gt[1]) + off
        res["gt_png"] = _draw(img, res["box"], ga, gc)
        res["gt_anode"], res["gt_cathode"] = ga.tolist(), gc.tolist()
        res["gt_counts"] = {"anode": len(gt[0]), "cathode": len(gt[1])}
        res["diff"] = {"anode": _diff(res["anode"], ga), "cathode": _diff(res["cathode"], gc)}
    return res


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 8000)))
