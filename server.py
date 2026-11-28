import asyncio
import gc
import io
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Optional

import torch
from PIL import Image
from fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "./outputs")).resolve()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PUBLIC_BASE_URL = os.environ.get("PUBLIC_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
SHAPE_REPO = os.environ.get("SHAPE_REPO", "tencent/Hunyuan3D-2mini")
SHAPE_SUBFOLDER = os.environ.get("SHAPE_SUBFOLDER", "hunyuan3d-dit-v2-mini")
PAINT_REPO = os.environ.get("PAINT_REPO", "tencent/Hunyuan3D-2")
T2I_REPO = os.environ.get("T2I_REPO", "stabilityai/sdxl-turbo")

GPU_COUNT = torch.cuda.device_count() if torch.cuda.is_available() else 0
SHAPE_DEVICE = "cuda:0" if GPU_COUNT >= 1 else "cpu"
PAINT_DEVICE = "cuda:1" if GPU_COUNT >= 2 else SHAPE_DEVICE
T2I_DEVICE = "cuda:0" if GPU_COUNT >= 1 else "cpu"

# Lazy-loaded global pipelines + GPU lock
_gen_lock = asyncio.Lock()
_shape_pipe = None
_paint_pipe = None
_t2i_pipe = None
_paint_error: Optional[str] = None


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_").lower()
    return (slug or "model")[:48]


def _get_shape_pipe():
    global _shape_pipe
    if _shape_pipe is None:
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

        print(f"[Hunyuan3D-MCP] Loading shape pipeline {SHAPE_REPO}/{SHAPE_SUBFOLDER} on {SHAPE_DEVICE}...")
        _shape_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            SHAPE_REPO,
            subfolder=SHAPE_SUBFOLDER,
            use_safetensors=True,
            device=SHAPE_DEVICE,
        )
    return _shape_pipe


def _get_paint_pipe():
    global _paint_pipe, _paint_error
    if _paint_pipe is None and _paint_error is None:
        try:
            from hy3dgen.texgen import Hunyuan3DPaintPipeline

            print(f"[Hunyuan3D-MCP] Loading texture paint pipeline {PAINT_REPO} on {PAINT_DEVICE}...")
            _paint_pipe = Hunyuan3DPaintPipeline.from_pretrained(PAINT_REPO)
            if hasattr(_paint_pipe, "to"):
                _paint_pipe.to(PAINT_DEVICE)
        except Exception as exc:
            _paint_error = str(exc)
            print(f"[Hunyuan3D-MCP] Texture pipeline unavailable (falling back to untextured mesh): {_paint_error}")
    return _paint_pipe


def _get_t2i_pipe():
    global _t2i_pipe
    if _t2i_pipe is None:
        from diffusers import AutoPipelineForText2Image

        print(f"[Hunyuan3D-MCP] Loading text-to-image pipeline {T2I_REPO} on {T2I_DEVICE}...")
        dtype = torch.float16 if T2I_DEVICE.startswith("cuda") else torch.float32
        _t2i_pipe = AutoPipelineForText2Image.from_pretrained(
            T2I_REPO,
            torch_dtype=dtype,
            variant="fp16" if dtype == torch.float16 else None,
        )
        _t2i_pipe.to(T2I_DEVICE)
    return _t2i_pipe


def _remove_bg(img: Image.Image) -> Image.Image:
    """Remove background to RGBA if image doesn't already have transparency."""
    if img.mode == "RGBA":
        alpha = img.getchannel("A")
        if alpha.getextrema()[0] < 250:
            return img
    try:
        from rembg import remove

        return remove(img.convert("RGB")).convert("RGBA")
    except Exception as exc:
        print(f"[Hunyuan3D-MCP] rembg skipped ({exc}); using original RGB image.")
        return img.convert("RGB")


def _cleanup_vram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _run_3d_sync(
    pil_image: Image.Image,
    name: str,
    with_texture: bool,
    steps: int,
    octree_resolution: int,
    seed: int,
) -> dict:
    t0 = time.time()
    ts = time.strftime("%Y%m%d_%H%M%S")
    stem = f"{_slugify(name)}_{ts}"

    # Save reference image
    ref_filename = f"{stem}_ref.png"
    ref_path = OUTPUT_DIR / ref_filename
    pil_image.save(ref_path)

    # Preprocess (background removal)
    clean_img = _remove_bg(pil_image)

    # 1. Shape generation
    shape_pipe = _get_shape_pipe()
    generator = torch.Generator(device=SHAPE_DEVICE).manual_seed(int(seed))
    mesh = shape_pipe(
        image=clean_img,
        num_inference_steps=int(steps),
        octree_resolution=int(octree_resolution),
        generator=generator,
    )[0]

    # 2. Optional PBR texture painting
    textured = False
    texture_note = "disabled"
    if with_texture:
        if GPU_COUNT == 1:
            _cleanup_vram()
        paint_pipe = _get_paint_pipe()
        if paint_pipe is not None:
            try:
                mesh = paint_pipe(mesh, image=clean_img)
                textured = True
                texture_note = "pbr_textured"
            except Exception as exc:
                texture_note = f"texture_failed_fallback_untextured: {exc}"
        else:
            texture_note = f"paint_unavailable: {_paint_error}"

    # 3. Export GLB
    glb_filename = f"{stem}.glb"
    glb_path = OUTPUT_DIR / glb_filename
    mesh.export(str(glb_path))
    _cleanup_vram()

    elapsed = round(time.time() - t0, 1)
    size_kb = round(glb_path.stat().st_size / 1024, 1)
    base = os.environ.get("PUBLIC_BASE_URL", PUBLIC_BASE_URL).rstrip("/")

    return {
        "name": name,
        "filename": glb_filename,
        "glb_url": f"{base}/files/{glb_filename}",
        "reference_image_url": f"{base}/files/{ref_filename}",
        "viewer_url": f"{base}/viewer?model={glb_filename}",
        "textured": textured,
        "texture_status": texture_note,
        "size_kb": size_kb,
        "elapsed_seconds": elapsed,
    }


def _generate_concept_sync(prompt: str, seed: int) -> Image.Image:
    pipe = _get_t2i_pipe()
    full_prompt = (
        f"{prompt}, full object centered, clean 3D game asset render, "
        "studio lighting, isolated on pure solid white background, no shadows, no text"
    )
    gen = torch.Generator(device=T2I_DEVICE).manual_seed(int(seed))
    image = pipe(
        prompt=full_prompt,
        num_inference_steps=4,
        guidance_scale=0.0,
        height=768,
        width=768,
        generator=gen,
    ).images[0]
    if GPU_COUNT == 1:
        pipe.to("cpu")
        _cleanup_vram()
    return image


# ---------------------------------------------------------------------------
# FastMCP Server (Streamable HTTP for Gemini Connectors)
# ---------------------------------------------------------------------------
mcp = FastMCP("Hunyuan3D-2 Kaggle MCP", stateless_http=True)


@mcp.tool()
async def health() -> dict:
    """Check GPU availability, VRAM stats, and live server URL."""
    gpus = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            free_b, total_b = torch.cuda.mem_get_info(i)
            gpus.append(
                {
                    "id": i,
                    "name": torch.cuda.get_device_name(i),
                    "free_gb": round(free_b / 1024**3, 2),
                    "total_gb": round(total_b / 1024**3, 2),
                }
            )
    base = os.environ.get("PUBLIC_BASE_URL", PUBLIC_BASE_URL).rstrip("/")
    return {
        "status": "ok",
        "gpu_count": GPU_COUNT,
        "gpus": gpus,
        "shape_device": SHAPE_DEVICE,
        "paint_device": PAINT_DEVICE,
        "base_url": base,
        "viewer_url": f"{base}/viewer",
        "generated_models": len(list(OUTPUT_DIR.glob("*.glb"))),
    }


@mcp.tool()
async def text_to_3d(
    prompt: str,
    name: str = "model",
    with_texture: bool = True,
    steps: int = 30,
    octree_resolution: int = 256,
    seed: int = 42,
) -> dict:
    """Generate a textured 3D .glb model directly from a text prompt using SDXL-Turbo + Hunyuan3D-2."""
    async with _gen_lock:
        concept = await asyncio.to_thread(_generate_concept_sync, prompt, seed)
        return await asyncio.to_thread(
            _run_3d_sync, concept, name, with_texture, steps, octree_resolution, seed
        )


@mcp.tool()
async def image_to_3d(
    image_url: str,
    name: str = "model",
    with_texture: bool = True,
    steps: int = 30,
    octree_resolution: int = 256,
    seed: int = 42,
) -> dict:
    """Convert any public image URL into a textured 3D .glb model using Hunyuan3D-2."""
    req = urllib.request.Request(image_url, headers={"User-Agent": "Hunyuan3D-MCP/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    pil_image = Image.open(io.BytesIO(data)).convert("RGBA")

    async with _gen_lock:
        return await asyncio.to_thread(
            _run_3d_sync, pil_image, name, with_texture, steps, octree_resolution, seed
        )


@mcp.tool()
async def list_models() -> dict:
    """List all 3D .glb models generated in this Kaggle session with download links."""
    base = os.environ.get("PUBLIC_BASE_URL", PUBLIC_BASE_URL).rstrip("/")
    items = []
    for p in sorted(OUTPUT_DIR.glob("*.glb"), key=lambda x: x.stat().st_mtime, reverse=True):
        items.append(
            {
                "filename": p.name,
                "size_kb": round(p.stat().st_size / 1024, 1),
                "glb_url": f"{base}/files/{p.name}",
                "viewer_url": f"{base}/viewer?model={p.name}",
            }
        )
    return {"count": len(items), "viewer_url": f"{base}/viewer", "models": items}


# ---------------------------------------------------------------------------
# Custom HTTP Routes (File downloads + Mobile 3D Viewer)
# ---------------------------------------------------------------------------
@mcp.custom_route("/", methods=["GET"])
@mcp.custom_route("/health", methods=["GET"])
async def http_health(request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok", "mcp_endpoint": "/mcp", "viewer": "/viewer"})


@mcp.custom_route("/api/models", methods=["GET"])
async def http_list_models(request: Request) -> JSONResponse:
    files = [
        {"filename": p.name, "size_kb": round(p.stat().st_size / 1024, 1)}
        for p in sorted(OUTPUT_DIR.glob("*.glb"), key=lambda x: x.stat().st_mtime, reverse=True)
    ]
    return JSONResponse({"models": files}, headers={"Access-Control-Allow-Origin": "*"})


@mcp.custom_route("/files/{filename}", methods=["GET"])
async def http_serve_file(request: Request):
    filename = Path(request.path_params["filename"]).name
    file_path = OUTPUT_DIR / filename
    if not file_path.exists():
        return JSONResponse({"error": "File not found"}, status_code=404)
    media_type = "model/gltf-binary" if filename.endswith(".glb") else "image/png"
    return FileResponse(
        path=str(file_path),
        media_type=media_type,
        filename=filename,
        headers={"Access-Control-Allow-Origin": "*"},
    )


VIEWER_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Hunyuan3D MCP Viewer</title>
<style>
*{box-sizing:border-box;margin:0;padding:0;font-family:system-ui,-apple-system,sans-serif}
body{background:#0f1419;color:#f1f5f9;display:flex;flex-direction:column;height:100vh;overflow:hidden}
header{padding:12px 14px;background:#161d26;border-bottom:1px solid #263140;display:flex;gap:8px;align-items:center;justify-content:space-between;flex-wrap:wrap}
header h1{font-size:14px;font-weight:700}
.bar{display:flex;gap:8px;align-items:center}
select,a.btn{background:#222c3a;color:#f8fafc;border:1px solid #334155;border-radius:8px;padding:6px 10px;font-size:13px;text-decoration:none}
#stage{flex:1;position:relative;width:100%}
#status{position:absolute;bottom:12px;left:12px;background:rgba(15,20,25,.84);padding:6px 10px;border-radius:6px;font-size:12px;color:#94a3b8}
</style>
</head>
<body>
<header>
  <h1>Hunyuan3D-2 Kaggle MCP</h1>
  <div class="bar">
    <select id="sel"></select>
    <a id="dl" class="btn" href="#" download>Download .GLB</a>
  </div>
</header>
<div id="stage"><div id="status">Loading models...</div></div>
<script type="importmap">
{"imports":{"three":"https://unpkg.com/three@0.169.0/build/three.module.js","three/addons/":"https://unpkg.com/three@0.169.0/examples/jsm/"}}
</script>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const stage = document.getElementById('stage');
const statusEl = document.getElementById('status');
const sel = document.getElementById('sel');
const dl = document.getElementById('dl');

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x111827);
const camera = new THREE.PerspectiveCamera(45, stage.clientWidth/stage.clientHeight, 0.05, 100);
camera.position.set(2.2, 1.4, 2.6);
const renderer = new THREE.WebGLRenderer({antialias:true});
renderer.setSize(stage.clientWidth, stage.clientHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
stage.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xffffff, 0x334155, 1.5));
const dir = new THREE.DirectionalLight(0xffffff, 1.6);
dir.position.set(4, 6, 4);
scene.add(dir);
scene.add(new THREE.GridHelper(6, 12, 0x334155, 0x1e293b));

const loader = new GLTFLoader();
let current = null;

function loadModel(name){
  if(!name) return;
  const url = '/files/' + encodeURIComponent(name);
  dl.href = url; dl.download = name;
  statusEl.textContent = 'Loading ' + name + '...';
  loader.load(url, (gltf)=>{
    if(current) scene.remove(current);
    current = gltf.scene;
    scene.add(current);
    const box = new THREE.Box3().setFromObject(current);
    const size = box.getSize(new THREE.Vector3());
    const maxDim = Math.max(size.x, size.y, size.z) || 1;
    current.scale.multiplyScalar(1.8 / maxDim);
    box.setFromObject(current);
    const center = box.getCenter(new THREE.Vector3());
    current.position.sub(center);
    current.position.y += box.getSize(new THREE.Vector3()).y * 0.5;
    controls.target.set(0, box.getSize(new THREE.Vector3()).y * 0.5, 0);
    controls.update();
    statusEl.textContent = name + ' · Drag to spin · Pinch to zoom';
  }, undefined, ()=>{ statusEl.textContent = 'Failed to load ' + name; });
}

async function init(){
  const r = await fetch('/api/models');
  const d = await r.json();
  sel.innerHTML = '';
  if(!d.models.length){ statusEl.textContent = 'No models generated yet. Ask Gemini to generate one!'; return; }
  for(const m of d.models){
    const opt = document.createElement('option');
    opt.value = m.filename;
    opt.textContent = `${m.filename} (${m.size_kb} KB)`;
    sel.appendChild(opt);
  }
  const param = new URLSearchParams(location.search).get('model');
  if(param && d.models.some(m => m.filename === param)) sel.value = param;
  loadModel(sel.value);
}

sel.addEventListener('change', () => loadModel(sel.value));
window.addEventListener('resize', ()=>{
  camera.aspect = stage.clientWidth / stage.clientHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(stage.clientWidth, stage.clientHeight);
});
init();
(function loop(){ requestAnimationFrame(loop); controls.update(); renderer.render(scene, camera); })();
</script>
</body>
</html>"""


@mcp.custom_route("/viewer", methods=["GET"])
async def http_viewer(request: Request) -> HTMLResponse:
    return HTMLResponse(VIEWER_HTML)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    mcp.run(transport="http", host="0.0.0.0", port=port)
