# Hunyuan3D-2 Gemini MCP (Free Kaggle GPU)

Run your own free, unlimited-per-session **Text-to-3D & Image-to-3D MCP server** on Kaggle's free **2× NVIDIA T4 GPUs** (~30 hrs/week, no credit card) and connect it directly to **Gemini Connectors**.

## What It Does
- **Dual-GPU Split:** Runs [Hunyuan3D-2mini](https://huggingface.co/tencent/Hunyuan3D-2mini) (3D shape) + [SDXL-Turbo](https://huggingface.co/stabilityai/sdxl-turbo) (2D studio concept art) on `cuda:0` and [Hunyuan3D-2 Paint](https://huggingface.co/tencent/Hunyuan3D-2) (PBR textures) on `cuda:1` (automatically falls back to single GPU on 1× T4).
- **Gemini-Compatible MCP:** Exposes stateless Streamable HTTP MCP at `/mcp` via [FastMCP](https://gofastmcp.com/) with 4 tools:
  - `text_to_3d(prompt, name, with_texture, steps, octree_resolution, seed)`
  - `image_to_3d(image_url, name, with_texture, steps, octree_resolution, seed)`
  - `list_models()`
  - `health()`
- **Built-in Mobile 3D Viewer & Direct Downloads:** Every generated `.glb` is served at `/files/<filename>.glb` and viewable on your phone at `/viewer`.

## Quick Start on Kaggle (Works on Phone Browser)
1. Open [Kaggle Notebooks](https://www.kaggle.com/code) → **New Notebook** → **File → Import Notebook → GitHub** → paste `https://github.com/Xcluice/hunyuan3d-mcp` and pick `kaggle_3d_mcp.ipynb` (or download `kaggle_3d_mcp.ipynb` and upload it).
2. In the right **Notebook Options** panel:
   - Set **Accelerator** to **GPU T4 x2** (verify your phone number in Kaggle Settings if locked).
   - Turn **Internet** **On**.
3. Run **Cell 1** (installs Hunyuan3D-2 + FastMCP + `cloudflared`), **Cell 2** (caches weights), then **Cell 3** (starts the server and prints your live `https://xxxx.trycloudflare.com/mcp` URL).
4. Copy the `/mcp` URL into **Gemini Connectors**, then tell Gemini to generate all your 3D models in one go!
