# Hunyuan3D-2 Gemini MCP (Free Google Colab / Kaggle GPU)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Xcluice/hunyuan3d-mcp/blob/main/colab_3d_mcp.ipynb)

Run your own free **Text-to-3D & Image-to-3D MCP server** on **Google Colab (T4 GPU)** or **Kaggle (2× T4 GPU)** and connect it directly to **Gemini Connectors**.

## What It Does
- **Hunyuan3D-2mini + PBR Paint:** Runs [Hunyuan3D-2mini](https://huggingface.co/tencent/Hunyuan3D-2mini) (3D geometry) + [SDXL-Turbo](https://huggingface.co/stabilityai/sdxl-turbo) (2D studio concept art) + [Hunyuan3D-2 Paint](https://huggingface.co/tencent/Hunyuan3D-2) (PBR textures). Automatically splits across 2 GPUs on Kaggle or runs in memory-managed single-GPU mode on Colab T4.
- **Gemini-Compatible MCP:** Exposes stateless Streamable HTTP MCP at `/mcp` via [FastMCP](https://gofastmcp.com/) with 4 tools:
  - `text_to_3d(prompt, name, with_texture, steps, octree_resolution, seed)`
  - `image_to_3d(image_url, name, with_texture, steps, octree_resolution, seed)`
  - `list_models()`
  - `health()`
- **Built-in Mobile 3D Viewer & Direct Downloads:** Every generated `.glb` is served at `/files/<filename>.glb` and viewable on your phone at `/viewer`.

## Option A: 1-Tap Google Colab (Easiest on Phone)
1. Tap **[Open in Colab](https://colab.research.google.com/github/Xcluice/hunyuan3d-mcp/blob/main/colab_3d_mcp.ipynb)**.
2. Confirm GPU is selected (**Runtime → Change runtime type → T4 GPU**).
3. Tap **Runtime → Run all** and copy the printed `https://xxxx.trycloudflare.com/mcp` URL into **Gemini Connectors**.

## Option B: Kaggle Notebooks (30 hrs/week, 2× T4 GPUs)
1. Open [Kaggle Notebooks](https://www.kaggle.com/code) → **New Notebook** → **File → Import Notebook → GitHub** → enter `https://github.com/Xcluice/hunyuan3d-mcp` and select `kaggle_3d_mcp.ipynb`.
2. In **Session options**, set **Accelerator** to **GPU T4 x2** and turn **Internet** **On**.
3. Run **Cell 1**, **Cell 2**, and **Cell 3**, then copy the printed `/mcp` URL into **Gemini Connectors**.
