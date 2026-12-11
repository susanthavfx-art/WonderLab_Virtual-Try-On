# 👗 WonderLab — Live Virtual Try-On

Real-time virtual try-on in the browser — **webcam + AI pose tracking (MediaPipe) + garment overlay**, inspired by Kivicube's Live Try-On. No server, no API keys: everything runs client-side.

🔗 **Live demo:** https://susanthavfx-art.github.io/WonderLab_Virtual-Try-On/

## ✨ Features

- 📷 **Real-time try-on** — MediaPipe Pose Landmarker finds your shoulders & hips; the outfit warps onto you and follows your movement smoothly
- 👗 **Multi-outfit switching** — 4 built-in garments + upload your own (green/white background removal built in)
- 🎚️ **Fit controls** — size & height sliders, flip camera
- 📸 **Snapshot** — save the composited frame as PNG (shortcut: `S`, outfits: `1–4`)
- 🖼 **Photo mode** — no camera? Upload a person photo instead
- 🔗 **Share & embed** — share link with outfit/fit params + ready-made `<iframe>` embed code (Kivicube-style, includes `allow="camera"`)

## 🚀 Run locally

```bash
# any static server works — e.g.
python3 -m http.server 8090
# open http://localhost:8090
```

> Camera access requires a **secure context** (HTTPS or `localhost`).

## 🌐 Deploy on GitHub Pages

Repo **Settings → Pages → Build and deployment → Source: Deploy from a branch → Branch: `main` / `/ (root)`**.

The site is fully static (relative paths only), so it works as a project page out of the box.

## 🧩 Embed it anywhere

```html
<iframe src="https://susanthavfx-art.github.io/WonderLab_Virtual-Try-On/?outfit=0"
        width="720" height="560"
        style="border:0;border-radius:16px;overflow:hidden"
        allow="camera; autoplay"
        title="Live Virtual Try-On"></iframe>
```

## 📁 Structure

```
index.html      — app shell & share modal
style.css       — dark fashion UI theme
app.js          — pose tracking, chroma-key, quad-warp overlay, UI logic
assets/         — built-in garments (green-screen flat-lays)
vendor/         — MediaPipe tasks-vision (wasm + pose_landmarker_full.task), bundled locally
```

## 🔜 Roadmap

- **Phase 2** — free cloud GPU (Kaggle/Colab) + CatVTON generative AI try-on for realistic fabric results

MIT licensed.
