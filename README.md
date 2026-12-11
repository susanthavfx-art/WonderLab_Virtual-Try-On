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

## 🛠️ Troubleshooting

| Status pill | Meaning | Fix |
|---|---|---|
| `Loading AI model…` | 5–9 MB model downloading | Wait — it's one-time (cached afterwards) |
| `Stand in frame…` | AI ready, no person detected | Step back so **shoulders + hips** are in frame |
| `Tracking ✓` | Working! | — |
| `AI failed — tap to retry` | Model/GPU error | **Tap the status pill** to retry (auto-falls back to CPU) |

Still stuck? Open DevTools console (F12) and run:

```js
window.__tryon.report()
```

Paste the JSON output when asking for help.

## ⚡ Live AI Try-On (Decart Lucy VTON) — true real-time generative mode

The overlay mode above is instant and free. For the **"actually wearing it"** look — a generative AI
re-rendering your webcam stream at ~30fps so the garment drapes, wrinkles and moves with you — the app
integrates **Decart's Realtime VTON API**:

1. Create a free account at [platform.decart.ai](https://platform.decart.ai/) (**new accounts get free trial credits**)
2. Create an API key, open the app → **⚡ Live AI Try-On** → paste key → **Save**
3. Tap **⚡ Live AI Try-On** again — your selected outfit is applied to your live stream

Notes:
- Cost: **$0.02 / second** of active session (a built-in session limit — 15/30/60/120s — guards your credits;
  the HUD shows elapsed time and running cost, and the session auto-stops at the limit)
- Switch outfits mid-session — the garment is swapped live via `setImage()` (no reconnect)
- The key is stored in `localStorage` of your browser only. For a multi-user public deployment,
  put a short-lived client-token proxy in front (see Decart's Client Tokens docs)
- Snapshot (`S`) captures the AI output frame when Live AI is active

## 🔗 Try it

Live overlay mode: https://susanthavfx-art.github.io/WonderLab_Virtual-Try-On/
