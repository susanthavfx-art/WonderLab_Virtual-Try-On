/* ============================================================
   Live Try-On v3 — webcam overlay + Decart Lucy VTON live AI
   MediaPipe Pose Landmarker + quad-warp garment overlay
   + real-time generative try-on via Decart Realtime API
   ============================================================ */

const $ = (id) => document.getElementById(id);
const clamp = (v,a,b)=>Math.min(b,Math.max(a,v));
const lerp  = (a,b,t)=>a+(b-a)*t;
const dist  = (a,b)=>Math.hypot(b.x-a.x,b.y-a.y);
const mid   = (a,b)=>({x:(a.x+b.x)/2,y:(a.y+b.y)/2});
const norm  = (v)=>{const l=Math.hypot(v.x,v.y)||1;return {x:v.x/l,y:v.y/l};};

function loadImage(src){
  return new Promise((res,rej)=>{const i=new Image();i.onload=()=>res(i);i.onerror=()=>rej(new Error('img '+src));i.src=src;});
}

/* ---------------- config ---------------- */
const BUILTIN = [
  { name:'Red T-Shirt',   src:'assets/tshirt-red.png',    key:'green', wf:1.70, lenF:0.05, bwF:0.85, srcTop:0.00 },
  { name:'Navy Dress',    src:'assets/dress-navy.png',    key:'green', wf:1.35, lenF:0.60, bwF:1.00, srcTop:0.00 },
  { name:'Yellow Hoodie', src:'assets/hoodie-yellow.png', key:'green', wf:1.80, lenF:0.10, bwF:0.85, srcTop:0.24 },
  { name:'Striped Shirt', src:'assets/shirt-striped.png', key:'green', wf:1.70, lenF:0.08, bwF:0.90, srcTop:0.00 },
];
const MODEL_LITE = './vendor/pose_landmarker_lite.task';
const MODEL_FULL = './vendor/pose_landmarker_full.task';
const INIT_TIMEOUT_MS = 45000;
const DECART_COST_PER_SEC = 0.02;   // realtime standard, 720p

const state = {
  garments: [], selected: 0,
  mode: 'idle',
  stream: null, facing: 'user',
  personImg: null,
  poseVIDEO: null, poseIMAGE: null,
  dispQuad: null,
  alpha: 0, lastPoseT: 0,
  scale: 1, offset: 0, whiteKey: false,
  started: false,
};

let poseState = 'idle';
let lastErr = null;
let visionMod = null, filesetRef = null;
let activeModel = MODEL_LITE, gpuOn = true;
let detectFails = 0, cpuSwitched = false, initTimer = null;

const video = $('video'), view = $('view');
const vctx  = view.getContext('2d');
let lastTs = 0, prevT = performance.now();

/* ---------------- chroma keying + auto crop ---------------- */
function cropToContent(c){
  const w=c.width, h=c.height;
  const x=c.getContext('2d',{willReadFrequently:true});
  const d=x.getImageData(0,0,w,h).data;
  let minx=w, miny=h, maxx=0, maxy=0, found=false;
  for(let y=0;y<h;y++){
    const row=y*w;
    for(let xx=0;xx<w;xx++){
      if(d[(row+xx)*4+3]>16){
        found=true;
        if(xx<minx)minx=xx; if(xx>maxx)maxx=xx;
        if(y<miny)miny=y;   if(y>maxy)maxy=y;
      }
    }
  }
  if(!found || maxx-minx<10 || maxy-miny<10) return c;
  const pad=Math.round(Math.max(4, 0.015*Math.max(maxx-minx, maxy-miny)));
  minx=Math.max(0,minx-pad); miny=Math.max(0,miny-pad);
  maxx=Math.min(w-1,maxx+pad); maxy=Math.min(h-1,maxy+pad);
  const cw=maxx-minx+1, ch=maxy-miny+1;
  if(cw===w && ch===h) return c;
  const out=document.createElement('canvas'); out.width=cw; out.height=ch;
  out.getContext('2d').drawImage(c, minx,miny,cw,ch, 0,0,cw,ch);
  return out;
}
function keyGreen(img){
  const w = img.naturalWidth||img.width, h = img.naturalHeight||img.height;
  const c = document.createElement('canvas'); c.width=w; c.height=h;
  const x = c.getContext('2d',{willReadFrequently:true}); x.drawImage(img,0,0);
  const d = x.getImageData(0,0,w,h), p = d.data;
  for(let i=0;i<p.length;i+=4){
    const r=p[i], g=p[i+1], b=p[i+2];
    const gn = g - Math.max(r,b);
    let a;
    if(gn <= 22) a = 255;
    else if(gn >= 65) a = 0;
    else a = 255*(1-(gn-22)/43);
    if(a>0 && g>Math.max(r,b)) p[i+1]=Math.max(r,b);
    p[i+3]=a;
  }
  x.putImageData(d,0,0);
  return cropToContent(c);
}
function keyWhite(img){
  const w = img.naturalWidth||img.width, h = img.naturalHeight||img.height;
  const c = document.createElement('canvas'); c.width=w; c.height=h;
  const x = c.getContext('2d',{willReadFrequently:true}); x.drawImage(img,0,0);
  const d = x.getImageData(0,0,w,h), p = d.data;
  for(let i=0;i<p.length;i+=4){
    const r=p[i], g=p[i+1], b=p[i+2];
    const lum=(r+g+b)/3, ch=Math.max(r,g,b)-Math.min(r,g,b);
    let a=255;
    if(lum>236 && ch<24) a=0;
    else if(lum>216 && ch<32) a=255*(1-(lum-216)/20);
    p[i+3]=a;
  }
  x.putImageData(d,0,0);
  return cropToContent(c);
}
function srcOf(g){
  if(g.key==='green'){ g._green = g._green || keyGreen(g.original); return g._green; }
  if(state.whiteKey){ g._white = g._white || keyWhite(g.original); return g._white; }
  return g.original;
}
const srcDims = s => s.tagName==='CANVAS' ? [s.width,s.height] : [s.naturalWidth,s.naturalHeight];

function thumbOf(g){
  const s = srcOf(g), [w,h] = srcDims(s), T=150, sc=Math.min(T/w,T/h);
  const c=document.createElement('canvas'); c.width=T; c.height=T;
  c.getContext('2d').drawImage(s,(T-w*sc)/2,(T-h*sc)/2,w*sc,h*sc);
  return c.toDataURL('image/png');
}

/* ---------------- status / toast ---------------- */
let curStatus='';
function setStatus(kind,text){
  if(text===curStatus) return; curStatus=text;
  $('statusText').textContent=text;
  $('status').className='status '+kind;
}
let toastTimer;
function toast(msg){
  const el=$('toast'); el.textContent=msg; el.classList.add('show');
  clearTimeout(toastTimer); toastTimer=setTimeout(()=>el.classList.remove('show'),3600);
}
const hideOverlay = ()=> $('startOverlay').classList.add('hidden');
const showOverlay = ()=> $('startOverlay').classList.remove('hidden');
function refreshBaseStatus(){
  if(poseState==='loading'){ setStatus('load','Loading AI model…'); return; }
  if(poseState==='error'){ return; }
  if(state.started){
    if(state.mode==='photo') setStatus(state.dispQuad?'ok':'wait', state.dispQuad?'Photo ready ✓':'Detecting person…');
    else setStatus(state.alpha>0.5?'ok':'wait', state.alpha>0.5?'Tracking ✓':'Stand in frame…');
  } else setStatus('ok','Ready — open camera');
}

/* ---------------- pose model (hardened init) ---------------- */
async function initPose(){
  if(poseState==='loading') return;
  poseState='loading';
  setStatus('load','Loading AI model…');
  clearTimeout(initTimer);
  initTimer=setTimeout(()=>{
    if(poseState==='loading'){
      poseState='error';
      setStatus('err','AI load timed out — tap to retry');
    }
  }, INIT_TIMEOUT_MS);
  try{
    if(!visionMod){
      try{ visionMod = await import('./vendor/vision_bundle.mjs'); }
      catch(e){ visionMod = await import('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs'); }
    }
    if(!filesetRef){
      try{ filesetRef = await visionMod.FilesetResolver.forVisionTasks('./vendor/wasm/'); }
      catch(e){ filesetRef = await visionMod.FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm'); }
    }
    const mk = (mode, delegate, model) => visionMod.PoseLandmarker.createFromOptions(filesetRef, {
      baseOptions:{ modelAssetPath:model, delegate },
      runningMode: mode, numPoses: 1,
    });
    const attempts = [[MODEL_LITE,'GPU'],[MODEL_LITE,'CPU'],[MODEL_FULL,'GPU'],[MODEL_FULL,'CPU']];
    let v=null, err=null;
    for(const [m,d] of attempts){
      try{ v = await mk('VIDEO', d, m); activeModel=m; gpuOn=(d==='GPU'); break; }
      catch(e){ err=e; }
    }
    if(!v) throw err || new Error('could not create pose landmarker');
    state.poseVIDEO = v;
    try{ state.poseIMAGE = await mk('IMAGE', gpuOn?'GPU':'CPU', activeModel); }
    catch(e){ state.poseIMAGE = await mk('IMAGE','CPU', activeModel); }
    clearTimeout(initTimer);
    poseState='ready';
    detectFails=0; cpuSwitched=false;
    setStatus('ok', state.started ? 'Stand in frame…' : 'Ready — open camera');
  }catch(e){
    clearTimeout(initTimer);
    poseState='error'; lastErr=e;
    console.error('pose init failed:', e);
    setStatus('err','AI failed — tap to retry');
    toast('AI model failed: '+String(e && e.message || e).slice(0,90));
  }
}
async function switchToCPU(){
  if(cpuSwitched) return;
  cpuSwitched=true;
  try{
    const mk = (mode) => visionMod.PoseLandmarker.createFromOptions(filesetRef, {
      baseOptions:{ modelAssetPath:activeModel, delegate:'CPU' },
      runningMode: mode, numPoses: 1,
    });
    state.poseVIDEO = await mk('VIDEO');
    state.poseIMAGE = await mk('IMAGE');
    gpuOn=false;
    poseState='ready';
    toast('Switched to CPU compatibility mode');
  }catch(e){
    lastErr=e;
    poseState='error';
    setStatus('err','AI error — tap to retry');
    toast('AI error: '+String(e && e.message || e).slice(0,90));
  }
}

/* ---------------- camera / photo ---------------- */
async function startCamera(){
  if(!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia){
    toast('Camera unavailable here — use photo mode'); $('filePerson').click(); return;
  }
  try{
    state.stream = await navigator.mediaDevices.getUserMedia({
      video:{ facingMode: state.facing, width:{ideal:1280}, height:{ideal:720} }, audio:false });
  }catch(e){
    showOverlay();
    $('startHint').textContent = 'Camera was blocked. Allow camera access, open in a new tab, or try a photo instead.';
    toast('Camera blocked — photo mode still works');
    return;
  }
  video.srcObject = state.stream;
  try{ await video.play(); }catch(e){}
  state.mode='camera'; state.started=true; state.dispQuad=null;
  hideOverlay();
  if(poseState==='ready') setStatus('wait','Stand in frame…');
  else if(poseState==='loading') setStatus('load','Loading AI model…');
}
function stopCamera(){
  if(state.stream){ state.stream.getTracks().forEach(t=>t.stop()); state.stream=null; }
  video.srcObject=null;
}
async function flipCamera(){
  state.facing = state.facing==='user' ? 'environment' : 'user';
  if(state.mode==='camera'){ stopCamera(); await startCamera(); }
  else toast('Start the camera first');
}
function fitPhotoCanvas(){
  const img=state.personImg, maxD=1400;
  const s=Math.min(1, maxD/Math.max(img.naturalWidth,img.naturalHeight));
  view.width  = Math.round(img.naturalWidth*s);
  view.height = Math.round(img.naturalHeight*s);
}
async function startPhotoMode(img){
  if(img) state.personImg = img;
  if(!state.personImg){ $('filePerson').click(); return; }
  stopCamera();
  state.mode='photo'; state.started=true; state.dispQuad=null; state.alpha=0;
  fitPhotoCanvas();
  hideOverlay();
  if(poseState!=='ready'){ toast('AI still loading…'); setStatus('load','Loading AI model…'); return; }
  setStatus('wait','Detecting person…');
  try{
    const res = await state.poseIMAGE.detect(state.personImg);
    applyPose(res, mapPhoto, performance.now());
    if(state.dispQuad) setStatus('ok','Photo ready ✓');
    else { toast('No person found — try another photo'); setStatus('err','No person found'); }
  }catch(e){
    lastErr=e;
    toast('Detection failed: '+String(e && e.message || e).slice(0,80));
    setStatus('err','Detection failed — tap to retry');
  }
}

/* ---------------- pose → garment quad ---------------- */
const mapVideo = p => ({ x:(1-p.x)*view.width, y:p.y*view.height });
const mapPhoto = p => ({ x:p.x*view.width,     y:p.y*view.height });

function reflectPt(p, o, d){
  const px=p.x-o.x, py=p.y-o.y;
  const dot=px*d.x+py*d.y;
  return { x:o.x + 2*d.x*dot - px, y:o.y + 2*d.y*dot - py };
}
function computeQuad(lm, map){
  const g = state.garments[state.selected] || {wf:1.4, lenF:0.1, bwF:0.9};
  const vis = i => !!(lm[i] && (lm[i].visibility==null || lm[i].visibility>0.30));
  if(!vis(11) || !vis(12)) return null;

  const LS=map(lm[11]), RS=map(lm[12]);
  const sAx={x:RS.x-LS.x, y:RS.y-LS.y};
  const W=Math.max(dist(LS,RS),1);
  const sU=norm(sAx);
  let perp=norm({x:-sAx.y, y:sAx.x});
  if(perp.y<0) perp={x:-perp.x, y:-perp.y};

  let LH,RH;
  if(vis(23) && vis(24)){
    LH=map(lm[23]); RH=map(lm[24]);
  } else if(vis(23) || vis(24)){
    const one = map(lm[vis(23)?23:24]);
    const other = reflectPt(one, mid(LS,RS), sU);
    if(vis(23)){ LH=one; RH=other; } else { RH=one; LH=other; }
  } else {
    const sMid=mid(LS,RS);
    const hipMid={x:sMid.x+perp.x*1.35*W, y:sMid.y+perp.y*1.35*W};
    const half=0.42*W;
    LH={x:hipMid.x-sU.x*half, y:hipMid.y-sU.y*half};
    RH={x:hipMid.x+sU.x*half, y:hipMid.y+sU.y*half};
  }
  let hAx={x:RH.x-LH.x, y:RH.y-LH.y};
  if(sAx.x*hAx.x + sAx.y*hAx.y < 0){ const t=LH; LH=RH; RH=t; hAx={x:-hAx.x,y:-hAx.y}; }

  const sMid=mid(LS,RS), hMid=mid(LH,RH);
  const hU=norm(hAx);
  const torsoLen=Math.max(dist(sMid,hMid), 0.9*W);
  const torso=norm({x:hMid.x-sMid.x, y:hMid.y-sMid.y});

  const src = srcOf(g); const [sw,sh] = srcDims(src);
  const destW = state.scale * g.wf * W;
  const aspectH = destW * (sh/Math.max(sw,1)) * 0.95;
  const minH = torsoLen + g.lenF*W;
  const destH = clamp(Math.max(aspectH, minH), 0.8*W, 4*W);

  const topOff = 0.06*W + state.offset*W;
  const topC={x:sMid.x+(-torso.x)*topOff, y:sMid.y+(-torso.y)*topOff};
  const botC={x:topC.x+torso.x*destH, y:topC.y+torso.y*destH};

  const hT=destW/2, hB=destW*(g.bwF||0.9)/2;
  return [
    {x:topC.x-sU.x*hT, y:topC.y-sU.y*hT},
    {x:topC.x+sU.x*hT, y:topC.y+sU.y*hT},
    {x:botC.x+hU.x*hB, y:botC.y+hU.y*hB},
    {x:botC.x-hU.x*hB, y:botC.y-hU.y*hB},
  ];
}
function applyPose(res, map, t){
  const lm = res && res.landmarks && res.landmarks[0];
  if(!lm) return;
  const target = computeQuad(lm, map);
  if(!target) return;
  state.dispQuad = state.dispQuad
    ? state.dispQuad.map((p,i)=>({x:lerp(p.x,target[i].x,0.4), y:lerp(p.y,target[i].y,0.4)}))
    : target;
  state.lastPoseT = t;
}

/* ---------------- warp drawing ---------------- */
function bl(q,u,v){
  const tx=q[0].x+(q[1].x-q[0].x)*u, ty=q[0].y+(q[1].y-q[0].y)*u;
  const bx=q[3].x+(q[2].x-q[3].x)*u, by=q[3].y+(q[2].y-q[3].y)*u;
  return {x:tx+(bx-tx)*v, y:ty+(by-ty)*v};
}
function drawTri(ctx,img,s1,s2,s3,d1,d2,d3){
  const cx=(d1.x+d2.x+d3.x)/3, cy=(d1.y+d2.y+d3.y)/3;
  const ex=p=>{const dx=p.x-cx,dy=p.y-cy,l=Math.hypot(dx,dy)||1;return {x:p.x+dx/l*0.75,y:p.y+dy/l*0.75};};
  const e1=ex(d1),e2=ex(d2),e3=ex(d3);
  const den=s1.x*(s2.y-s3.y)+s2.x*(s3.y-s1.y)+s3.x*(s1.y-s2.y);
  if(Math.abs(den)<1e-7) return;
  const a=(d1.x*(s2.y-s3.y)+d2.x*(s3.y-s1.y)+d3.x*(s1.y-s2.y))/den;
  const b=(d1.y*(s2.y-s3.y)+d2.y*(s3.y-s1.y)+d3.y*(s1.y-s2.y))/den;
  const c=(d1.x*(s3.x-s2.x)+d2.x*(s1.x-s3.x)+d3.x*(s2.x-s1.x))/den;
  const e=(d1.y*(s3.x-s2.x)+d2.y*(s1.x-s3.x)+d3.y*(s2.x-s1.x))/den;
  const f=(d1.x*(s2.x*s3.y-s3.x*s2.y)+d2.x*(s3.x*s1.y-s1.x*s3.y)+d3.x*(s1.x*s2.y-s2.x*s1.y))/den;
  const g=(d1.y*(s2.x*s3.y-s3.x*s2.y)+d2.y*(s3.x*s1.y-s1.x*s3.y)+d3.y*(s1.x*s2.y-s2.x*s1.y))/den;
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(e1.x,e1.y); ctx.lineTo(e2.x,e2.y); ctx.lineTo(e3.x,e3.y); ctx.closePath();
  ctx.clip();
  ctx.transform(a,b,c,e,f,g);
  ctx.drawImage(img,0,0);
  ctx.restore();
}
function warpQuad(ctx,img,sQuad,dQuad){
  const COLS=6, ROWS=8;
  for(let j=0;j<ROWS;j++){
    for(let i=0;i<COLS;i++){
      const u0=i/COLS,u1=(i+1)/COLS,v0=j/ROWS,v1=(j+1)/ROWS;
      const s00=bl(sQuad,u0,v0),s10=bl(sQuad,u1,v0),s11=bl(sQuad,u1,v1),s01=bl(sQuad,u0,v1);
      const d00=bl(dQuad,u0,v0),d10=bl(dQuad,u1,v0),d11=bl(dQuad,u1,v1),d01=bl(dQuad,u0,v1);
      drawTri(ctx,img,s00,s10,s11,d00,d10,d11);
      drawTri(ctx,img,s00,s11,s01,d00,d11,d01);
    }
  }
}
function drawMarkers(ctx,q,a){
  ctx.save();
  ctx.globalAlpha=(a-0.55)/0.45*0.65;
  ctx.strokeStyle='#ffffff'; ctx.lineWidth=2; ctx.lineJoin='round';
  ctx.setLineDash([5,9]);
  ctx.beginPath();
  ctx.moveTo(q[0].x,q[0].y); ctx.lineTo(q[1].x,q[1].y);
  ctx.lineTo(q[2].x,q[2].y); ctx.lineTo(q[3].x,q[3].y); ctx.closePath();
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle='#fff';
  q.forEach(p=>{ctx.beginPath();ctx.arc(p.x,p.y,3,0,7);ctx.fill();});
  ctx.restore();
}

/* ---------------- frame loop ---------------- */
function drawFrame(){
  const W=view.width, H=view.height;
  if(state.mode==='camera' && video.readyState>=2 && video.videoWidth){
    if(view.width!==video.videoWidth){ view.width=video.videoWidth; view.height=video.videoHeight; }
    vctx.save();
    vctx.translate(view.width,0); vctx.scale(-1,1);
    vctx.drawImage(video,0,0,view.width,view.height);
    vctx.restore();
  } else if(state.mode==='photo' && state.personImg){
    vctx.drawImage(state.personImg,0,0,view.width,view.height);
  } else {
    const gr=vctx.createLinearGradient(0,0,W,H);
    gr.addColorStop(0,'#12121e'); gr.addColorStop(1,'#1c1533');
    vctx.fillStyle=gr; vctx.fillRect(0,0,W,H);
    vctx.fillStyle='rgba(255,255,255,.28)'; vctx.font='600 20px system-ui';
    vctx.textAlign='center'; vctx.fillText('Open the camera or upload a photo to start',W/2,H/2);
  }
  const g = state.garments[state.selected];
  if(g && state.dispQuad && state.alpha>0.02){
    const s=srcOf(g), [sw,sh]=srcDims(s);
    const st=(g.srcTop||0)*sh;
    const sQuad=[{x:0,y:st},{x:sw,y:st},{x:sw,y:sh},{x:0,y:sh}];
    vctx.save();
    vctx.globalAlpha=state.alpha;
    warpQuad(vctx,s,sQuad,state.dispQuad);
    vctx.restore();
    if(state.alpha>0.62) drawMarkers(vctx,state.dispQuad,state.alpha);
  }
}
function loop(){
  requestAnimationFrame(loop);
  const now=performance.now();
  const dt=Math.min(0.1,(now-prevT)/1000); prevT=now;

  if(!DECART.active && state.mode==='camera' && poseState==='ready' && state.poseVIDEO
     && video.readyState>=2 && video.videoWidth){
    lastTs=Math.max(now,lastTs+1);
    let res=null;
    try{
      res=state.poseVIDEO.detectForVideo(video,lastTs);
      detectFails=0;
    }catch(e){
      detectFails++;
      lastErr=e;
      if(detectFails===1) console.warn('detectForVideo error:', e);
      if(detectFails>=3 && !cpuSwitched) switchToCPU();
    }
    if(res) applyPose(res,mapVideo,now);
  }

  const seen = state.mode==='photo' ? !!state.dispQuad : (now-state.lastPoseT)<450;
  state.alpha = clamp(state.alpha + (seen? dt/0.15 : -dt/0.5), 0, 1);

  if(state.started && !DECART.active){
    if(poseState==='loading') setStatus('load','Loading AI model…');
    else if(poseState==='error'){ /* keep */ }
    else if(state.alpha>0.5) setStatus('ok', state.mode==='photo' ? 'Photo ready ✓' : 'Tracking ✓');
    else if(state.mode==='camera') setStatus('wait','Stand in frame…');
  }
  drawFrame();
}

/* ============================================================
   ⚡ Live AI — Decart Lucy VTON real-time try-on
   ============================================================ */
const DECART = {
  key:   localStorage.getItem('decart_api_key') || '',
  limit: parseInt(localStorage.getItem('decart_limit') || '30', 10),
  sdk: null, client: null, rt: null, stream: null,
  active: false, connecting: false,
  startedAt: 0, timer: null, sentIdx: -1,
};

function updateKeyUI(){
  const el = $('aiKeyStatus');
  if(DECART.key){
    const k = DECART.key;
    el.textContent = '🔑 ' + (k.length>12 ? k.slice(0,7)+'…'+k.slice(-4) : 'key saved');
    el.classList.add('set');
  } else {
    el.textContent = '🔑 No API key set';
    el.classList.remove('set');
  }
  $('btnLiveAI').classList.toggle('active', DECART.active);
  $('btnLiveAI').textContent = DECART.active ? '■ Stop Live AI' : '⚡ Live AI Try-On';
}
async function loadDecartSDK(){
  if(DECART.sdk) return DECART.sdk;
  try { DECART.sdk = await import('https://esm.sh/@decartai/sdk'); }
  catch(e){ DECART.sdk = await import('https://cdn.jsdelivr.net/npm/@decartai/sdk/+esm'); }
  return DECART.sdk;
}
function garmentPrompt(g){
  const n = ((g && g.name) || '').toLowerCase();
  if(n.includes('dress')) return 'Replace the person\'s current outfit with this dress, worn naturally with realistic fabric drape and fit';
  if(n.includes('hoodie')) return 'Replace the person\'s current top with this hoodie, worn naturally';
  return 'Replace the person\'s current top with this garment, worn naturally with realistic fabric';
}
async function prepGarmentBlob(g){
  const s = srcOf(g);
  const [w,h] = srcDims(s);
  const W = Math.max(w, 512), H = Math.max(h, 512);
  const c = document.createElement('canvas'); c.width=W; c.height=H;
  const x = c.getContext('2d');
  x.fillStyle = '#ffffff'; x.fillRect(0,0,W,H);
  x.drawImage(s, Math.round((W-w)/2), Math.round((H-h)/2));
  return new Promise(res => c.toBlob(res, 'image/png'));
}
async function fetchBalance(){
  try{
    const r = await fetch('https://api.decart.ai/v1/credits', { headers:{ 'x-api-key': DECART.key }});
    if(!r.ok) return null;
    const txt = (await r.text()).trim();
    try{
      const j = JSON.parse(txt);
      if(typeof j === 'number') return j;
      return j.credits ?? j.balance ?? j.remaining ?? j.amount ?? null;
    }catch{ const n = parseFloat(txt); return Number.isFinite(n) ? n : null; }
  }catch(e){ return null; }
}
function openAIModal(){
  $('aiKeyInput').value = DECART.key;
  $('aiLimit').value = String(DECART.limit);
  $('aiModal').hidden = false;
  if(DECART.key){
    $('aiBalance').textContent = 'Balance: checking…';
    fetchBalance().then(b=>{
      $('aiBalance').textContent = b==null ? 'Balance: unavailable (check key/CORS)'
        : 'Balance: '+b+' credits  (≈$'+(b/100).toFixed(2)+')';
    });
  } else $('aiBalance').textContent = 'Balance: —';
}
function updateHud(){
  const el = (Date.now()-DECART.startedAt)/1000;
  $('aiHudTime').textContent = el.toFixed(1)+'s / '+DECART.limit+'s';
  $('aiHudCost').textContent = '$'+(el*DECART_COST_PER_SEC).toFixed(2);
  if(el >= DECART.limit) endLiveAI('limit');
}
async function sendGarmentToAI(idx){
  if(!DECART.rt) return;
  const g = state.garments[idx];
  if(!g) return;
  try{
    const blob = await prepGarmentBlob(g);
    await DECART.rt.setImage(blob, { prompt: garmentPrompt(g), enhance: true });
    DECART.sentIdx = idx;
    toast('⚡ Outfit applied in Live AI: '+g.name);
  }catch(e){
    console.warn('setImage failed', e);
    toast('Could not send garment: '+String(e && e.message || e).slice(0,70));
  }
}
async function startLiveAI(){
  if(DECART.active || DECART.connecting) return;
  if(!DECART.key){ openAIModal(); toast('Add your Decart API key first (free credits inside)'); return; }
  DECART.connecting = true;
  updateKeyUI();
  stopCamera();
  hideOverlay();
  setStatus('load','Connecting Live AI…');
  let sdk;
  try{
    sdk = await loadDecartSDK();
  }catch(e){
    DECART.connecting=false; updateKeyUI();
    toast('SDK failed to load — check connection');
    if(state.started) startCamera();
    return;
  }
  try{
    const model = sdk.models.realtime('lucy-vton-latest');
    DECART.stream = await navigator.mediaDevices.getUserMedia({
      video:{ facingMode:'user', frameRate: model.fps || 25, width: model.width || 1280, height: model.height || 720 },
      audio:false,
    });
    DECART.client = sdk.createDecartClient({ apiKey: DECART.key });
    const g0 = state.garments[state.selected];
    DECART.rt = await DECART.client.realtime.connect(DECART.stream, {
      model, mirror:'auto',
      initialState:{ prompt:{ text: garmentPrompt(g0), enhance:true } },
      onRemoteStream:(rs)=>{
        const v = $('aiOut');
        v.srcObject = rs;
        v.classList.add('show');
        v.play().catch(()=>{});
        $('aiHud').classList.add('show');
      },
      onDisconnect:(reason)=>{
        if(DECART.active) endLiveAI('disconnect:'+reason);
      },
      onError:(err)=>{
        console.warn('Live AI error:', err);
        if(!DECART.active) toast('Live AI: '+String(err && err.message || err).slice(0,90));
      },
    });
    // push current garment
    if(g0){
      const blob = await prepGarmentBlob(g0);
      try{ await DECART.rt.setImage(blob, { prompt: garmentPrompt(g0), enhance:true }); DECART.sentIdx = state.selected; }
      catch(e){ console.warn('initial setImage failed', e); }
    }
    DECART.connecting = false;
    DECART.active = true;
    DECART.startedAt = Date.now();
    clearInterval(DECART.timer);
    DECART.timer = setInterval(updateHud, 250);
    updateHud();
    setStatus('ok','⚡ Live AI active');
    toast('⚡ Live AI connected — you are wearing it in real time!');
  }catch(e){
    console.error('Live AI connect failed:', e);
    DECART.connecting = false;
    cleanupLiveAI();
    const msg = String(e && e.message || e);
    if(/401|403|unauthor|api.?key|forbidden|auth/i.test(msg)) toast('API key rejected — double-check your key');
    else toast('Live AI failed: '+msg.slice(0,100));
    curStatus='';
    refreshBaseStatus();
    if(state.started) startCamera();
    else showOverlay();
  }
}
function cleanupLiveAI(){
  clearInterval(DECART.timer); DECART.timer=null;
  try{ DECART.rt && DECART.rt.disconnect(); }catch(e){}
  try{ DECART.stream && DECART.stream.getTracks().forEach(t=>t.stop()); }catch(e){}
  const v=$('aiOut'); try{ v.pause(); }catch(e){} v.srcObject=null; v.classList.remove('show');
  $('aiHud').classList.remove('show');
  DECART.active=false; DECART.rt=null; DECART.stream=null;
  DECART.startedAt=0; DECART.sentIdx=-1;
  updateKeyUI();
}
function endLiveAI(reason){
  if(!DECART.active && !DECART.connecting) return;
  const el = DECART.startedAt ? (Date.now()-DECART.startedAt)/1000 : 0;
  cleanupLiveAI();
  if(el > 0.4){
    toast('⚡ Live AI stopped — '+el.toFixed(1)+'s used · $'+(el*DECART_COST_PER_SEC).toFixed(2)+
      (reason==='limit' ? ' (session limit)' : ''));
  }
  curStatus='';
  refreshBaseStatus();
  if(state.started) startCamera();
  else showOverlay();
}

/* ---------------- outfits rail ---------------- */
function renderThumbs(){
  const box=$('thumbs'); box.innerHTML='';
  state.garments.forEach((g,i)=>{
    const b=document.createElement('button');
    b.className='thumb'+(i===state.selected?' active':'');
    b.title=g.name;
    const im=document.createElement('img'); im.alt=g.name; im.src=thumbOf(g);
    b.appendChild(im);
    b.onclick=()=>selectGarment(i);
    box.appendChild(b);
  });
  const add=document.createElement('label');
  add.className='thumb add'; add.title='Add your own garment';
  add.innerHTML='＋<input type="file" accept="image/*" hidden>';
  add.querySelector('input').onchange=e=>{ addGarment(e.target.files[0]); e.target.value=''; };
  box.appendChild(add);
}
function selectGarment(i){
  if(i<0||i>=state.garments.length) return;
  state.selected=i;
  [...$('thumbs').children].forEach((el,idx)=>el.classList.toggle('active',idx===i));
  // live AI: push new garment without reconnecting
  if(DECART.active && DECART.rt && DECART.sentIdx!==i) sendGarmentToAI(i);
}
function addGarment(file){
  if(!file) return;
  const url=URL.createObjectURL(file);
  loadImage(url).then(img=>{
    URL.revokeObjectURL(url);
    state.garments.push({
      name:file.name.replace(/\.[^.]+$/,'').slice(0,24) || 'Custom',
      original:img, key:'none', wf:1.4, lenF:0.10, bwF:0.9, srcTop:0,
    });
    renderThumbs();
    selectGarment(state.garments.length-1);
    toast('Garment added — white bg? tick “Remove white bg”');
  }).catch(()=>toast('Could not load that image'));
}

/* ---------------- snapshot / share ---------------- */
function doSnapshot(){
  const capture = (DECART.active && $('aiOut').videoWidth) ? $('aiOut') : view;
  const c=document.createElement('canvas');
  c.width = capture.videoWidth || capture.width;
  c.height = capture.videoHeight || capture.height;
  c.getContext('2d').drawImage(capture,0,0,c.width,c.height);
  c.toBlob(b=>{
    if(!b) return;
    const a=document.createElement('a');
    a.href=URL.createObjectURL(b); a.download='live-tryon.png'; a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),4000);
    toast('Snapshot saved 📷');
  },'image/png');
}
function buildLink(){
  const u=new URL(location.href); u.search='';
  u.searchParams.set('outfit',state.selected);
  if(Math.abs(state.scale-1)>0.001) u.searchParams.set('scale',state.scale.toFixed(2));
  return u.toString();
}
async function copyText(text){
  try{ await navigator.clipboard.writeText(text); }
  catch(e){
    const ta=document.createElement('textarea'); ta.value=text;
    document.body.appendChild(ta); ta.select(); document.execCommand('copy'); ta.remove();
  }
  toast('Copied ✓');
}
function openShare(){
  $('shareLink').value=buildLink();
  $('embedCode').value=
    `<iframe src="${buildLink()}" width="720" height="560" `+
    `style="border:0;border-radius:16px;overflow:hidden" `+
    `allow="camera; autoplay" title="Live Virtual Try-On"></iframe>`;
  $('shareModal').hidden=false;
}

/* ---------------- events ---------------- */
$('btnStartCam').onclick   = ()=>startCamera();
$('btnStartPhoto').onclick = ()=>{ if(state.personImg) startPhotoMode(); else $('filePerson').click(); };
$('btnFull').onclick       = ()=>window.open(location.href,'_blank','noopener');
$('btnCamMode').onclick    = ()=>{ if(DECART.active){toast('Stop Live AI first');return;} if(state.mode==='camera'){toast('Camera already on');return;} startCamera(); };
$('btnPhotoMode').onclick  = ()=>{ if(DECART.active){toast('Stop Live AI first');return;} if(state.personImg) startPhotoMode(); else $('filePerson').click(); };
$('btnFlip').onclick       = flipCamera;
$('btnSnapshot').onclick   = doSnapshot;
$('btnShare').onclick      = openShare;
$('shareClose').onclick    = ()=>{$('shareModal').hidden=true;};
$('shareModal').onclick    = e=>{ if(e.target===$('shareModal')) $('shareModal').hidden=true; };
$('copyLink').onclick      = ()=>copyText($('shareLink').value);
$('copyEmbed').onclick     = ()=>copyText($('embedCode').value);
$('status').onclick        = ()=>{ if(poseState==='error') initPose(); };

// Live AI events
$('btnLiveAI').onclick  = ()=>{ DECART.active ? endLiveAI('user') : startLiveAI(); };
$('btnStopAI').onclick  = ()=>endLiveAI('user');
$('aiKeyStatus').onclick = openAIModal;
$('aiClose').onclick    = ()=>{$('aiModal').hidden=true;};
$('aiModal').onclick    = e=>{ if(e.target===$('aiModal')) $('aiModal').hidden=true; };
$('aiKeySave').onclick  = ()=>{
  const v = $('aiKeyInput').value.trim();
  if(!v){ toast('Paste a key first'); return; }
  DECART.key = v;
  localStorage.setItem('decart_api_key', v);
  updateKeyUI();
  toast('Key saved (stored in this browser only)');
  openAIModal();
};
$('aiKeyClear').onclick = ()=>{
  DECART.key='';
  localStorage.removeItem('decart_api_key');
  updateKeyUI();
  $('aiKeyInput').value='';
  $('aiBalance').textContent='Balance: —';
  toast('Key removed');
};
$('aiLimit').onchange = e=>{
  DECART.limit = parseInt(e.target.value,10)||30;
  localStorage.setItem('decart_limit', String(DECART.limit));
};

$('fileGarment').onchange = e=>{ addGarment(e.target.files[0]); e.target.value=''; };
$('filePerson').onchange  = e=>{
  const f=e.target.files[0]; e.target.value='';
  if(!f) return;
  const url=URL.createObjectURL(f);
  loadImage(url).then(img=>{ URL.revokeObjectURL(url); startPhotoMode(img); })
    .catch(()=>toast('Could not load that photo'));
};
$('scale').oninput = e=>{
  state.scale=parseFloat(e.target.value);
  $('scaleVal').textContent=state.scale.toFixed(2)+'×';
};
$('offset').oninput = e=>{
  state.offset=parseFloat(e.target.value);
  $('offsetVal').textContent=(state.offset>0?'+':'')+state.offset.toFixed(2);
};
$('whiteKey').onchange = e=>{
  state.whiteKey=e.target.checked;
  renderThumbs();
  toast(state.whiteKey?'White background removal ON':'Background removal OFF');
};
window.addEventListener('keydown',e=>{
  if(e.key==='Escape'){ $('shareModal').hidden=true; $('aiModal').hidden=true; }
  const n=parseInt(e.key,10);
  if(n>=1 && n<=state.garments.length && !e.metaKey && !e.ctrlKey) selectGarment(n-1);
  if(e.key==='s' && !e.metaKey && !e.ctrlKey && state.started && !DECART.active) doSnapshot();
});

/* ---------------- init ---------------- */
(async function init(){
  const params=new URLSearchParams(location.search);
  const sc=parseFloat(params.get('scale'));
  if(sc){ state.scale=clamp(sc,0.7,1.6); $('scale').value=state.scale;
          $('scaleVal').textContent=state.scale.toFixed(2)+'×'; }
  let want=parseInt(params.get('outfit'),10); if(isNaN(want)) want=0;

  setStatus('load','Loading outfits…');
  try{
    state.garments = await Promise.all(BUILTIN.map(async b=>({...b, original: await loadImage(b.src)})));
  }catch(e){
    setStatus('err','Outfit images failed to load');
  }
  renderThumbs();
  selectGarment(clamp(want,0,Math.max(state.garments.length-1,0)));
  updateKeyUI();

  initPose();

  window.__tryon = {
    get poseState(){ return poseState; },
    get lastError(){ return lastErr && (lastErr.message||String(lastErr)); },
    get model(){ return activeModel + (gpuOn?' +GPU':' +CPU'); },
    get tracking(){ return state.alpha>0.5; },
    get liveAI(){ return DECART.active; },
    report(){ return JSON.stringify({
      poseState, model:activeModel+(gpuOn?' GPU':' CPU'),
      tracking:this.tracking, mode:state.started?state.mode:'not-started',
      liveAI:DECART.active, hasKey:!!DECART.key,
      lastError:this.lastError, ua:navigator.userAgent.slice(0,80)
    }); }
  };

  loop();
})();
