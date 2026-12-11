/* ============================================================
   Live Try-On — real-time webcam virtual try-on
   MediaPipe Pose Landmarker + quad-warp garment overlay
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
  { name:'Red T-Shirt',   src:'assets/tshirt-red.png',    key:'green', wf:1.45, lenF:0.16, srcTop:0.00 },
  { name:'Navy Dress',    src:'assets/dress-navy.png',    key:'green', wf:1.12, lenF:0.55, srcTop:0.00 },
  { name:'Yellow Hoodie', src:'assets/hoodie-yellow.png', key:'green', wf:1.55, lenF:0.24, srcTop:0.24 },
  { name:'Striped Shirt', src:'assets/shirt-striped.png', key:'green', wf:1.55, lenF:0.18, srcTop:0.00 },
];

const state = {
  garments: [], selected: 0,
  mode: 'idle',              // idle | camera | photo
  stream: null, facing: 'user',
  personImg: null,
  poseVIDEO: null, poseIMAGE: null,
  dispQuad: null,            // smoothed dest quad [TL,TR,BR,BL]
  alpha: 0, lastPoseT: 0,
  scale: 1, offset: 0, whiteKey: false,
  started: false,
};

const video = $('video'), view = $('view');
const vctx  = view.getContext('2d');
let lastTs = 0, prevT = performance.now();
let visionMod = null, filesetRef = null, cpuFallback = false;

/* ---------------- chroma keying ---------------- */
function keyGreen(img){
  const w = img.naturalWidth||img.width, h = img.naturalHeight||img.height;
  const c = document.createElement('canvas'); c.width=w; c.height=h;
  const x = c.getContext('2d'); x.drawImage(img,0,0);
  const d = x.getImageData(0,0,w,h), p = d.data;
  for(let i=0;i<p.length;i+=4){
    const r=p[i], g=p[i+1], b=p[i+2];
    const gn = g - Math.max(r,b);            // green dominance
    let a;
    if(gn <= 22) a = 255;
    else if(gn >= 65) a = 0;
    else a = 255*(1-(gn-22)/43);
    if(a>0 && g>Math.max(r,b)) p[i+1]=Math.max(r,b);  // despill
    p[i+3]=a;
  }
  x.putImageData(d,0,0);
  return c;
}
function keyWhite(img){
  const w = img.naturalWidth||img.width, h = img.naturalHeight||img.height;
  const c = document.createElement('canvas'); c.width=w; c.height=h;
  const x = c.getContext('2d'); x.drawImage(img,0,0);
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
  return c;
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
  clearTimeout(toastTimer); toastTimer=setTimeout(()=>el.classList.remove('show'),2800);
}
const hideOverlay = ()=> $('startOverlay').classList.add('hidden');
const showOverlay = ()=> $('startOverlay').classList.remove('hidden');

/* ---------------- pose model ---------------- */
async function initPose(){
  setStatus('load','Loading AI model…');
  try{ visionMod = await import('./vendor/vision_bundle.mjs'); }
  catch(e){ visionMod = await import('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs'); }
  try{ filesetRef = await visionMod.FilesetResolver.forVisionTasks('./vendor/wasm/'); }
  catch(e){ filesetRef = await visionMod.FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm'); }
  const mk = async (mode, delegate) => visionMod.PoseLandmarker.createFromOptions(filesetRef, {
    baseOptions:{ modelAssetPath:'./vendor/pose_landmarker_full.task', delegate },
    runningMode: mode, numPoses: 1,
  });
  try{ state.poseVIDEO = await mk('VIDEO','GPU'); }
  catch(e){ state.poseVIDEO = await mk('VIDEO','CPU'); }
  try{ state.poseIMAGE = await mk('IMAGE','GPU'); }
  catch(e){ state.poseIMAGE = await mk('IMAGE','CPU'); }
  if(!state.started) setStatus('ok','Ready — open camera');
}
async function videoPoseToCPU(){
  if(cpuFallback || !visionMod || !filesetRef) return;
  cpuFallback = true;
  try{
    state.poseVIDEO = await visionMod.PoseLandmarker.createFromOptions(filesetRef, {
      baseOptions:{ modelAssetPath:'./vendor/pose_landmarker_full.task', delegate:'CPU' },
      runningMode:'VIDEO', numPoses:1,
    });
    toast('Switched to compatibility mode');
  }catch(e){}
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
  setStatus('wait','Stand in frame…');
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
  setStatus('wait','Detecting person…');
  if(!state.poseIMAGE){ toast('AI still loading…'); return; }
  try{
    const res = await state.poseIMAGE.detect(state.personImg);
    applyPose(res, mapPhoto, performance.now());
    if(state.dispQuad) setStatus('ok','Photo ready ✓');
    else { toast('No person found — try another photo'); setStatus('err','No person found'); }
  }catch(e){ toast('Detection failed'); setStatus('err','Detection failed'); }
}

/* ---------------- pose → garment quad ---------------- */
const mapVideo = p => ({ x:(1-p.x)*view.width, y:p.y*view.height });   // mirrored selfie view
const mapPhoto = p => ({ x:p.x*view.width,     y:p.y*view.height });

function computeQuad(lm, map){
  const g = state.garments[state.selected] || {wf:1.3, lenF:0.15};
  let LS=map(lm[11]), RS=map(lm[12]), LH=map(lm[23]), RH=map(lm[24]);
  let sAx={x:RS.x-LS.x, y:RS.y-LS.y};
  let hAx={x:RH.x-LH.x, y:RH.y-LH.y};
  if(sAx.x*hAx.x + sAx.y*hAx.y < 0){ const t=LH; LH=RH; RH=t; hAx={x:-hAx.x,y:-hAx.y}; }
  const sMid=mid(LS,RS), hMid=mid(LH,RH);
  const W=Math.max(dist(LS,RS),1);
  const sU=norm(sAx), hU=norm(hAx);
  const torso=norm({x:hMid.x-sMid.x, y:hMid.y-sMid.y});
  const up={x:-torso.x, y:-torso.y};
  const k = state.scale * g.wf;
  const topOff = 0.08*W + state.offset*W;
  const botOff = g.lenF*W + state.offset*W;
  const topC={x:sMid.x+up.x*topOff, y:sMid.y+up.y*topOff};
  const botC={x:hMid.x+torso.x*botOff, y:hMid.y+torso.y*botOff};
  const hT=k*W/2, hB=k*W*0.9/2;
  return [
    {x:topC.x-sU.x*hT, y:topC.y-sU.y*hT},   // TL
    {x:topC.x+sU.x*hT, y:topC.y+sU.y*hT},   // TR
    {x:botC.x+hU.x*hB, y:botC.y+hU.y*hB},   // BR
    {x:botC.x-hU.x*hB, y:botC.y-hU.y*hB},   // BL
  ];
}
function applyPose(res, map, t){
  const lm = res && res.landmarks && res.landmarks[0];
  if(!lm) return;
  const ok = [11,12,23,24].every(i => (lm[i].visibility==null ? 1 : lm[i].visibility) > 0.35);
  if(!ok) return;
  const target = computeQuad(lm, map);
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

  if(state.mode==='camera' && state.poseVIDEO && video.readyState>=2 && video.videoWidth){
    lastTs=Math.max(now,lastTs+1);
    let res=null;
    try{ res=state.poseVIDEO.detectForVideo(video,lastTs); }
    catch(e){ videoPoseToCPU(); }
    if(res) applyPose(res,mapVideo,now);
  }

  const seen = state.mode==='photo' ? !!state.dispQuad : (now-state.lastPoseT)<450;
  state.alpha = clamp(state.alpha + (seen? dt/0.15 : -dt/0.5), 0, 1);

  if(state.started){
    if(state.alpha>0.5) setStatus('ok', state.mode==='photo' ? 'Photo ready ✓' : 'Tracking ✓');
    else if(state.mode==='camera') setStatus('wait','Stand in frame…');
  }
  drawFrame();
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
}
function addGarment(file){
  if(!file) return;
  const url=URL.createObjectURL(file);
  loadImage(url).then(img=>{
    URL.revokeObjectURL(url);
    state.garments.push({
      name:file.name.replace(/\.[^.]+$/,'').slice(0,24) || 'Custom',
      original:img, key:'none', wf:1.3, lenF:0.16, srcTop:0,
    });
    renderThumbs();
    selectGarment(state.garments.length-1);
    toast('Garment added — tip: use a white bg + tick “Remove white bg”');
  }).catch(()=>toast('Could not load that image'));
}

/* ---------------- snapshot / share ---------------- */
function doSnapshot(){
  view.toBlob(b=>{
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
$('btnCamMode').onclick    = ()=>{ if(state.mode==='camera'){toast('Camera already on');return;} startCamera(); };
$('btnPhotoMode').onclick  = ()=>{ if(state.personImg) startPhotoMode(); else $('filePerson').click(); };
$('btnFlip').onclick       = flipCamera;
$('btnSnapshot').onclick   = doSnapshot;
$('btnShare').onclick      = openShare;
$('shareClose').onclick    = ()=>{$('shareModal').hidden=true;};
$('shareModal').onclick    = e=>{ if(e.target===$('shareModal')) $('shareModal').hidden=true; };
$('copyLink').onclick      = ()=>copyText($('shareLink').value);
$('copyEmbed').onclick     = ()=>copyText($('embedCode').value);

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
  const n=parseInt(e.key,10);
  if(n>=1 && n<=state.garments.length && !e.metaKey && !e.ctrlKey) selectGarment(n-1);
  if(e.key==='s' && !e.metaKey && !e.ctrlKey && state.started) doSnapshot();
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
  selectGarment(clamp(want,0,state.garments.length-1));
  if(!state.started) setStatus('load','Loading AI model…');

  initPose().catch(e=>{
    console.error(e);
    setStatus('err','AI model failed to load');
    toast('AI model failed — check your connection');
  });

  loop();
})();
