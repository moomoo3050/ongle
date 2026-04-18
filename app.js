// ─────────────────────────────────────────────────────────
// MediaPipe import (ES module)
// ─────────────────────────────────────────────────────────
import { FaceDetector, FilesetResolver }
  from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.0/+esm';

// ─────────────────────────────────────────────────────────
// CONFIG
// ─────────────────────────────────────────────────────────
const MFN_URL  = 'model/edgeface_s.onnx';
const MP_WASM  = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.0/wasm';
const MP_MODEL = 'https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite';
const DB_NAME  = 'lookalike_db';
const STORE    = 'celebs';

// ─────────────────────────────────────────────────────────
// STATE
// ─────────────────────────────────────────────────────────
let fd          = null;   // FaceDetector instance
let fdMode      = null;   // 'IMAGE' | 'VIDEO' — tracks current running mode
let onnxSession = null;
let db          = null;
let cropData    = null;   // Float32Array ready for MFN
let camStream   = null;
let camRAF      = null;
let modalFile   = null;

// ─────────────────────────────────────────────────────────
// STATUS UI — always shows something, never gets stuck
// ─────────────────────────────────────────────────────────
function setBadge(id, state, text) {
  const el = document.getElementById(id);
  el.className = 'model-badge badge-' + state;
  el.textContent = text;
}
function showError(msg) {
  const b = document.getElementById('error-banner');
  b.textContent = msg;
  b.style.display = 'block';
}

// ─────────────────────────────────────────────────────────
// IndexedDB
// ─────────────────────────────────────────────────────────
function initDB() {
  return new Promise((ok, fail) => {
    const r = indexedDB.open(DB_NAME, 1);
    r.onupgradeneeded = e => e.target.result.createObjectStore(STORE, { keyPath: 'name' });
    r.onsuccess = e => { db = e.target.result; ok(); };
    r.onerror   = e => fail(e.target.error);
  });
}
const tx = (mode) => db.transaction(STORE, mode).objectStore(STORE);
function dbPut(rec)    { return new Promise((ok,fail) => { const r=tx('readwrite').put(rec); r.onsuccess=ok; r.onerror=e=>fail(e.target.error); }); }
function dbGetAll()    { return new Promise((ok,fail) => { const r=tx('readonly').getAll(); r.onsuccess=()=>ok(r.result); r.onerror=e=>fail(e.target.error); }); }
function dbDelete(key) { return new Promise((ok,fail) => { const r=tx('readwrite').delete(key); r.onsuccess=ok; r.onerror=e=>fail(e.target.error); }); }

// ─────────────────────────────────────────────────────────
// MODEL LOADING
// ─────────────────────────────────────────────────────────
async function loadModels() {
  // 1. MediaPipe FaceDetector
  setBadge('status-face', 'loading', '로딩중');
  try {
    const vision = await FilesetResolver.forVisionTasks(MP_WASM);
    fd = await FaceDetector.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: MP_MODEL,
        delegate: 'CPU'   // GPU can fail on file:// or some browsers
      },
      runningMode: 'IMAGE'
    });
    fdMode = 'IMAGE';
    setBadge('status-face', 'ready', '준비됨');
  } catch(e) {
    setBadge('status-face', 'error', '오류');
    //showError('FaceDetector 로드 실패: ' + e.message);
    console.error('[FaceDetector]', e);
  }

  // 2. MFN ONNX (optional — fallback to random if file missing)
  setBadge('status-mfn', 'loading', '로딩중');
  try {
    onnxSession = await ort.InferenceSession.create(MFN_URL, {
      executionProviders: ['wasm'],
      //graphOptimizationLevel: 'all'
    });
    setBadge('status-mfn', 'ready', '준비됨');
  } catch(e) {
    onnxSession = null;
    setBadge('status-mfn', 'error', '없음');
    console.warn('[onnx] 파일 없음 — 랜덤 임베딩으로 대체:', e.message);
  }
}

// ─────────────────────────────────────────────────────────
// SQUARE CROP — expand shorter side symmetrically
// ─────────────────────────────────────────────────────────
function squareCrop(x1, y1, x2, y2, W, H) {
  let bw = x2 - x1, bh = y2 - y1;
  if (bw < bh) { const d = (bh-bw)/2; x1-=d; x2+=d; }
  else         { const d = (bw-bh)/2; y1-=d; y2+=d; }
  x1 = Math.max(0,x1); y1 = Math.max(0,y1);
  x2 = Math.min(W,x2); y2 = Math.min(H,y2);
  return { sx:x1, sy:y1, size: Math.min(x2-x1, y2-y1) };
}

// ─────────────────────────────────────────────────────────
// FACE DETECT — switches running mode as needed, returns bbox or null
// ─────────────────────────────────────────────────────────
async function ensureMode(mode) {
  if (fdMode !== mode) {
    await fd.setOptions({ runningMode: mode });
    fdMode = mode;
  }
}

// Returns { x1,y1,x2,y2 } in source pixel coords, or null
async function detectFace(source, isVideo) {
  if (!fd) return null;
  try {
    if (isVideo) {
      await ensureMode('VIDEO');
      const res = fd.detectForVideo(source, performance.now());
      if (!res.detections?.length) return null;
      const b = res.detections[0].boundingBox;
      return { x1:b.originX, y1:b.originY, x2:b.originX+b.width, y2:b.originY+b.height };
    } else {
      await ensureMode('IMAGE');
      const res = fd.detect(source);
      if (!res.detections?.length) return null;
      const b = res.detections[0].boundingBox;
      return { x1:b.originX, y1:b.originY, x2:b.originX+b.width, y2:b.originY+b.height };
    }
  } catch(e) {
    console.warn('[detectFace]', e);
    return null;
  }
}

// ─────────────────────────────────────────────────────────
// CROP IMAGE → 112×112 Float32Array
// ─────────────────────────────────────────────────────────
async function cropToFloat32(imgEl, bbox, outCanvas) {
  const W = imgEl.naturalWidth  || imgEl.width;
  const H = imgEl.naturalHeight || imgEl.height;
  const { sx, sy, size } = squareCrop(bbox.x1, bbox.y1, bbox.x2, bbox.y2, W, H);
  outCanvas.width = 112; outCanvas.height = 112;
  const ctx = outCanvas.getContext('2d');
  ctx.drawImage(imgEl, sx, sy, size, size, 0, 0, 112, 112);
  const { data } = ctx.getImageData(0, 0, 112, 112);
  const f32 = new Float32Array(3*112*112);
  for (let i=0; i<112*112; i++) {
    f32[i]           = (data[i*4]   - 127.5) / 128;
    f32[i+112*112]   = (data[i*4+1] - 127.5) / 128;
    f32[i+2*112*112] = (data[i*4+2] - 127.5) / 128;
  }
  return f32;
}

// ─────────────────────────────────────────────────────────
// EMBEDDING
// ─────────────────────────────────────────────────────────
function l2norm(v) {
  let n=0; for (let i=0;i<v.length;i++) n+=v[i]*v[i]; n=Math.sqrt(n);
  const o=new Float32Array(v.length); for (let i=0;i<v.length;i++) o[i]=v[i]/n; return o;
}
async function embed(f32) {
  if (!onnxSession) {
    const r=new Float32Array(512); for(let i=0;i<512;i++) r[i]=Math.random()*2-1; return l2norm(r);
  }
  const t = new ort.Tensor('float32', f32, [1,3,112,112]);
  const out = await onnxSession.run({'data': t});
  return l2norm(new Float32Array(out[Object.keys(out)[0]].data));
}

// ─────────────────────────────────────────────────────────
// DB SEARCH
// ─────────────────────────────────────────────────────────
async function searchDB(q) {
  const recs = await dbGetAll();
  return recs
    .map(r => { const ref=new Float32Array(r.embedding); let d=0; for(let i=0;i<q.length;i++) d+=q[i]*ref[i]; return {name:r.name,thumb:r.thumb,sim:d}; })
    .sort((a,b)=>b.sim-a.sim).slice(0,3);
}

// ─────────────────────────────────────────────────────────
// LOAD IMAGE FILE → HTMLImageElement
// ─────────────────────────────────────────────────────────
function loadImg(file) {
  return new Promise(ok => { const i=new Image(); i.onload=()=>ok(i); i.src=URL.createObjectURL(file); });
}

// ─────────────────────────────────────────────────────────
// FIND PAGE
// ─────────────────────────────────────────────────────────
async function processImage(imgEl) {
  document.getElementById('input-thumb').src = imgEl.src;
  document.getElementById('input-section').style.display  = 'none';
  document.getElementById('preview-section').style.display = 'block';
  document.getElementById('detect-status').textContent = '얼굴 감지 중…';
  document.getElementById('analyze-btn').disabled = true;
  cropData = null;
  showR('empty');

  try {
    const bbox = await detectFace(imgEl, false);
    if (!bbox) { document.getElementById('detect-status').textContent = '얼굴을 찾지 못했습니다. 정면 사진을 사용해주세요.'; return; }
    cropData = await cropToFloat32(imgEl, bbox, document.getElementById('crop-canvas'));
    document.getElementById('detect-status').textContent = '얼굴 감지 완료 ✓';
    document.getElementById('analyze-btn').disabled = false;
  } catch(e) {
    document.getElementById('detect-status').textContent = '오류: ' + e.message;
    console.error(e);
  }
}

function handleFileInput(e) { const f=e.target.files[0]; if(f) loadImg(f).then(processImage); }
function onDragOver(e)  { e.preventDefault(); document.getElementById('upload-zone').classList.add('drag-over'); }
function onDragLeave()  { document.getElementById('upload-zone').classList.remove('drag-over'); }
function onDrop(e) {
  e.preventDefault(); onDragLeave();
  const f=e.dataTransfer.files[0];
  if(f && f.type.startsWith('image/')) loadImg(f).then(processImage);
}

// ─────────────────────────────────────────────────────────
// WEBCAM
// Overlay strategy:
//   video CSS: width=100%, height=100%, object-fit=fill
//   → video pixel space == display pixel space (no letterbox)
//   canvas pixel dims = video.videoWidth × video.videoHeight
//   → strokeRect coords from MediaPipe are used directly, no scaling needed
//
// MediaPipe VIDEO mode mirrors coords horizontally in some browsers.
// We mirror the canvas with CSS transform:scaleX(-1) to match.
// ─────────────────────────────────────────────────────────
async function startWebcam() {
  try {
    camStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user' } });
    const vid = document.getElementById('webcam-video');
    vid.srcObject = camStream;
    document.getElementById('webcam-idle').style.display   = 'none';
    document.getElementById('webcam-active').style.display = 'block';
    await new Promise(ok => vid.addEventListener('loadeddata', ok, { once: true }));
    runOverlay();
  } catch(e) {
    showToast('웹캠 권한이 필요합니다');
  }
}

async function runOverlay() {
  const vid = document.getElementById('webcam-video');
  const cnv = document.getElementById('webcam-canvas');
  const ctx = cnv.getContext('2d');

  await ensureMode('VIDEO');

  function tick() {
    if (!camStream) return;

    // sync canvas pixel buffer to video pixel dimensions
    if (cnv.width !== vid.videoWidth || cnv.height !== vid.videoHeight) {
      cnv.width  = vid.videoWidth  || 640;
      cnv.height = vid.videoHeight || 480;
    }
    ctx.clearRect(0, 0, cnv.width, cnv.height);

    if (fd && vid.readyState >= 2 && vid.videoWidth > 0) {
      try {
        const res = fd.detectForVideo(vid, performance.now());
        if (res.detections?.length) {
          const b = res.detections[0].boundingBox;
          const { sx, sy, size } = squareCrop(
            b.originX, b.originY,
            b.originX + b.width, b.originY + b.height,
            vid.videoWidth, vid.videoHeight
          );
          ctx.strokeStyle = 'rgba(232,255,90,0.9)';
          ctx.lineWidth   = 2;
          ctx.strokeRect(sx, sy, size, size);
        }
      } catch(_) {}
    }
    camRAF = requestAnimationFrame(tick);
  }
  tick();
}

async function captureWebcam() {
  const vid = document.getElementById('webcam-video');
  const tmp = document.createElement('canvas');
  tmp.width = vid.videoWidth; tmp.height = vid.videoHeight;
  tmp.getContext('2d').drawImage(vid, 0, 0);
  stopWebcam();
  const img = new Image();
  img.onload = () => processImage(img);
  img.src = tmp.toDataURL('image/jpeg', 0.92);
}

function stopWebcam() {
  if (camRAF)    { cancelAnimationFrame(camRAF); camRAF = null; }
  if (camStream) { camStream.getTracks().forEach(t=>t.stop()); camStream = null; }
  document.getElementById('webcam-idle').style.display   = 'block';
  document.getElementById('webcam-active').style.display = 'none';
}

// ─────────────────────────────────────────────────────────
// ANALYSIS
// ─────────────────────────────────────────────────────────
async function runAnalysis() {
  if (!cropData) return;
  const recs = await dbGetAll();
  if (!recs.length) { showR('nodb'); return; }
  showR('loading');
  document.getElementById('analyze-btn').disabled = true;
  try {
    const emb  = await embed(cropData);
    const tops = await searchDB(emb);
    renderResults(tops);
    showR('content');
  } catch(e) {
    showToast('분석 오류: ' + e.message);
    document.getElementById('analyze-btn').disabled = false;
    showR('empty');
  }
}

function showR(s) {
  const map = { empty:'r-empty', loading:'r-loading', content:'r-content', nodb:'r-nodb' };
  Object.entries(map).forEach(([k,id]) => {
    const el = document.getElementById(id);
    const show = k === s;
    el.style.display = show ? (k==='loading'||k==='nodb' ? 'flex' : 'block') : 'none';
  });
}

function renderResults(tops) {
  const c = document.getElementById('result-cards');
  c.innerHTML = '';
  tops.forEach((r,i) => {
    const pct = Math.round(Math.min(100, Math.max(0, ((r.sim+1)/2)*100)));
    const d = document.createElement('div');
    d.className = 'result-card' + (i===0?' rank-1':'');
    d.style.animationDelay = (i*.07)+'s';
    d.innerHTML = `<div class="rank-badge">${i+1}</div><img class="result-thumb" src="${r.thumb}"><div class="result-info"><div class="result-name">${r.name}</div><div class="result-score-row"><div class="result-bar-bg"><div class="result-bar" style="width:${pct}%"></div></div><div class="result-pct">${pct}%</div></div></div>`;
    c.appendChild(d);
  });
}

function resetFind() {
  cropData = null;
  document.getElementById('input-section').style.display   = 'block';
  document.getElementById('preview-section').style.display = 'none';
  document.getElementById('file-input').value = '';
  showR('empty');
  stopWebcam();
}

// ─────────────────────────────────────────────────────────
// REGISTER PAGE
// ─────────────────────────────────────────────────────────
function openModal() {
  document.getElementById('modal-overlay').classList.add('open');
  document.getElementById('modal-name').value = '';
  document.getElementById('modal-preview-img').style.display = 'none';
  document.getElementById('modal-upload-hint').style.display = 'block';
  document.getElementById('modal-log').style.display = 'none';
  document.getElementById('modal-btn').disabled = false;
  modalFile = null;
}
function closeModal()    { document.getElementById('modal-overlay').classList.remove('open'); }
function closeModalBg(e) { if(e.target.id==='modal-overlay') closeModal(); }

function handleModalFile(e) {
  modalFile = e.target.files[0]; if(!modalFile) return;
  const img = document.getElementById('modal-preview-img');
  img.src = URL.createObjectURL(modalFile);
  img.style.display = 'block';
  document.getElementById('modal-upload-hint').style.display = 'none';
}

function setLog(id, text, cls) {
  const el = document.getElementById(id);
  el.textContent = text; el.className = 'log-line'+(cls?' '+cls:'');
}

async function registerCeleb() {
  const name = document.getElementById('modal-name').value.trim();
  if (!name)      { showToast('이름을 입력해주세요'); return; }
  if (!modalFile) { showToast('사진을 선택해주세요'); return; }

  document.getElementById('modal-log').style.display = 'block';
  document.getElementById('modal-btn').disabled = true;
  setLog('log-detect','⏳ 얼굴 감지 중…');
  setLog('log-embed', '⏳ 임베딩 대기');
  setLog('log-save',  '⏳ 저장 대기');

  try {
    const img  = await loadImg(modalFile);
    const bbox = await detectFace(img, false);
    if (!bbox) { setLog('log-detect','❌ 얼굴을 찾지 못했습니다','err'); document.getElementById('modal-btn').disabled=false; return; }
    setLog('log-detect','✓ 얼굴 감지 완료','ok');

    const tmp  = document.createElement('canvas');
    const f32  = await cropToFloat32(img, bbox, tmp);
    setLog('log-embed','⏳ 임베딩 추출 중…');
    const emb  = await embed(f32);
    setLog('log-embed',`✓ ${emb.length}d 완료`,'ok');

    const thumb = tmp.toDataURL('image/jpeg', 0.85);
    setLog('log-save','⏳ 저장 중…');
    await dbPut({ name, thumb, embedding: Array.from(emb) });
    setLog('log-save','✓ 저장 완료','ok');

    await refreshList();
    showToast(name + ' 등록 완료!');
    setTimeout(closeModal, 700);
  } catch(e) {
    showToast('오류: ' + e.message);
    document.getElementById('modal-btn').disabled = false;
    console.error(e);
  }
}

async function refreshList() {
  const recs = await dbGetAll();
  document.getElementById('db-count').textContent = recs.length;
  const list  = document.getElementById('celeb-list');
  const empty = document.getElementById('celeb-empty');
  if (!recs.length) { list.innerHTML=''; list.appendChild(empty); return; }
  list.innerHTML = '';
  recs.forEach(r => {
    const d = document.createElement('div');
    d.className = 'celeb-item';
    d.innerHTML = `<img class="celeb-thumb" src="${r.thumb}"><div class="celeb-info"><div class="celeb-name">${r.name}</div><div class="celeb-meta">${r.embedding.length}d · IndexedDB</div></div><button class="btn-danger" onclick="window._del('${r.name}')">삭제</button>`;
    list.appendChild(d);
  });
}

async function deleteCeleb(name) { await dbDelete(name); await refreshList(); showToast(name+' 삭제됨'); }

// ─────────────────────────────────────────────────────────
// NAVIGATION
// ─────────────────────────────────────────────────────────
function switchPage(p) {
  document.querySelectorAll('.page,.nav-item,.bnav-item').forEach(el=>el.classList.remove('active'));
  document.getElementById('page-'+p).classList.add('active');
  const n=document.getElementById('nav-'+p);     if(n) n.classList.add('active');
  const b=document.getElementById('bnav-'+p);    if(b) b.classList.add('active');
}

// ─────────────────────────────────────────────────────────
// TOAST
// ─────────────────────────────────────────────────────────
let _tt;
function showToast(msg) {
  const t=document.getElementById('toast');
  t.textContent=msg; t.classList.add('show');
  clearTimeout(_tt); _tt=setTimeout(()=>t.classList.remove('show'),2500);
}

// ─────────────────────────────────────────────────────────
// EXPOSE to inline onclick= (type=module scope isolation)
// ─────────────────────────────────────────────────────────
Object.assign(window, {
  switchPage, openModal, closeModal, closeModalBg,
  handleFileInput, onDragOver, onDragLeave, onDrop,
  startWebcam, captureWebcam, stopWebcam,
  runAnalysis, resetFind,
  handleModalFile, registerCeleb,
  _del: deleteCeleb,
});

// ─────────────────────────────────────────────────────────
// INIT
// ─────────────────────────────────────────────────────────
(async () => {
  await initDB();
  await refreshList();
  await loadModels();
})();