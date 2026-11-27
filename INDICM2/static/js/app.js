// IndicSent-M — Interactive Frontend Logic

const emojis = ['😂', '💀', '🔥', '🎭', '😎', '🤔', '✨', '🧠', '💯', '🚀', '😤', '👀'];
const emojiLayer = document.getElementById('floatingEmojis');

function spawnEmoji() {
  const el = document.createElement('div');
  el.className = 'float-emoji';
  el.textContent = emojis[Math.floor(Math.random() * emojis.length)];
  el.style.left = Math.random() * 100 + 'vw';
  el.style.fontSize = (1.1 + Math.random() * 1.4) + 'rem';
  el.style.animationDuration = (10 + Math.random() * 10) + 's';
  emojiLayer.appendChild(el);
  setTimeout(() => el.remove(), 20000);
}
setInterval(spawnEmoji, 900);
for (let i = 0; i < 12; i++) spawnEmoji();

const textInput = document.getElementById('textInput');
const charCount = document.getElementById('charCount');
const dropZone = document.getElementById('dropZone');
const dropEmpty = document.getElementById('dropEmpty');
const fileInput = document.getElementById('fileInput');
const previewImg = document.getElementById('previewImg');
const clearImgBtn = document.getElementById('clearImgBtn');
const sampleBtn = document.getElementById('sampleBtn');
const analyzeBtn = document.getElementById('analyzeBtn');
const btnLabel = document.getElementById('btnLabel');
const btnSpinner = document.getElementById('btnSpinner');

let uploadedFile = null;
let usingSample = false;

textInput.addEventListener('input', () => {
  charCount.textContent = `${textInput.value.length} / 500`;
});

dropZone.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', (e) => {
  if (e.target.files[0]) handleFile(e.target.files[0]);
});

dropZone.addEventListener('dragover', (e) => {
  e.preventDefault();
  dropZone.classList.add('drag-over');
});
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
dropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropZone.classList.remove('drag-over');
  if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
});

function handleFile(file) {
  if (!file.type.startsWith('image/')) return;
  uploadedFile = file;
  usingSample = false;
  const reader = new FileReader();
  reader.onload = (ev) => showPreview(ev.target.result);
  reader.readAsDataURL(file);
}

function showPreview(src) {
  previewImg.src = src;
  previewImg.style.display = 'block';
  dropEmpty.style.display = 'none';
  clearImgBtn.style.display = 'inline-block';
}

clearImgBtn.addEventListener('click', () => {
  uploadedFile = null;
  usingSample = false;
  fileInput.value = '';
  previewImg.src = '';
  previewImg.style.display = 'none';
  dropEmpty.style.display = 'block';
  clearImgBtn.style.display = 'none';
});

sampleBtn.addEventListener('click', () => {
  usingSample = true;
  uploadedFile = null;
  textInput.value = "When your code finally runs without errors and it's 2 AM!";
  charCount.textContent = `${textInput.value.length} / 500`;
  showPreview('/dataset/3_tile_MEME.jpg');
});

analyzeBtn.addEventListener('click', async () => {
  const text = textInput.value.trim();
  if (!text && !uploadedFile && !usingSample) {
    alert('Please enter a meme caption or upload an image first.');
    return;
  }

  analyzeBtn.disabled = true;
  btnLabel.style.display = 'none';
  btnSpinner.style.display = 'inline-block';

  try {
    const fd = new FormData();
    if (text) fd.append('text', text);
    if (uploadedFile) fd.append('image', uploadedFile);
    else if (usingSample) fd.append('sample_image', 'sample_meme');

    const res = await fetch('/predict', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Prediction failed');
    renderResult(data);
  } catch (err) {
    alert(err.message);
  } finally {
    analyzeBtn.disabled = false;
    btnLabel.style.display = 'inline';
    btnSpinner.style.display = 'none';
  }
});

const verdictMeta = {
  positive: { emoji: '😂', label: 'POSITIVE', cls: 'pos', chip: 'chipPos', activeCls: 'active-pos',
              note: 'Wholesome, funny, or upbeat energy detected across text & visual cues.' },
  neutral:  { emoji: '😐', label: 'NEUTRAL',  cls: 'neu', chip: 'chipNeu', activeCls: 'active-neu',
              note: 'Factual, literal, or antimeme-style content with balanced polarity.' },
  negative: { emoji: '💀', label: 'NEGATIVE', cls: 'neg', chip: 'chipNeg', activeCls: 'active-neg',
              note: 'Critical, dark, sarcastic, or frustrated sentiment detected.' }
};

function renderResult(data) {
  document.getElementById('resultPlaceholder').style.display = 'none';
  document.getElementById('resultContent').style.display = 'block';

  const meta = verdictMeta[data.sentiment];
  const banner = document.getElementById('verdictBanner');
  banner.className = `verdict-banner ${meta.cls}`;
  document.getElementById('verdictEmoji').textContent = meta.emoji;
  document.getElementById('verdictLabel').textContent = meta.label;
  document.getElementById('verdictNote').textContent = meta.note;
  document.getElementById('engineBadge').textContent = `Engine: ${data.mode}`;

  const pos = Math.round(data.confidence.positive * 100);
  const neu = Math.round(data.confidence.neutral * 100);
  const neg = Math.round(data.confidence.negative * 100);

  document.getElementById('posPct').textContent = `${pos}%`;
  document.getElementById('neuPct').textContent = `${neu}%`;
  document.getElementById('negPct').textContent = `${neg}%`;

  requestAnimationFrame(() => {
    document.getElementById('posBar').style.width = `${pos}%`;
    document.getElementById('neuBar').style.width = `${neu}%`;
    document.getElementById('negBar').style.width = `${neg}%`;
  });

  ['chipPos', 'chipNeu', 'chipNeg'].forEach(id => {
    document.getElementById(id).classList.remove('active-pos', 'active-neu', 'active-neg');
  });
  document.getElementById(meta.chip).classList.add(meta.activeCls);
}

document.getElementById('resetBtn').addEventListener('click', () => {
  document.getElementById('resultContent').style.display = 'none';
  document.getElementById('resultPlaceholder').style.display = 'block';
  ['posBar', 'neuBar', 'negBar'].forEach(id => document.getElementById(id).style.width = '0');
  ['chipPos', 'chipNeu', 'chipNeg'].forEach(id => {
    document.getElementById(id).classList.remove('active-pos', 'active-neu', 'active-neg');
  });
});
