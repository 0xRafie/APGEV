// Two languages, Indonesian (default) and English, shared by every page (17 Nov guidance: a language switch next to
// the theme switch). Load it in <head> without defer, so the page text is swapped before the first paint.
//   Static text: the Indonesian stays in the HTML; the English sits in data-en (innerHTML) or data-en-<attr>
//   (e.g. data-en-aria-label, data-en-content). Script text: T('Indonesian', 'English').
//   Choice: ?lang=en|id in the URL wins, then localStorage 'bs-lang', then Indonesian.
//   A switch fires the window event 'langchange' so pages re-render their script text.
(function () {
  const KEY = 'bs-lang', q = new URLSearchParams(location.search).get('lang');
  let lang = q === 'en' || q === 'id' ? q : (localStorage.getItem(KEY) === 'en' ? 'en' : 'id');
  if (q === 'en' || q === 'id') localStorage.setItem(KEY, q);
  document.documentElement.lang = lang;

  const T = (id, en) => (lang === 'en' ? en : id);

  // Messages written by the detection server (web/app.py, code/pipeline.py) and the static sample files: the API
  // answers in Indonesian, so the page translates the known ones and leaves anything else as it came.
  const SERVER = [
    [/^Kotak area tidak valid\.$/, 'Invalid area box.'],
    [/^Kotak area terlalu kecil\. Tarik kotak yang mencakup ujung plate\.$/, 'Area box too small. Draw a box that covers the plate tips.'],
    [/^Citra contoh tidak ditemukan\.$/, 'Sample image not found.'],
    [/^Terlalu banyak deteksi dari alamat ini\. Coba lagi beberapa menit lagi\.$/, 'Too many detections from this address. Try again in a few minutes.'],
    [/^Server sedang sibuk memproses citra lain\. Coba lagi sebentar lagi\.$/, 'The server is busy with another image. Try again shortly.'],
    [/^Berkas lebih dari 15 MB\. Unggah citra yang lebih kecil\.$/, 'File larger than 15 MB. Upload a smaller image.'],
    [/^Citra terlalu besar \((\d+) × (\d+)\)\. Batasnya (\d+) piksel per sisi dan 25 juta piksel\.$/, 'Image too large ($1 × $2). The limit is $3 pixels per side and 25 million pixels.'],
    [/^Citra terlalu besar\. Batasnya 25 juta piksel\.$/, 'Image too large. The limit is 25 million pixels.'],
    [/^Berkas tidak dapat dibaca sebagai citra\. Unggah satu citra PNG atau JPEG\.$/, 'The file cannot be read as an image. Upload one PNG or JPEG image.'],
    [/^Format (\S+) tidak didukung\. Unggah citra PNG atau JPEG\.$/, 'Format $1 is not supported. Upload a PNG or JPEG image.'],
    [/^Pilih citra contoh atau unggah satu citra\.$/, 'Choose a sample image or upload one image.'],
    [/^Server menjawab (\d+)\.$/, 'The server answered $1.'],
    [/^Crop dari crop_mask PBD5K\.$/, 'Crop from the PBD5K crop_mask.'],
    [/^Citra sudah berupa crop sel\.$/, 'The image is already a cell crop.'],
    [/^Area dari kotak yang ditarik\.$/, 'Area from the drawn box.'],
    [/^Tanpa kotak area: seluruh citra diperlakukan sebagai crop sel\. Hasil paling andal bila kotak hanya mencakup ujung plate\.$/,
      'No area box: the whole image is treated as a cell crop. Results are most reliable when the box covers only the plate tips.'],
    [/^syarat jumlah anoda = katoda \+ 1 tidak terpenuhi \((\d+) anoda, (\d+) katoda\)$/, 'the count rule anodes = cathodes + 1 does not hold ($1 anodes, $2 cathodes)'],
  ];
  const server = (s) => {
    if (lang !== 'en' || typeof s !== 'string') return s;
    for (const [re, en] of SERVER) if (re.test(s)) return s.replace(re, en);
    return s;
  };

  function apply(rootEl = document) {
    rootEl.querySelectorAll('[data-en]').forEach((el) => {
      if (el.dataset.id === undefined) el.dataset.id = el.innerHTML;
      el.innerHTML = lang === 'en' ? el.dataset.en : el.dataset.id;
    });
    rootEl.querySelectorAll('*').forEach((el) => {
      for (const a of [...el.attributes]) {
        if (!a.name.startsWith('data-en-')) continue;
        const name = a.name.slice(8), keep = 'data-id-' + name;
        if (!el.hasAttribute(keep)) el.setAttribute(keep, el.getAttribute(name) ?? '');
        el.setAttribute(name, lang === 'en' ? a.value : el.getAttribute(keep));
      }
    });
    document.querySelectorAll('.lang button').forEach((b) => b.setAttribute('aria-pressed', b.dataset.lang === lang));
  }

  function set(next) {
    if (next === lang) return;
    lang = next; localStorage.setItem(KEY, lang); document.documentElement.lang = lang;
    if (new URLSearchParams(location.search).has('lang')) {       // keep a shared ?lang= link in step with the switch
      const u = new URL(location.href); u.searchParams.set('lang', lang); history.replaceState(history.state, '', u);
    }
    apply(); dispatchEvent(new CustomEvent('langchange', { detail: lang }));
  }

  // the switch: <div class="lang" role="group"><button data-lang="id">ID</button><button data-lang="en">EN</button></div>
  document.addEventListener('click', (e) => { const b = e.target.closest('.lang button[data-lang]'); if (b) set(b.dataset.lang); });
  // the head runs before the body exists: swap the text as soon as the DOM is parsed, before scripts at the end run
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', () => apply(), { once: true });
  else apply();

  window.I18N = { get lang() { return lang; }, T, set, apply, server };
  window.T = T;
})();
