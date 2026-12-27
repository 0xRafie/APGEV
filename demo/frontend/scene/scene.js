// BatterySight scroll story, v6. Y up, metres.
// car (studio) -> X-ray view with drivetrain and floor pack -> glide over the cells -> one cell lifted, lid off,
// stack out, layer by layer, overhang close-up -> into an inline X-ray machine -> the can turns see-through (anodes
// orange, cathodes blue) -> top-down onto the round field over the stack's end -> the real PBD5K radiograph grows out
// of that field and BatterySight's predicted endpoints light up (22 anodes, 21 cathodes; equal to the labels).
// Each step's text is a callout pinned to the scene (makeCallouts).
import * as THREE from 'three';
import { GLTFLoader } from '/static/vendor/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from '/static/vendor/addons/libs/meshopt_decoder.module.js';
import { RoomEnvironment } from '/static/vendor/addons/environments/RoomEnvironment.js';

const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const ease = (t) => t * t * (3 - 2 * t);
const span = (p, a, b) => ease(clamp((p - a) / (b - a)));
const lerp = (a, b, t) => a + (b - a) * t;
const V = (x, y, z) => new THREE.Vector3(x, y, z);
const std = (color, metalness, roughness, extra = {}) => new THREE.MeshStandardMaterial({ color, metalness, roughness, ...extra });

// ---------- materials ----------
const M = {
  tray: std('#4A5058', .75, .42), sill: std('#6B727A', .8, .35), cool: std('#9AA6B0', .85, .3),
  wrap: std('#2D5FA6', .15, .45), can: std('#C3CBD2', .9, .28), term: std('#B9C2CA', .95, .22),
  copper: std('#C8784A', .95, .25), vent: std('#202428', .3, .6), endplate: std('#30353B', .7, .4),
  strap: std('#8E979F', .9, .3), pcb: std('#1F5A3A', .2, .6), hv: std('#E8742A', .1, .5),
  // electrodes: a metal foil with a coating on both faces, the coating stopping short of the foil edge
  graphite: std('#3A3D41', .15, .75), cathodeCoat: std('#1A1C1E', .2, .65),
  foilCu: std('#D08A5C', .95, .2), foilAl: std('#DCE2E7', .95, .18),
  tabCu: std('#D08A5C', .95, .2), tabAl: std('#DCE2E7', .95, .18),     // tabs and lid parts: never tinted
  sep: std('#F4F6F7', 0, .9, { opacity: .5 }),
  // machine
  panel: std('#C8CDD2', .45, .38), frame: std('#3A4047', .6, .4), trim: std('#24282D', .5, .45),
  glass: new THREE.MeshPhysicalMaterial({ color: '#9FB59A', metalness: 0, roughness: .04, opacity: .2, clearcoat: 1 }),
  lead: std('#5C6166', .5, .55), tube: std('#9AA2A9', .85, .28), tubeDark: std('#3B4046', .7, .35),
  cable: std('#111316', .2, .55), roller: std('#AEB5BB', .9, .25), belt: std('#25282B', .1, .8),
  warn: std('#E8B21E', .2, .5), red: std('#C8262B', .2, .4), green: std('#2E9E4F', .2, .4), amber: std('#E89A1E', .2, .4),
  screenFrame: std('#16191C', .4, .4), motor: std('#7D858D', .8, .3), inverter: std('#5A6168', .7, .35),
};
Object.values(M).forEach(m => { m.transparent = true; m.userData.base = m.opacity; });

function ghostMaterial(color) {
  return new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, side: THREE.DoubleSide, blending: THREE.AdditiveBlending,
    uniforms: { uColor: { value: new THREE.Color(color) }, uOpacity: { value: 0 } },
    vertexShader: `varying vec3 vN; varying vec3 vV;
      void main(){ vec4 mv = modelViewMatrix * vec4(position,1.); vN = normalize(normalMatrix * normal); vV = normalize(-mv.xyz); gl_Position = projectionMatrix * mv; }`,
    fragmentShader: `uniform vec3 uColor; uniform float uOpacity; varying vec3 vN; varying vec3 vV;
      void main(){ float f = pow(1. - abs(dot(normalize(vN), normalize(vV))), 2.2); gl_FragColor = vec4(uColor, clamp(f * .9 + .02, 0., 1.) * uOpacity); }`,
  });
}
// X-ray beam: a cone whose glow runs along its axis and shimmers
function beamMaterial() {
  return new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, side: THREE.DoubleSide, blending: THREE.AdditiveBlending,
    uniforms: { uColor: { value: new THREE.Color('#9FD3FF') }, uOpacity: { value: 0 }, uTime: { value: 0 } },
    vertexShader: `varying vec2 vUv; varying vec3 vN; varying vec3 vV;
      void main(){ vUv = uv; vec4 mv = modelViewMatrix * vec4(position,1.); vN = normalize(normalMatrix*normal); vV = normalize(-mv.xyz); gl_Position = projectionMatrix * mv; }`,
    fragmentShader: `uniform vec3 uColor; uniform float uOpacity; uniform float uTime; varying vec2 vUv; varying vec3 vN; varying vec3 vV;
      void main(){
        float edge = pow(1. - abs(dot(normalize(vN), normalize(vV))), 1.5);
        float bands = .65 + .35 * sin(vUv.y * 60. - uTime * 14.);
        float fall = smoothstep(0., .15, vUv.y) * smoothstep(1., .85, vUv.y);
        gl_FragColor = vec4(uColor, (.25 + .75 * edge) * bands * fall * uOpacity); }`,
  });
}

// ---------- battery pack: 5 x 6 modules of 12 prismatic cells (148 x 27 x 95 mm) ----------
const CELL = { t: .027, w: .148, h: .095 }, PER = 12, ROWS = 5, COLS = 6;
function buildPack() {
  const g = new THREE.Group();
  const modLen = PER * (CELL.t + .002) + .03, modW = CELL.w + .016;
  const packL = ROWS * modLen + (ROWS + 1) * .035, packW = COLS * modW + (COLS + 1) * .02;
  const box = (w, h, d, m, x, y, z) => { const o = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), m); o.position.set(x, y, z); g.add(o); return o; };
  box(packL, .012, packW, M.tray, 0, .006, 0);
  box(packL + .06, .07, .05, M.sill, 0, .035, packW / 2 + .025); box(packL + .06, .07, .05, M.sill, 0, .035, -packW / 2 - .025);
  box(.04, .07, packW + .1, M.sill, packL / 2 + .02, .035, 0); box(.04, .07, packW + .1, M.sill, -packL / 2 - .02, .035, 0);
  for (let r = 1; r < ROWS; r++) box(.025, .05, packW, M.tray, -packL / 2 + r * (modLen + .035) + .0175 - .035 / 2, .037, 0);
  box(packL - .02, .006, packW - .02, M.cool, 0, .015, 0);
  const n = ROWS * COLS * PER;
  const cells = new THREE.InstancedMesh(new THREE.BoxGeometry(CELL.t, CELL.h, CELL.w), M.wrap, n);
  const caps = new THREE.InstancedMesh(new THREE.BoxGeometry(CELL.t * .96, .004, CELL.w * .97), M.can, n);
  const terms = new THREE.InstancedMesh(new THREE.CylinderGeometry(.007, .007, .008, 16), M.term, n * 2);
  const vents = new THREE.InstancedMesh(new THREE.CylinderGeometry(.005, .005, .0012, 16), M.vent, n);
  const buses = new THREE.InstancedMesh(new THREE.BoxGeometry(CELL.t * 2 + .004, .002, .018), M.copper, n);
  const m4 = new THREE.Matrix4(), list = [];
  let k = 0, b = 0;
  for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
    const mx = -packL / 2 + .035 + r * (modLen + .035), mz = -packW / 2 + .02 + c * (modW + .02) + modW / 2;
    box(.012, CELL.h + .01, modW, M.endplate, mx + .006, .02 + CELL.h / 2, mz); box(.012, CELL.h + .01, modW, M.endplate, mx + modLen - .006, .02 + CELL.h / 2, mz);
    box(modLen, .006, .004, M.strap, mx + modLen / 2, .02 + CELL.h * .7, mz + modW / 2 - .002); box(modLen, .006, .004, M.strap, mx + modLen / 2, .02 + CELL.h * .7, mz - modW / 2 + .002);
    box(.03, .004, .06, M.pcb, mx + modLen - .03, .02 + CELL.h + .008, mz);
    for (let i = 0; i < PER; i++) {
      const x = mx + .015 + CELL.t / 2 + i * (CELL.t + .002), y = .02 + CELL.h / 2;
      m4.makeTranslation(x, y, mz); cells.setMatrixAt(k, m4);
      m4.makeTranslation(x, y + CELL.h / 2 + .002, mz); caps.setMatrixAt(k, m4);
      m4.makeTranslation(x, y + CELL.h / 2 + .008, mz + CELL.w * .3); terms.setMatrixAt(2 * k, m4);
      m4.makeTranslation(x, y + CELL.h / 2 + .008, mz - CELL.w * .3); terms.setMatrixAt(2 * k + 1, m4);
      m4.makeTranslation(x, y + CELL.h / 2 + .0045, mz); vents.setMatrixAt(k, m4);
      if (i < PER - 1) {   // series busbars alternate sides
        const side = i % 2 === 0 ? 1 : -1;
        m4.makeTranslation(x + (CELL.t + .002) / 2, y + CELL.h / 2 + .0125, mz + side * CELL.w * .3); buses.setMatrixAt(b++, m4);
      }
      list.push({ k, x, y, z: mz, r, c, i });
      k++;
    }
  }
  buses.count = b;
  for (const o of [cells, caps, terms, vents, buses]) g.add(o);
  for (const s of [-1, 1]) {
    const curve = new THREE.CatmullRomCurve3([V(packL / 2 + .04, .05, s * .18), V(packL / 2 + .25, .09, s * .2), V(packL / 2 + .45, .2, s * .12)]);
    g.add(new THREE.Mesh(new THREE.TubeGeometry(curve, 40, .012, 12), M.hv));
  }
  return { g, cells, caps, terms, vents, list, packL, packW };
}

// ---------- drivetrain parts that the X-ray view shows (front and rear drive units, inverter, charge port) ----------
function buildDrivetrain(frontX, rearX) {
  const g = new THREE.Group();
  const unit = (x) => {
    const u = new THREE.Group(); u.position.set(x, .32, 0); g.add(u);
    const motor = new THREE.Mesh(new THREE.CylinderGeometry(.13, .13, .32, 40), M.motor); motor.rotation.x = Math.PI / 2; motor.position.z = .12; u.add(motor);
    const gear = new THREE.Mesh(new THREE.BoxGeometry(.26, .24, .2), M.inverter); gear.position.z = -.12; u.add(gear);
    const inv = new THREE.Mesh(new THREE.BoxGeometry(.3, .07, .26), M.inverter); inv.position.set(0, .16, .04); u.add(inv);
    for (const s of [-1, 1]) { const shaft = new THREE.Mesh(new THREE.CylinderGeometry(.018, .018, .62, 16), M.motor); shaft.rotation.x = Math.PI / 2; shaft.position.z = s * .42; u.add(shaft); }
    return u;
  };
  unit(frontX); unit(rearX);
  const port = new THREE.Mesh(new THREE.BoxGeometry(.08, .06, .03), M.trim); port.position.set(rearX - .25, .72, -.9); g.add(port);
  return g;
}

// ---------- one cell: can, lid with terminals, tabs, and the electrode stack ----------
const NA = 22, NC = 21;          // as in the PBD5K test frame shown at the end; one more anode than cathodes
function buildCell() {
  const g = new THREE.Group();
  const shellMats = [M.wrap.clone(), M.can.clone()];
  const [wrapMat, canMat] = shellMats;
  const wall = (w, h, d, x, y, z) => { const o = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), wrapMat); o.position.set(x, y, z); g.add(o); return o; };
  const T = .0012;   // can walls, open at the top
  const walls = [wall(T, CELL.h, CELL.w, -CELL.t / 2 + T / 2, 0, 0), wall(T, CELL.h, CELL.w, CELL.t / 2 - T / 2, 0, 0),
    wall(CELL.t, CELL.h, T, 0, 0, -CELL.w / 2 + T / 2), wall(CELL.t, CELL.h, T, 0, 0, CELL.w / 2 - T / 2), wall(CELL.t, T, CELL.w, 0, -CELL.h / 2 + T / 2, 0)];
  const lid = new THREE.Group(); lid.position.y = CELL.h / 2; g.add(lid);
  const cap = new THREE.Mesh(new THREE.BoxGeometry(CELL.t * .98, .004, CELL.w * .98), canMat); cap.position.y = .002; lid.add(cap);
  const lidMats = [M.tabCu, M.term, M.trim, M.tabAl, M.vent].map(m => m.clone());     // own copies: they fade in the X-ray view
  const [lCu, lTerm, lTrim, lAl, lVent] = lidMats;
  for (const s of [-1, 1]) {
    const t = new THREE.Mesh(new THREE.CylinderGeometry(.007, .007, .008, 24), s < 0 ? lCu : lTerm); t.position.set(0, .008, s * CELL.w * .3); lid.add(t);
    const seal = new THREE.Mesh(new THREE.CylinderGeometry(.0095, .0095, .0015, 24), lTrim); seal.position.set(0, .0045, s * CELL.w * .3); lid.add(seal);
    const conn = new THREE.Mesh(new THREE.BoxGeometry(.012, .002, .03), s < 0 ? lCu : lAl); conn.position.set(0, -.002, s * CELL.w * .3); lid.add(conn);
  }
  const vent = new THREE.Mesh(new THREE.CylinderGeometry(.006, .006, .0012, 24), lVent); vent.position.y = .0045; lid.add(vent);
  // the stack
  const stack = new THREE.Group(); g.add(stack);
  const N = NA + NC, sheets = [];
  const AW = CELL.w * .9, AH = CELL.h * .84, CW = CELL.w * .86, CH = CELL.h * .8;   // anodes larger on every side: the overhang
  for (let i = 0; i < N; i++) {
    const anode = i % 2 === 0, w = anode ? AW : CW, h = anode ? AH : CH;
    const s = new THREE.Group();
    const foil = new THREE.Mesh(new THREE.BoxGeometry(.0001, h, w), anode ? M.foilCu : M.foilAl); s.add(foil);
    for (const side of [-1, 1]) {   // coating on both faces, leaving a bare foil margin at the top
      const coat = new THREE.Mesh(new THREE.BoxGeometry(.00013, h - .004, w - .002), anode ? M.graphite : M.cathodeCoat);
      coat.position.set(side * .000115, -.002, 0); s.add(coat);
    }
    const tab = new THREE.Mesh(new THREE.BoxGeometry(.0001, .01, .02), anode ? M.tabCu : M.tabAl);
    tab.position.set(0, h / 2 + .005, (anode ? -1 : 1) * CELL.w * .3); s.add(tab);
    s.userData = { i, anode }; stack.add(s); sheets.push(s);
    if (i < N - 1) { const sp = new THREE.Mesh(new THREE.BoxGeometry(.00006, CELL.h * .86, CELL.w * .92), M.sep); sp.userData = { sep: i }; stack.add(sp); sheets.push(sp); }
  }
  return { g, walls, lid, wrapMat, canMat, lidMats, stack, sheets, N, AW, AH, CW, CH };
}

// ---------- inline X-ray inspection machine ----------
// Shielded cabinet on a conveyor, lead curtains at both openings, X-ray tube with its HV cable and collimator at the
// back, a round image intensifier at the front, signal tower, emergency stop, operator panel and monitor.
function buildMachine(tex) {
  const g = new THREE.Group();
  const add = (geo, m, x, y, z, p = g) => { const o = new THREE.Mesh(geo, m); o.position.set(x, y, z); p.add(o); return o; };
  const box = (w, h, d, m, x, y, z, p = g) => add(new THREE.BoxGeometry(w, h, d), m, x, y, z, p);
  // base and feet
  box(1.7, .36, .95, M.panel, 0, .24, 0); box(1.7, .02, .95, M.trim, 0, .43, 0);   // base, open above so the intensifier shows
  for (const x of [-.78, .78]) for (const z of [-.42, .42]) add(new THREE.CylinderGeometry(.03, .04, .06, 16), M.trim, x, .03, z);
  for (const x of [-.83, .83]) box(.04, .3, .95, M.panel, x, .58, 0); box(1.7, .3, .03, M.panel, 0, .58, -.46);
  for (const x of [-.4, .4]) { box(.5, .28, .01, M.panel, x, .24, .478); box(.06, .012, .006, M.trim, x + .18, .33, .485); }   // service doors + handles
  // shielded upper housing with a frame and a lead-glass window
  box(1.7, .86, .04, M.panel, 0, 1.13, -.455); box(1.66, .3, .01, M.glass, 0, .58, .47);
  box(.04, .86, .95, M.panel, -.83, 1.13, 0); box(.04, .86, .95, M.panel, .83, 1.13, 0);
  box(1.7, .06, .95, M.panel, 0, 1.59, 0);
  for (const [w, h, x, y] of [[1.692, .08, 0, .74], [1.692, .08, 0, 1.52], [.076, .86, -.808, 1.13], [.076, .86, .808, 1.13]]) box(w, h, .05, M.frame, x, y, .458);   // inset 4 mm: no shared faces with the panels
  box(1.54, .7, .012, M.glass, 0, 1.13, .45);
  box(.14, .05, .008, M.warn, -.62, 1.52, .485);
  const tri = add(new THREE.CircleGeometry(.018, 3), M.trim, -.66, 1.52, .49); tri.rotation.z = Math.PI / 2;
  // openings with lead curtains (strips) on both ends
  for (const sx of [-1, 1]) for (let i = 0; i < 8; i++) {
    const strip = box(.006, .16, .028, M.lead, sx * .86, .86, -.105 + i * .03); strip.rotation.z = sx * .03;
  }
  // conveyor: belt, rollers, side guides, motor
  box(2.8, .018, .26, M.belt, 0, .775, 0);
  for (let x = -1.35; x <= 1.35; x += .075) { const r = add(new THREE.CylinderGeometry(.016, .016, .28, 16), M.roller, x, .76, 0); r.rotation.x = Math.PI / 2; }
  for (const z of [-.14, .14]) box(2.8, .05, .015, M.frame, 0, .79, z);
  add(new THREE.CylinderGeometry(.045, .045, .12, 24), M.tubeDark, 1.38, .7, .2).rotation.x = Math.PI / 2;
  // X-ray tube above the belt, pointing down: oil-filled housing, bellows end cap, HV cable, collimator
  const tube = new THREE.Group(); tube.position.set(0, 1.36, 0); g.add(tube);
  add(new THREE.CylinderGeometry(.075, .075, .2, 40), M.tube, 0, 0, 0, tube).rotation.z = Math.PI / 2;
  for (let i = 0; i < 4; i++) add(new THREE.TorusGeometry(.068, .006, 8, 40), M.tubeDark, -.11 - i * .012, 0, 0, tube).rotation.y = Math.PI / 2;
  add(new THREE.CylinderGeometry(.06, .06, .02, 40), M.tubeDark, -.16, 0, 0, tube).rotation.z = Math.PI / 2;
  add(new THREE.CylinderGeometry(.03, .035, .05, 32), M.tube, 0, -.095, 0, tube);            // port window
  box(.07, .05, .07, M.tubeDark, 0, -.14, 0, tube);                                           // collimator
  box(.05, .012, .01, M.lead, 0, -.168, -.02, tube); box(.05, .012, .01, M.lead, 0, -.168, .02, tube);
  const hv = new THREE.CatmullRomCurve3([V(-.17, 1.36, 0), V(-.32, 1.42, -.05), V(-.5, 1.52, -.25), V(-.6, 1.6, -.38)]);
  g.add(new THREE.Mesh(new THREE.TubeGeometry(hv, 40, .016, 12), M.cable));
  box(.5, .03, .03, M.frame, -.25, 1.47, 0);                                                   // tube mount
  // image intensifier under the belt, facing up, with its camera below
  const det = new THREE.Group(); det.position.set(0, .6, 0); g.add(det);
  add(new THREE.CylinderGeometry(.14, .14, .14, 48), M.tube, 0, 0, 0, det);
  add(new THREE.CylinderGeometry(.15, .15, .02, 48), M.tubeDark, 0, .075, 0, det);
  const faceMat = new THREE.MeshBasicMaterial({ color: '#0E1A22', transparent: true });
  const face = add(new THREE.CircleGeometry(.128, 48), faceMat, 0, .087, 0, det); face.rotation.x = -Math.PI / 2;
  add(new THREE.CylinderGeometry(.05, .05, .1, 24), M.tubeDark, 0, -.12, 0, det);
  // beam cone from the focal spot down to the intensifier face
  const beamMat = beamMaterial();
  add(new THREE.ConeGeometry(.13, .48, 64, 8, true), beamMat, 0, .93, 0);
  // signal tower, emergency stop, operator panel
  add(new THREE.CylinderGeometry(.008, .008, .2, 12), M.trim, .74, 1.72, -.35);
  const lamps = [M.red.clone(), M.amber.clone(), M.green.clone()];
  lamps.forEach((m, i) => { m.emissive = m.color.clone(); m.emissiveIntensity = 0; add(new THREE.CylinderGeometry(.03, .03, .045, 24), m, .74, 1.84 + i * .047, -.35); });
  add(new THREE.CylinderGeometry(.03, .03, .012, 24), M.warn, -.7, .66, .49).rotation.x = Math.PI / 2;
  add(new THREE.CylinderGeometry(.022, .018, .022, 24), M.red, -.7, .66, .503).rotation.x = Math.PI / 2;
  const panel = new THREE.Group(); panel.position.set(-1.08, 1.0, .25); panel.rotation.y = .5; g.add(panel);
  box(.04, .5, .04, M.frame, 0, -.25, 0, panel); box(.32, .22, .04, M.frame, 0, .08, 0, panel);
  for (let i = 0; i < 6; i++) add(new THREE.CylinderGeometry(.01, .01, .01, 16), i % 3 ? M.trim : M.green, -.1 + (i % 3) * .1, .02 + Math.floor(i / 3) * .06, .025, panel).rotation.x = Math.PI / 2;
  // monitor on an arm
  box(.035, 1.0, .035, M.frame, 1.2, .95, .55); box(.3, .02, .3, M.frame, 1.2, .45, .55);
  const screen = new THREE.Group(); screen.position.set(1.2, 1.55, .6); screen.rotation.y = -.25; g.add(screen);
  box(.66, .46, .035, M.screenFrame, 0, 0, 0, screen);
  const disp = add(new THREE.PlaneGeometry(.62, .42), new THREE.MeshBasicMaterial({ map: tex, toneMapped: false }), 0, 0, .019, screen);
  // a lamp inside the cabinet
  const inner = new THREE.PointLight(0xdbe8ff, 1.2, 2.5); inner.position.set(0, 1.4, 0); g.add(inner);
  return { g, beamMat, lamps, faceMat, inner };
}

// Blueprint labels pinned to 3D points: a dot on the part, a hairline leader, a small caps label (as in Oryzo's
// technical sections). The SVG for dots and leaders is shared per host.
const SVGNS = 'http://www.w3.org/2000/svg';
function makeTag(host, text, kind = '') {
  if (!host.__ann) {
    const layer = document.createElement('div'); layer.className = 'annot'; layer.setAttribute('aria-hidden', 'true');
    const svg = document.createElementNS(SVGNS, 'svg'); layer.appendChild(svg); host.appendChild(layer); host.__ann = svg;
  }
  const el = document.createElement('div');
  el.className = 'cap story-tag ' + kind; el.textContent = text; el.style.opacity = 0;
  const g = document.createElementNS(SVGNS, 'g'); g.setAttribute('class', 'tag-g ' + kind); g.style.opacity = 0;
  const line = document.createElementNS(SVGNS, 'polyline'), dot = document.createElementNS(SVGNS, 'circle');
  dot.setAttribute('r', 3.4); g.append(line, dot); host.__ann.appendChild(g);
  host.appendChild(el); el.__g = g; el.__line = line; el.__dot = dot; return el;
}

// The story's text on Oryzo's grid: a short caps title on the left, the paragraph on the right, the object in the
// middle. Each beat rises in line by line (CSS on .on). The <ol> in the page keeps the text for screen readers.
const el = (tag, cls, parent) => { const e = document.createElement(tag); e.className = cls; parent.appendChild(e); return e; };
function makeBeats(host, captions) {
  const layer = document.createElement('div'); layer.className = 'beats'; layer.setAttribute('aria-hidden', 'true'); host.appendChild(layer);
  return captions.map((li, i) => fillBeat(el('div', 'beat', layer), li, i, captions));
}
// (re)writes one beat from its caption; called again after a language switch (web/static/i18n.js)
function fillBeat(beat, li, i, captions) {
  {
    beat.replaceChildren();
    const head = li.querySelector('b').textContent.trim(), body = li.textContent.trim().slice(head.length).trim();
    const left = el('div', 'beat-l', beat);
    el('div', 'beat-n cap', left).textContent = `${String(i + 1).padStart(2, '0')} / ${String(captions.length).padStart(2, '0')}`;
    const t = el('div', 'beat-t', left);
    head.split(/\s+/).forEach((w, k) => { const o = el('span', 'w', t), x = el('span', '', o); x.textContent = w; x.style.setProperty('--d', `${.08 + k * .05}s`); t.append(' '); });
    el('p', 'beat-b', li.hasAttribute('data-left') ? left : beat).textContent = body;     // data-left: the labels need the right side
    return beat;
  }
}

// Big type moments, behind the canvas, so the car, the cell and the photo pass in front of the letters
function makeBig(host, parts, cls = '') {     // parts: the units that rise one after another (HTML allowed)
  const el = document.createElement('div'); el.className = 'big ' + cls; el.setAttribute('aria-hidden', 'true');
  const words = parts.map((w) => { const o = document.createElement('span'); o.className = 'w'; const x = document.createElement('span'); x.innerHTML = w; o.appendChild(x); el.append(o, ' '); return x; });
  host.appendChild(el); return { el, words };
}

export async function mountScene({ canvas, section, captions, readout, onFallback, data, image }) {
  let renderer;
  try { renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true }); } catch (e) { onFallback(); return; }
  const fullres = new URLSearchParams(location.search).has('fullres');
  // full Retina resolution (thin plates and edges stair-step when upscaled); drops to 1.5x if frames get slow
  let pr = fullres ? devicePixelRatio : Math.min(devicePixelRatio, 2); renderer.setPixelRatio(pr);
  renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.05;
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  const scene = new THREE.Scene();
  scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), .04).texture;
  const camera = new THREE.PerspectiveCamera(30, 1, .005, 80);
  const key = new THREE.DirectionalLight(0xffffff, 1.8); key.position.set(-3, 7, 4); key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048); Object.assign(key.shadow.camera, { left: -4, right: 4, top: 4, bottom: -4, near: 1, far: 20 }); key.shadow.radius = 6;
  scene.add(key);
  const rim = new THREE.DirectionalLight(0xbfd8ff, 1.4); rim.position.set(5, 3, -6); scene.add(rim);
  const fill = new THREE.DirectionalLight(0xffe6cc, .5); fill.position.set(2, 1.5, 6); scene.add(fill);
  // studio floor that only catches the car's shadow
  const floorMat = new THREE.ShadowMaterial({ opacity: .45 });
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(14, 14), floorMat); floor.rotation.x = -Math.PI / 2; floor.receiveShadow = true; scene.add(floor);

  // ---- car ----
  // The sedan: "Tesla 2018 Model 3" by Ameer Studio, CC BY 4.0 (Sketchfab, via Objaverse), badges and plate removed,
  // turned and joined per material in Blender (web/tools/prep_car_glb.py). Paint, glass and metals are set here so
  // they reflect the studio. The concept car with ?car=concept or when the sedan files are missing.
  const qs = new URLSearchParams(location.search);
  const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
  const sedan = qs.get('car') !== 'concept' && (await fetch('/static/media/models/sedan.glb', { method: 'HEAD' }).then(r => r.ok, () => false));
  const gltf = await loader.loadAsync(sedan ? '/static/media/models/sedan.glb' : '/static/media/models/carconcept.glb');
  const meta = sedan ? await fetch('/static/media/models/sedan.json').then(r => r.json(), () => ({})) : {};
  const car = gltf.scene; car.rotation.y = sedan ? (meta.yaw ?? 0) : Math.PI / 2;      // length along x, nose at +x
  const ghosts = [], realMats = new Set(), meshes = [];
  car.traverse(o => { if (o.isMesh) meshes.push(o); });
  const [paintHex, paintMetal, paintRough] = (qs.get('paint') || 'E9E7E2,.15,.3').split(',').map((v, i) => i ? +v : '#' + v.replace('#', ''));   // ?paint=hex,metalness,roughness for review
  const phys = (s, opt) => new THREE.MeshPhysicalMaterial({ map: s.map, color: s.color, emissive: s.emissive, emissiveMap: s.emissiveMap, side: THREE.DoubleSide, ...opt });
  const lacquer = { color: paintHex, metalness: paintMetal, roughness: paintRough, clearcoat: 1, clearcoatRoughness: .03 };
  const KIND = [   // mesh name, material, strength of its X-ray ghost
    [/^primary$/, s => phys(s, { ...lacquer, map: null }), 1],
    [/^primary_00[12]$/, s => phys(s, lacquer), 1],
    [/^glass_/, s => phys(s, { map: null, color: '#0A0F14', roughness: .03, transparent: true, opacity: .62, depthWrite: false, envMapIntensity: .9, side: THREE.FrontSide }), 1],   // one side: the far window's inner face no longer mirrors the studio
    [/^tembus_red/, s => phys(s, { roughness: .04, transparent: true, opacity: s.opacity, depthWrite: false }), 1],     // smoked lenses, front and rear
    [/_rear_light$|^breaklight|^revlight/, s => phys(s, { roughness: .2, emissive: '#FF2A2A', emissiveIntensity: .2 }), 1],
    [/_front_light$|^foglight/, s => phys(s, { color: '#E8EDF2', metalness: 1, roughness: .1, emissive: '#FFFFFF', emissiveIntensity: .1 }), 1],
    [/^indicator_/, s => phys(s, { map: null, color: '#FF9A2E', roughness: .2, emissive: '#FF7A00', emissiveIntensity: .25 }), 1],
    [/^(movsteer_1_0_1|back_chrome_light_0|aluminium_light_0|aluminium2_0|light_pantulan_0|pantulans_0)$/, s => phys(s, { color: '#D8DDE2', metalness: 1, roughness: .14 }), 1],
    [/^mirror_inside/, s => phys(s, { map: null, color: '#FFFFFF', metalness: 1, roughness: .02 }), 1],
    [/^wheels_6$/, s => phys(s, { metalness: .85, roughness: .28, clearcoat: .5 }), 1],
    [/^wheels_[23]$/, s => phys(s, { roughness: .88 }), 1],
    [/^(wheels_[014]|hub_|suspensi)/, s => phys(s, { metalness: .6, roughness: .42 }), 1],
    [/^(Seat_Leather|Putih|movsteer_1_0_0)/, s => phys(s, { color: '#34363A', roughness: .55 }), .35],                                // dark leather
    [/^(belt|satin_red|Carpet|LCDs|texture_Buttons)/, s => phys(s, { roughness: .6 }), .35],
    [/^light_night/, null, 0],
    [/./, s => phys(s, { roughness: .42, clearcoat: .4, clearcoatRoughness: .2 }), 1],     // black trim and the rest
  ];
  for (const o of meshes) {
    if (sedan) {
      const [, make, k] = KIND.find(([re]) => re.test(o.name));
      if (!make) { o.visible = false; continue; }
      o.material = make(o.material); o.userData.ghost = k;
      if (o.material.depthWrite === false) o.renderOrder = 1;
    } else {
      const nm = (o.material && o.material.name) || '';
      if (/license/i.test(o.name) || nm === 'License') { o.visible = false; continue; }
      if (/^PaletteMaterial00[67]$/.test(nm)) { o.material = o.material.clone(); o.material.map = null; o.material.color.set('#E6E9EC'); o.material.metalness = .6; o.material.roughness = .28; o.material.clearcoat = 1; o.material.clearcoatRoughness = .06; }
      if (nm === 'Brake') { o.material = o.material.clone(); o.material.color.set('#6E747A'); }
    }
    o.material.transparent = true; o.castShadow = (o.userData.ghost ?? 1) === 1; realMats.add(o.material);     // the cabin casts no shadow
    const gm = ghostMaterial('#BFE4FF'); gm.userData.k = o.userData.ghost ?? 1;
    const gh = new THREE.Mesh(o.geometry, gm); gh.renderOrder = 2; o.add(gh); ghosts.push(gm);
  }
  const axles = sedan && meta.wheels ? [Math.max(...meta.wheels.x), Math.min(...meta.wheels.x)] : [1.48 - .02, -1.36 + .02];
  realMats.forEach(m => { m.userData.base = m.opacity; if (m.envMapIntensity === 1) m.envMapIntensity = 1.3; });
  const carRoot = new THREE.Group(); carRoot.add(car); scene.add(carRoot);
  car.updateMatrixWorld(true);
  const carBox = new THREE.Box3().setFromObject(car, true), carSize = carBox.getSize(V(0, 0, 0)), carCtr = carBox.getCenter(V(0, 0, 0));
  car.position.set(-carCtr.x, -carBox.min.y, -carCtr.z);
  car.updateMatrixWorld(true);
  const L = carSize.x, W = carSize.z;
  const sx = car.scale.x, ax = axles.map(a => a * sx + car.position.x);

  // ---- pack and drivetrain, seen in the X-ray view ----
  const P = buildPack(); scene.add(P.g);
  const packScale = Math.min((L * .46) / P.packL, (W * .58) / P.packW);
  P.g.scale.setScalar(packScale); P.g.position.set((ax[0] + ax[1]) / 2, .05, 0);
  const drive = buildDrivetrain(ax[0], ax[1]); scene.add(drive);
  const pick = P.list.find(e => e.r === 2 && e.c === 2 && e.i === 6);
  const hide = new THREE.Matrix4().makeScale(0, 0, 0);
  P.cells.setMatrixAt(pick.k, hide); P.caps.setMatrixAt(pick.k, hide); P.vents.setMatrixAt(pick.k, hide);
  P.terms.setMatrixAt(2 * pick.k, hide); P.terms.setMatrixAt(2 * pick.k + 1, hide);
  const pickWorld = V(pick.x, pick.y, pick.z).multiplyScalar(packScale).add(P.g.position);
  const packTop = V(0, P.g.position.y + (.02 + CELL.h) * packScale, 0);

  // ---- the cell and the machine ----
  const C = buildCell(); scene.add(C.g);
  const MACH = V(7, 0, 0);
  const screenCanvas = document.createElement('canvas'); screenCanvas.width = 1024; screenCanvas.height = 694;
  const sctx = screenCanvas.getContext('2d'), stex = new THREE.CanvasTexture(screenCanvas); stex.colorSpace = THREE.SRGBColorSpace;
  const machine = buildMachine(stex); machine.g.position.copy(MACH); scene.add(machine.g);
  const cellAtView = V(0, 2.1, 0), cellInMachine = MACH.clone().add(V(0, .785 + CELL.h / 2, 0)), cellOnBelt = MACH.clone().add(V(-1.25, .785 + CELL.h / 2, 0));

  // the field the detector sees: a round field over the stack's end, where the anode ends pass the cathode ends
  // (the beam is vertical, so the frame looks down on the plate edges; PBD5K frames are round, like this field)
  const RING = { r: .022, z: C.AW / 2 - .01, y: CELL.h / 2 + .007 };
  const ringMat = new THREE.MeshBasicMaterial({ color: '#BFE4FF', transparent: true, opacity: 0, depthTest: false, side: THREE.DoubleSide });
  const ringFill = ringMat.clone(), ringPulse = ringMat.clone();
  const ringG = new THREE.Group(); ringG.position.set(0, RING.y, RING.z); ringG.rotation.x = -Math.PI / 2; C.g.add(ringG);
  ringG.add(new THREE.Mesh(new THREE.RingGeometry(RING.r - .0004, RING.r, 160), ringMat));
  ringG.add(new THREE.Mesh(new THREE.CircleGeometry(RING.r, 96), ringFill));
  const pulse = new THREE.Mesh(new THREE.RingGeometry(RING.r - .0003, RING.r, 160), ringPulse); ringG.add(pulse);
  for (let i = 0; i < 4; i++) {   // ticks on the field edge, as on an intensifier display
    const t = new THREE.Mesh(new THREE.PlaneGeometry(.0004, .004), ringMat); const a = i * Math.PI / 2;
    t.position.set(Math.cos(a) * (RING.r - .002), Math.sin(a) * (RING.r - .002), 0); t.rotation.z = a + Math.PI / 2; ringG.add(t);
  }
  ringG.children.forEach(o => { o.renderOrder = 10; });
  // anodes orange and cathodes blue inside the machine, the colours of the result image
  const ANO = new THREE.Color('#D9824A'), CAT = new THREE.Color('#7FB6D6');
  const panelC0 = M.panel.color.clone(), DIM = new THREE.Color('#1B1F24');
  const tintMats = [[M.graphite, ANO], [M.foilCu, ANO], [M.cathodeCoat, CAT], [M.foilAl, CAT]].map(([m, c]) => ({ m, c, c0: m.color.clone() }));
  function tint(k) {
    for (const { m, c, c0 } of tintMats) { m.color.copy(c0).lerp(c, k); m.emissive.copy(c).multiplyScalar(.6 * k); }
    M.sep.opacity = M.sep.userData.base * (1 - .85 * k);
  }

  // labels for the layer-by-layer stage
  const host = canvas.parentElement;
  const T = window.T || ((id) => id);      // web/static/i18n.js: T('Indonesian', 'English')
  const TAGS = () => ({
    anode: T('Anoda: grafit di atas foil tembaga', 'Anode: graphite on copper foil'), sep: T('Separator', 'Separator'),
    cathode: T('Katoda: lapisan aktif di atas foil aluminium', 'Cathode: active layer on aluminium foil'),
    tabs: T('Tab, dilas ke terminal', 'Tabs, welded to the terminal'),
    an: T('Anoda', 'Anode'), ca: T('Katoda', 'Cathode'), endA: T('Ujung anoda', 'Anode tip'), endC: T('Ujung katoda', 'Cathode tip'),
  });
  const TAG_KIND = { an: 'an', ca: 'ca', endA: 'an', endC: 'ca' };
  const tags = Object.fromEntries(Object.entries(TAGS()).map(([k, text]) => [k, makeTag(host, text, TAG_KIND[k])]));
  const beats = makeBeats(host, captions);
  const BIG = () => [[T('Lihat', 'See'), T('setiap', 'every'), 'plate'],
    [`<i class="a">${T('22 anoda', '22 anodes')}</i>`, `<i class="c">${T('21 katoda', '21 cathodes')}</i>`]];
  const bigs = [makeBig(host, ['APGEV']), makeBig(host, BIG()[0], 'bottom')];
  const bigEnd = makeBig(host, BIG()[1], 'end');
  const rail = document.createElement('div'); rail.className = 'story-rail'; rail.setAttribute('aria-hidden', 'true'); rail.innerHTML = '<i></i>'; host.appendChild(rail);
  const hint = document.createElement('div'); hint.className = 'story-hint cap'; hint.textContent = T('Scroll untuk lanjut', 'Scroll to continue'); host.appendChild(hint);
  addEventListener('langchange', () => {      // the page text is already swapped; rewrite what the scene copied from it
    const t = TAGS(); for (const k in tags) tags[k].textContent = t[k];
    beats.forEach((b, i) => fillBeat(b, captions[i], i, captions));
    const [w1, w2] = BIG(); w1.forEach((w, i) => { bigs[1].words[i].innerHTML = w; }); w2.forEach((w, i) => { bigEnd.words[i].innerHTML = w; });
    hint.textContent = T('Scroll untuk lanjut', 'Scroll to continue');
  });
  section.classList.add('live');
  // the result photo: the real radiograph, grown out of the field ring, on top of a veil over the scene
  const veil = document.createElement('div'); veil.className = 'xr-veil'; host.appendChild(veil);
  const photo = document.createElement('div'); photo.className = 'xr-photo'; photo.setAttribute('aria-hidden', 'true');
  const photoCanvas = document.createElement('canvas'); photoCanvas.width = photoCanvas.height = 1000; photo.appendChild(photoCanvas); host.appendChild(photo);
  const pctx = photoCanvas.getContext('2d');
  const ohLineMat = new THREE.LineBasicMaterial({ color: '#F5F5F5', transparent: true, opacity: 0, depthTest: false });
  const ohLine = new THREE.Line(new THREE.BufferGeometry().setFromPoints([V(0, 0, 0), V(0, 0, 0)]), ohLineMat); ohLine.renderOrder = 9; C.g.add(ohLine);

  // ---- monitor: noise, then the real radiograph builds line by line, then the endpoints ----
  const pts = [...data.anode.map(p => [...p, 1]), ...data.cathode.map(p => [...p, 0])].sort((a, b) => a[1] - b[1]);
  const noise = document.createElement('canvas'); noise.width = noise.height = 256;
  const nctx = noise.getContext('2d'), nimg = nctx.createImageData(256, 256);
  function drawScreen(build, mark, t) {
    const w = screenCanvas.width, h = screenCanvas.height, s = h * .9, ox = (w - s) / 2, oy = (h - s) / 2, cx = w / 2, cy = h / 2;
    sctx.fillStyle = '#04070A'; sctx.fillRect(0, 0, w, h);
    sctx.save(); sctx.beginPath(); sctx.arc(cx, cy, s / 2, 0, Math.PI * 2); sctx.clip();
    // intensifier glow before the image arrives
    const g = sctx.createRadialGradient(cx, cy, 0, cx, cy, s / 2); g.addColorStop(0, '#1C2A33'); g.addColorStop(1, '#070B0E');
    sctx.fillStyle = g; sctx.fillRect(ox, oy, s, s);
    if (build > 0) {   // the image fills in from the top, as the detector reads out
      const yEnd = oy + s * build;
      sctx.save(); sctx.beginPath(); sctx.rect(ox, oy, s, yEnd - oy); sctx.clip();
      sctx.globalAlpha = .35 + .65 * Math.min(1, build * 1.4); sctx.drawImage(image, ox, oy, s, s); sctx.restore();
      if (build < 1) { sctx.fillStyle = 'rgba(159,211,255,.55)'; sctx.fillRect(ox, yEnd - 2, s, 3); }
    }
    // quantum noise, fading as the exposure integrates
    const amt = (1 - build) * .55 + .08;
    for (let i = 0; i < nimg.data.length; i += 4) { const v = Math.random() * 255; nimg.data[i] = nimg.data[i + 1] = nimg.data[i + 2] = v; nimg.data[i + 3] = 255 * amt * Math.random(); }
    nctx.putImageData(nimg, 0, 0); sctx.globalAlpha = 1; sctx.drawImage(noise, ox, oy, s, s);
    const vig = sctx.createRadialGradient(cx, cy, s * .32, cx, cy, s / 2); vig.addColorStop(0, 'rgba(0,0,0,0)'); vig.addColorStop(1, 'rgba(0,0,0,.6)');
    sctx.fillStyle = vig; sctx.fillRect(ox, oy, s, s);
    const lit = Math.round(mark * pts.length); let a = 0, c = 0;
    for (let i = 0; i < lit; i++) {
      const [x, y, an] = pts[i]; an ? a++ : c++;
      const px = ox + x / 1000 * s, py = oy + y / 1000 * s;
      sctx.fillStyle = an ? 'rgba(217,130,74,.35)' : 'rgba(127,182,214,.35)'; sctx.beginPath(); sctx.arc(px, py, 9, 0, Math.PI * 2); sctx.fill();
      sctx.fillStyle = an ? '#D9824A' : '#7FB6D6'; sctx.beginPath(); sctx.arc(px, py, 4, 0, Math.PI * 2); sctx.fill();
    }
    sctx.restore();
    // overlay text, as on an inspection station
    sctx.font = '600 22px "Barlow Semi Condensed", sans-serif'; sctx.fillStyle = '#9FB0BC';
    sctx.fillText('APGEV', 24, 38); sctx.fillText(build >= 1 ? T('CITRA LENGKAP', 'IMAGE COMPLETE') : build > 0 ? T('MEMBACA DETEKTOR', 'READING DETECTOR') : T('MENUNGGU SINAR', 'WAITING FOR BEAM'), 24, 66);
    sctx.fillStyle = '#D9824A'; sctx.fillText(`${T('ANODA', 'ANODES')} ${a}`, 24, h - 58); sctx.fillStyle = '#7FB6D6'; sctx.fillText(`${T('KATODA', 'CATHODES')} ${c}`, 24, h - 28);
    stex.needsUpdate = true;
    return [a, c];
  }

  // the same frame, full size: intensifier glow, readout from the top with noise, then the endpoints
  function drawPhoto(build, mark) {
    const S = 1000;
    const g = pctx.createRadialGradient(S / 2, S / 2, 0, S / 2, S / 2, S / 2); g.addColorStop(0, '#1C2A33'); g.addColorStop(1, '#070B0E');
    pctx.fillStyle = g; pctx.fillRect(0, 0, S, S);
    if (build > 0) {
      pctx.save(); pctx.beginPath(); pctx.rect(0, 0, S, S * build); pctx.clip();
      pctx.globalAlpha = .35 + .65 * Math.min(1, build * 1.4); pctx.drawImage(image, 0, 0, S, S); pctx.restore();
      if (build < 1) { pctx.fillStyle = 'rgba(159,211,255,.6)'; pctx.fillRect(0, S * build - 3, S, 5); }
    }
    pctx.globalAlpha = 1; pctx.drawImage(noise, 0, 0, S, S);      // drawScreen refreshed it this frame
    const lit = Math.round(mark * pts.length);
    for (let i = 0; i < lit; i++) {
      const [x, y, an] = pts[i];
      pctx.fillStyle = an ? 'rgba(217,130,74,.4)' : 'rgba(127,182,214,.4)'; pctx.beginPath(); pctx.arc(x, y, 15, 0, Math.PI * 2); pctx.fill();
      pctx.fillStyle = an ? '#D9824A' : '#7FB6D6'; pctx.beginPath(); pctx.arc(x, y, 6.5, 0, Math.PI * 2); pctx.fill();
    }
  }

  function applyTheme() {
    const light = document.documentElement.dataset.theme === 'light';
    ghosts.forEach(g => { g.uniforms.uColor.value.set(light ? '#1E2A36' : '#BFE4FF'); g.blending = light ? THREE.NormalBlending : THREE.AdditiveBlending; g.needsUpdate = true; });
    machine.beamMat.uniforms.uColor.value.set(light ? '#3E7FA6' : '#9FD3FF'); machine.beamMat.blending = light ? THREE.NormalBlending : THREE.AdditiveBlending; machine.beamMat.needsUpdate = true;
    floorMat.opacity = light ? .22 : .45; ohLineMat.color.set(light ? '#171A20' : '#F5F5F5');
    for (const m of [ringMat, ringFill, ringPulse]) m.color.set(light ? '#1F5F8A' : '#BFE4FF');
  }
  new MutationObserver(applyTheme).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });

  // ---------- timeline: p, camera, target, fov ----------
  // The v4 steps up to the beam switching on keep their timing, scaled by K into [0, .62] (the section grew from
  // 1150vh to 1450vh, so they scroll at the same speed). Then: the close-up through the can (.62-.70), the field the
  // detector sees (.70-.78), and the result photo (.78-1).
  const K = .785, sp = (p, a, b) => span(p, a * K, b * K);
  const cv = cellAtView, cin = cellInMachine;
  const endFace = cin.clone().add(V(0, .026, CELL.w / 2));
  const ringC = cin.clone().add(V(0, RING.y, RING.z));
  const path = [
    [0.00, V(5.6, 1.45, 4.6), V(0, .55, 0), 30],
    [0.07, V(4.4, 2.1, 5.4), V(0, .5, 0), 30],
    [0.14, V(-2.7, 2.7, 4.3), V(.1, .25, 0), 30],
    [0.20, packTop.clone().add(V(-1.0, .32, .55)), packTop.clone().add(V(.1, -.02, -.05)), 40],
    [0.26, packTop.clone().add(V(.35, .3, .5)), packTop.clone().add(V(.2, -.02, -.05)), 40],
    [0.32, cv.clone().add(V(-.12, .16, .62)), cv.clone().add(V(0, .02, 0)), 30],                 // closed cell
    [0.40, cv.clone().add(V(-.1, .2, .62)), cv.clone().add(V(0, .06, 0)), 30],                   // lid off, stack rises
    [0.50, cv.clone().add(V(.03, .19, .6)), cv.clone().add(V(0, .1, 0)), 30],                    // layers spread (43 sheets)
    [0.54, cv.clone().add(V(.03, .19, .6)), cv.clone().add(V(0, .1, 0)), 30],
    [0.64, cv.clone().add(V(.03, .19, .6)), cv.clone().add(V(0, .1, 0)), 30],                    // (overridden by the corner close-up)
    [0.68, MACH.clone().add(V(-2.6, 1.6, 3.1)), MACH.clone().add(V(-.5, .9, 0)), 34],
    [0.76, MACH.clone().add(V(-.15, 1.1, 1.75)), MACH.clone().add(V(0, .95, 0)), 32],
  ].map(([q, c, t, f]) => [q * K, c, t, f]).concat([
    [.62, MACH.clone().add(V(-.08, 1.0, .9)), cin.clone(), 30],                                  // through the lead glass
    [.665, endFace.clone().add(V(.002, .016, .085)), endFace.clone(), 30],                        // edge-on at the stack's end, can see-through
    [.70, endFace.clone().add(V(.002, .014, .078)), endFace.clone(), 30],
    [.74, ringC.clone().add(V(0, .12, 0)), ringC.clone(), 30],                                    // straight down onto the field
    [1.0, ringC.clone().add(V(0, .115, 0)), ringC.clone(), 30],
  ]);
  function camAt(p) {
    let i = 0; while (i < path.length - 2 && path[i + 1][0] < p) i++;
    const [p0, c0, t0, f0] = path[i], [p1, c1, t1, f1] = path[i + 1], t = ease(clamp((p - p0) / (p1 - p0)));
    return [c0.clone().lerp(c1, t), t0.clone().lerp(t1, t), lerp(f0, f1, t)];
  }
  const qFlat = new THREE.Quaternion(), qShow = new THREE.Quaternion().setFromEuler(new THREE.Euler(0, .32, 0));
  const pinned = new URLSearchParams(location.search).get('story');
  const camParam = new URLSearchParams(location.search).get('cam');
  const camOverride = camParam ? V(...camParam.split(',').map(Number)) : null;
  const lookParam = new URLSearchParams(location.search).get('look');
  const lookAt = lookParam ? V(...lookParam.split(',').map(Number)) : V(0, .6, 0);
  const packMats = [M.tray, M.sill, M.cool, M.wrap, M.can, M.term, M.copper, M.vent, M.endplate, M.strap, M.pcb, M.hv];
  const driveMats = [M.motor, M.inverter, M.trim];
  let progress = 0, shown = -1;
  const t0 = performance.now(), tmp = V(0, 0, 0);
  const setOpacity = (list, k) => list.forEach(m => { m.opacity = (m.userData.base ?? 1) * k; m.visible = k > .01; m.transparent = k < .999 || (m.userData.base ?? 1) < 1; });
  const toScreen = (world) => {
    tmp.copy(world).project(camera);
    return [(tmp.x * .5 + .5) * host.clientWidth, (-tmp.y * .5 + .5) * host.clientHeight, tmp.z < 1];
  };
  function placeTag(el, world, alpha, dx = 14, dy = -10) {
    const [x, y, front] = toScreen(world), a = front ? alpha : 0;
    el.style.transform = `translate(${x + dx}px, ${y + dy}px)`; el.style.opacity = a; el.__g.style.opacity = a;
    if (a <= 0) return;
    if (!el.__w) el.__w = el.offsetWidth;
    const lx = dx >= 0 ? x + dx - 4 : x + dx + el.__w + 4, ly = y + dy + 7;     // the label's near edge, mid-height
    el.__dot.setAttribute('cx', x); el.__dot.setAttribute('cy', y);
    const ex = lx - Math.sign(dx || 1) * Math.min(18, Math.abs(lx - x) * .3);
    el.__line.setAttribute('points', `${x},${y} ${ex},${ly} ${lx},${ly}`);
  }

  // big type: words rise with the scroll, hold, then fade (scroll-linked, as Oryzo's statements)
  function bigType(b, k, out) {
    b.el.style.opacity = 1 - out;
    b.words.forEach((w, i) => { const t = ease(clamp(k * 1.6 - i * .3)); w.style.transform = `translate3d(0, ${(1 - t) * 108}%, 0)`; });
  }
  function showStep(stage) { beats.forEach((b, i) => b.classList.toggle('on', i === stage)); }
  function layoutPhoto(k, c0, r0) {   // k: 0 = the field ring on screen, 1 = the photo at full size
    const Wd = host.clientWidth, Hd = host.clientHeight, phone = Wd / Hd < .8;
    const R = phone ? Wd * .44 : Math.min(Hd * .38, Wd * .22);
    const c1 = phone ? [Wd / 2, Hd * .34] : [Wd * .5, Hd * .5];      // centred: the grid text sits on both sides
    const cx = lerp(c0[0], c1[0], k), cy = lerp(c0[1], c1[1], k), r = Math.max(4, lerp(r0, R, k));
    photo.style.transform = `translate(${cx - r}px, ${cy - r}px)`; photo.style.width = photo.style.height = `${2 * r}px`;
    return [cx, cy, r];
  }

  function update(time) {
    const p = progress, idle = (time - t0) / 1000;
    const [cp, lt, fov] = camAt(p);
    const drift = (1 - sp(p, .05, .12)) * .5;
    cp.x += Math.sin(idle * .2) * drift; cp.z += Math.cos(idle * .2) * drift * .3;
    if (camera.aspect < .8) { const k = lerp(1.6, 1, sp(p, .26, .32)); cp.sub(lt).multiplyScalar(k).add(lt); }   // phones: the whole car in frame
    else { const k = lerp(1.28, 1, sp(p, .12, .16)); cp.sub(lt).multiplyScalar(k).add(lt); }                      // wide: room for the grid text
    const topDown = span(p, .70, .74);                     // looking straight down: screen up = the stack direction (+x)
    camera.up.set(topDown, 1 - topDown, 0).normalize();
    if (camOverride) { cp.copy(camOverride); lt.copy(lookAt); camera.up.set(0, 1, 0); }     // ?cam=x,y,z&look=x,y,z for review shots
    camera.position.copy(cp); camera.lookAt(lt);
    const near = clamp(cp.distanceTo(lt) * .04, .002, .25);       // close-ups need mm, the car does not: keeps depth precise
    if (Math.abs(camera.near - near) > near * .1) { camera.near = near; camera.updateProjectionMatrix(); }
    const f = (camera.aspect < .8 ? 1.7 : 1) * fov; if (Math.abs(camera.fov - f) > .01) { camera.fov = f; camera.updateProjectionMatrix(); }

    // car, X-ray, drivetrain, pack
    const xray = sp(p, .06, .13), carOut = sp(p, .3, .34);
    setOpacity(realMats, (1 - xray) * (1 - carOut));
    ghosts.forEach(g => { g.uniforms.uOpacity.value = g.userData.k * xray * (1 - carOut) * (1 - .75 * sp(p, .16, .2)) * .9; g.visible = g.uniforms.uOpacity.value > .002; });
    carRoot.visible = carOut < 1; floor.visible = xray < 1;
    setOpacity(driveMats, xray * (1 - sp(p, .16, .2)));
    const packOut = sp(p, .32, .36);
    setOpacity(packMats, xray * (1 - packOut)); P.g.visible = packOut < 1 && xray > .01;

    // the cell: out of its row, lid off, stack up and spread, overhang close-up, closed again, onto the belt, into the machine
    const rise = sp(p, .26, .32), lidUp = sp(p, .35, .37) * (1 - sp(p, .645, .665)), lidAside = sp(p, .365, .395) * (1 - sp(p, .635, .655));
    const stackUp = sp(p, .395, .44) * (1 - sp(p, .61, .635));
    const spread = sp(p, .43, .5) * (1 - sp(p, .585, .61));
    const toBelt = sp(p, .65, .7), intoMach = sp(p, .7, .76);
    const pos = pickWorld.clone().lerp(cv, rise);
    if (toBelt > 0) pos.lerp(cellOnBelt, toBelt);
    if (intoMach > 0) pos.lerp(cellInMachine, intoMach);
    C.g.position.copy(pos);
    const showRot = sp(p, .3, .36) * (1 - toBelt);
    C.g.quaternion.copy(qFlat).slerp(qShow, showRot);
    const sView = lerp(packScale, 1.35, sp(p, .28, .34));
    C.g.scale.setScalar(lerp(sView, 1.0, toBelt));
    // the lid lifts clear, then slides off to the side, so the rising stack never passes through it
    C.lid.position.y = CELL.h / 2 + .03 * lidUp; C.lid.position.z = -.19 * lidAside; C.lid.rotation.x = .18 * lidAside;
    // inside the machine the can and lid fade as on an X-ray, anodes turn orange and cathodes blue
    const xv = span(p, .62, .665);
    C.wrapMat.opacity = (1 - .8 * stackUp) * (1 - .9 * xv); C.canMat.opacity = 1 - .9 * xv;
    C.wrapMat.depthWrite = C.canMat.depthWrite = xv < .01;
    for (const m of C.lidMats) { m.opacity = 1 - .85 * xv; m.depthWrite = xv < .01; }
    tint(xv);
    // dark theme: the cabinet goes dim for the close-up, as a darkened X-ray room, so the text and the plates read
    const dim = document.documentElement.dataset.theme === 'light' ? 0 : xv;
    M.panel.color.copy(panelC0).lerp(DIM, .82 * dim); machine.inner.intensity = 1.2 * (1 - .8 * dim);
    C.stack.position.y = .075 * stackUp;
    const gap = lerp(.00055, .0027, spread);      // 43 plates in a 27 mm can; spread for the layer view
    for (const s of C.sheets) {
      const i = s.userData.sep !== undefined ? s.userData.sep + .5 : s.userData.i;
      s.position.x = (i - (C.N - 1) / 2) * gap;
    }
    C.stack.visible = stackUp > .01 || p > .6 * K;

    // the overhang close-up moves the camera first; every label is projected with this frame's final camera
    const at = (sheetIdx, y, z) => { const s = C.sheets.find(o => o.userData.i === sheetIdx); return s ? s.localToWorld(V(0, y, z)) : V(0, 0, 0); };
    C.g.updateMatrixWorld(true);
    const aTop = at(C.N - 1, C.AH / 2, C.AW / 2), cTop = at(C.N - 2, C.CH / 2, C.CW / 2);
    const loc = (w) => C.g.worldToLocal(w.clone());
    const close = sp(p, .53, .57) * (1 - sp(p, .62, .66));
    if (close > 0 && !camOverride) {
      const mid = aTop.clone().lerp(cTop, .5);
      camera.position.lerp(mid.clone().add(V(.05, .05, .16)), close); camera.lookAt(lt.clone().lerp(mid, close));
    }
    camera.updateMatrixWorld(true);
    // labels: one per layer type, gone before the close-up starts
    const labelOn = sp(p, .45, .48) * (1 - sp(p, .505, .525));
    // anchors on the near end of the stack (the edge facing the camera), labels a short leader away
    placeTag(tags.anode, at(C.N - 1, C.AH * .3, C.AW / 2), labelOn, 70, -46);
    placeTag(tags.cathode, at(C.N - 2, C.CH * .05, C.CW / 2), labelOn, 70, 18);
    const sepObj = C.sheets.find(o => o.userData.sep === C.N - 3);
    placeTag(tags.sep, sepObj ? sepObj.localToWorld(V(0, -CELL.h * .22, CELL.w * .46)) : V(), labelOn, 70, 54);
    placeTag(tags.tabs, at(C.N - 1, C.AH / 2 + .009, -CELL.w * .3), labelOn, -70, -44);
    const ohOn = sp(p, .55, .57) * (1 - sp(p, .62, .63));

    // the machine close-up: which plate is which, then the field the detector sees and the plate ends inside it
    const pairOn = span(p, .655, .67) * (1 - span(p, .70, .71));
    placeTag(tags.an, at(C.N - 1, C.AH / 2 - .003, C.AW / 2), pairOn, 18, -34);
    placeTag(tags.ca, at(C.N - 2, C.CH / 2 - .012, C.CW / 2), pairOn, 18, 10);
    const ringOn = span(p, .72, .745) * (1 - span(p, .80, .82));
    const ph = (idle * .5) % 1;
    ringMat.opacity = ringOn; ringFill.opacity = .1 * ringOn; ringPulse.opacity = ringOn * (1 - ph) * .7;
    pulse.scale.setScalar(1 + .3 * ph);
    const endsOn = span(p, .745, .76) * (1 - span(p, .78, .79));
    placeTag(tags.endA, aTop, endsOn, 16, -30);
    placeTag(tags.endC, cTop, endsOn, 16, 12);
    ohLine.geometry.setFromPoints([loc(aTop), loc(cTop)]); ohLineMat.opacity = Math.max(ohOn, endsOn);

    // machine: lamps, beam, detector face glow, monitor
    const beamOn = sp(p, .76, .79) * (1 - span(p, .985, 1));
    machine.beamMat.uniforms.uOpacity.value = .55 * beamOn * (1 - .85 * xv); machine.beamMat.uniforms.uTime.value = idle;
    machine.lamps[0].emissiveIntensity = 2.5 * beamOn; machine.lamps[2].emissiveIntensity = 2.5 * (1 - beamOn) * sp(p, .66, .7);
    machine.faceMat.color.setRGB(.05 + .35 * beamOn, .1 + .45 * beamOn, .13 + .55 * beamOn);

    // the result: the real radiograph grows out of the field ring, builds up, then the predicted endpoints light
    const grow = span(p, .78, .83), build = span(p, .795, .87), mark = span(p, .875, .955);   // the image fills in while it grows
    const [a, c] = drawScreen(Math.max(build, beamOn * .999 * span(p, .62, .78)), mark, idle);   // the machine's own monitor
    photo.style.opacity = span(p, .78, .79); veil.style.opacity = .88 * grow;
    if (p > .775) {
      drawPhoto(build, mark);
      const [rx, ry] = toScreen(ringC), [ex, ey] = toScreen(C.g.localToWorld(V(RING.r, RING.y, RING.z)));
      layoutPhoto(grow, [rx, ry], Math.hypot(ex - rx, ey - ry));
    }

    // steps on the grid, the big type moments, the progress rail
    const B = [.06, .16, .26, .43, .54, .64].map(x => x * K);
    let stage = B.findIndex(x => p < x);
    if (stage < 0) stage = p < .62 ? 6 : p < .70 ? 7 : p < .78 ? 8 : 9;
    const k0 = span(p, -.001, .012) * (1 - span(p, .016, .026)), k1 = span(p, .3, .33) * (1 - span(p, .37, .39));
    const step = (stage === 9 && p > .95) || Math.max(k0, k1) > .15 ? -1 : stage;      // big type takes the stage alone
    if (step !== shown) { showStep(step); shown = step; }
    bigType(bigs[0], span(p, -.001, .012), span(p, .016, .026));
    bigType(bigs[1], span(p, .3, .33), span(p, .37, .39));
    bigType(bigEnd, span(p, .955, .985), 0);
    rail.style.setProperty('--p', p.toFixed(4)); hint.style.opacity = 1 - span(p, .004, .02);
    readout.hidden = mark <= 0;
    readout.querySelector('[data-a]').textContent = a; readout.querySelector('[data-c]').textContent = c;
    readout.querySelector('[data-s]').textContent = mark >= 1 ? T('Sama dengan label', 'Same as label') : T('Menandai', 'Marking');
  }

  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight; if (!w || !h) return;
    renderer.setSize(w, h, false); camera.aspect = w / h;
    if (w / h < .8) camera.setViewOffset(w, h, 0, h * .14, w, h); else camera.clearViewOffset();
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(canvas);
  // progress: read in the render loop (after Lenis moved the page this frame), then damped so camera paths glide
  let target = 0, lastT = 0, slow = 0;
  function readScroll() {
    if (pinned !== null) { target = clamp(+pinned); return; }
    const r = section.getBoundingClientRect(), total = r.height - innerHeight;
    target = clamp(-r.top / Math.max(total, 1));
  }
  readScroll(); progress = target;
  let visible = false;
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; if (visible) requestAnimationFrame(loop); }).observe(section);
  function loop(time) {
    if (!visible) return;
    readScroll();
    const dt = Math.min(.1, (time - (lastT || time)) / 1000); lastT = time;
    progress = pinned !== null ? target : progress + (target - progress) * (1 - Math.exp(-dt * 7));
    if (Math.abs(target - progress) < 1e-5) progress = target;
    renderer.shadowMap.autoUpdate = progress < .26;          // only the car and the pack cast shadows that show
    update(time); renderer.render(scene, camera);
    if (dt > 0) { slow = slow * .97 + (dt > .024 ? .03 : 0); if (slow > .35 && pr > 1.5) { pr = 1.5; renderer.setPixelRatio(pr); resize(); } }
    requestAnimationFrame(loop);
  }
  applyTheme(); resize();
  // compile every shader now: otherwise each stage compiles its materials the first time it shows and the scroll hitches
  const hidden = [];
  scene.traverse(o => { if (!o.visible) { hidden.push(o); o.visible = true; } const ms = Array.isArray(o.material) ? o.material : o.material ? [o.material] : [];
    ms.forEach(m => { if (!m.visible) { hidden.push(m); m.visible = true; } }); });
  await renderer.compileAsync(scene, camera).catch(() => renderer.compile(scene, camera));
  hidden.forEach(o => { o.visible = false; });
}
