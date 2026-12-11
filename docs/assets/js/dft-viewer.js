/* Electron-density viewer for levels/electronic.html ("See the electrons").
   - Molecules: Kohn–Sham DFT volumes written by solvers/dft_densities.py (manifest.json + <key>.bin).
   - Hydrogen atom: exact orbitals ψ_nlm evaluated here on a grid.
   - 3D: three.js (ES module from the CDN, via the page's import map) + our own marching cubes
     (case tables from three's examples/jsm/objects/MarchingCubes.js). If WebGL or the CDN is
     unavailable the 3D panel shows a message; the 2D slice panel still works.
   - Nothing is downloaded until the widget is near the viewport.                                    */
(function () {
  "use strict";
  const root = document.getElementById("dftv");
  if (!root) return;
  const $ = id => document.getElementById(id);
  const DATA = (document.body.dataset.root || "../") + "assets/data/dft/";
  const BOHR = 0.529177210903;                 // Å per bohr
  const A3 = 1 / (BOHR * BOHR * BOHR);         // (e/bohr³) -> (e/Å³)

  const ui = {
    view: $("dftv-3d"), msg: $("dftv-msg"), labels: $("dftv-labels"),
    sys: $("dftv-sys"), field: $("dftv-field"), orb: $("dftv-orb"), orbLab: $("dftv-orb-lab"),
    iso: $("dftv-iso"), isoOut: $("dftv-iso-out"),
    transp: $("dftv-transp"), atoms: $("dftv-atoms"), lbl: $("dftv-lbl"), spin: $("dftv-spin"), reset: $("dftv-reset"),
    slice: $("dftv-slice"), plane: $("dftv-plane"), off: $("dftv-off"), offOut: $("dftv-off-out"),
    readout: $("dftv-readout"), isoRead: $("dftv-isoread"), sliceRead: $("dftv-sliceread"), note: $("dftv-note"),
  };

  // CPK / Jmol colours and display radii (Å)
  const CPK = { H: "#ffffff", Li: "#cc80ff", C: "#909090", N: "#3050f8", O: "#ff0d0d", F: "#90e050" };
  const RAD = { H: 0.22, Li: 0.38, C: 0.32, N: 0.32, O: 0.32, F: 0.30 };
  const COL = { rho: 0x9d7cf0, pos: 0xe4573d, neg: 0x3b7ddd, elf: 0x7bd389 };

  // ---------------------------------------------------------------- exact hydrogen orbitals (atomic units)
  const SP = Math.sqrt(Math.PI), S2 = Math.SQRT2;
  const H_ORBS = [
    { id: "1s",  n: 1, l: 0, lab: "1s",      plane: "y", f: (x, y, z, r) => Math.exp(-r) / SP },
    { id: "2s",  n: 2, l: 0, lab: "2s",      plane: "y", f: (x, y, z, r) => (2 - r) * Math.exp(-r / 2) / (4 * S2 * SP) },
    { id: "2pz", n: 2, l: 1, lab: "2p_z",    plane: "y", f: (x, y, z, r) => z * Math.exp(-r / 2) / (4 * S2 * SP) },
    { id: "2px", n: 2, l: 1, lab: "2p_x",    plane: "z", f: (x, y, z, r) => x * Math.exp(-r / 2) / (4 * S2 * SP) },
    { id: "3s",  n: 3, l: 0, lab: "3s",      plane: "y", f: (x, y, z, r) => (27 - 18 * r + 2 * r * r) * Math.exp(-r / 3) / (81 * Math.sqrt(3) * SP) },
    { id: "3pz", n: 3, l: 1, lab: "3p_z",    plane: "y", f: (x, y, z, r) => S2 * (6 - r) * z * Math.exp(-r / 3) / (81 * SP) },
    { id: "3dz2", n: 3, l: 2, lab: "3d_z²",  plane: "y", f: (x, y, z, r) => (3 * z * z - r * r) * Math.exp(-r / 3) / (81 * Math.sqrt(6) * SP) },
    { id: "3dxy", n: 3, l: 2, lab: "3d_xy",  plane: "z", f: (x, y, z, r) => S2 * x * y * Math.exp(-r / 3) / (81 * SP) },
    { id: "3dx2y2", n: 3, l: 2, lab: "3d_x²−y²", plane: "z", f: (x, y, z, r) => (x * x - y * y) * Math.exp(-r / 3) / (81 * S2 * SP) },
  ];
  const H_HALF = { 1: 7, 2: 18, 3: 30 };       // half-width of the grid box (bohr)
  const H_N = 76;                               // grid points per axis

  // ---------------------------------------------------------------- state
  const st = {
    man: null, mols: {}, cur: null, fieldKey: "rho", hOrb: "2pz",
    plane: "z", planeVal: 0, isoT: null, vol: null, three: null, visible: false, loaded: false,
  };

  function msg(text) { if (ui.msg) { ui.msg.textContent = text; ui.msg.style.display = text ? "" : "none"; } }

  // ---------------------------------------------------------------- volumes
  // A "field" = { T: Float32Array (transformed values used for surfaces/slices), V: physical values,
  //   kind: "log" | "signed" | "linear", toT(v), fromT(t), unit, ... }
  function logField(T, V, lmin, lmax, unit) {
    const k = 255 / (lmax - lmin);
    return { T, V, kind: "log", unit, lmin, lmax,
      toT: v => (Math.log10(v) - lmin) * k, fromT: t => Math.pow(10, lmin + t / k) };
  }
  function signedField(T, V, s, vmax, unit) {
    const A = Math.asinh(vmax / s);
    return { T, V, kind: "signed", unit, s, vmax,
      toT: v => 127 * Math.asinh(v / s) / A, fromT: t => s * Math.sinh(t * A / 127) };
  }
  function linearField(T, V, unit) { return { T, V, kind: "linear", unit, toT: v => v, fromT: t => t }; }

  function decodeMolecule(m, buf) {
    const [nx, ny, nz] = m.grid.dims, n = nx * ny * nz;
    const vol = { dims: [nx, ny, nz], origin: m.grid.origin, h: m.grid.spacing, n, fields: {}, mol: m };
    st.man.field_order.forEach((key, fi) => {
      const meta = m.fields[key];
      const T = new Float32Array(n), V = new Float32Array(n);
      if (meta.type === "uint8") {
        const q = new Uint8Array(buf, fi * n, n);
        if (meta.scale === "log10") {
          const f = logField(T, V, meta.lmin, meta.lmax, meta.unit);
          for (let i = 0; i < n; i++) { const qi = q[i]; T[i] = qi === 0 ? -40 : qi; V[i] = qi === 0 ? 0 : f.fromT(qi); }
          vol.fields[key] = f;
        } else {
          for (let i = 0; i < n; i++) { T[i] = meta.vmin + q[i] / 255 * (meta.vmax - meta.vmin); V[i] = T[i]; }
          vol.fields[key] = linearField(T, V, meta.unit);
        }
      } else {
        const q = new Int8Array(buf, fi * n, n);
        const f = signedField(T, V, meta.s, meta.vmax, meta.unit);
        for (let i = 0; i < n; i++) { T[i] = q[i]; V[i] = f.fromT(q[i]); }
        vol.fields[key] = f;
      }
    });
    return vol;
  }

  function hydrogenVolume(orb) {
    const L = H_HALF[orb.n], N = H_N, hb = 2 * L / (N - 1), n = N * N * N;
    const psi = new Float32Array(n);
    let vmax = 0, norm = 0;
    for (let k = 0, i = 0; k < N; k++) {
      const z = -L + k * hb;
      for (let j = 0; j < N; j++) {
        const y = -L + j * hb;
        for (let ii = 0; ii < N; ii++, i++) {
          const x = -L + ii * hb, r = Math.sqrt(x * x + y * y + z * z);
          const v = orb.f(x, y, z, r);
          psi[i] = v; norm += v * v;
          if (Math.abs(v) > vmax) vmax = Math.abs(v);
        }
      }
    }
    norm *= hb * hb * hb;
    const s = vmax / 300;
    const sig = signedField(new Float32Array(n), psi, s, vmax, "bohr^-3/2");
    const dens = new Float32Array(n), Td = new Float32Array(n);
    const lmax = Math.log10(vmax * vmax), lmin = lmax - 7;
    const lf = logField(Td, dens, lmin, lmax, "bohr⁻³");
    for (let i = 0; i < n; i++) {
      sig.T[i] = sig.toT(psi[i]);
      const d = psi[i] * psi[i]; dens[i] = d;
      Td[i] = d > 0 ? lf.toT(d) : -40;
    }
    const hA = hb * BOHR;
    return { dims: [N, N, N], origin: [-L * BOHR, -L * BOHR, -L * BOHR], h: hA, n, hydrogen: orb, norm,
             fields: { psi: sig, dens: lf } };
  }

  // ---------------------------------------------------------------- field menu and iso slider
  const MOL_FIELDS = [
    { key: "rho", label: "total density ρ" },
    { key: "drho", label: "deformation density Δρ" },
    { key: "homo", label: "HOMO (highest occupied orbital)" },
    { key: "lumo", label: "LUMO (lowest unoccupied orbital)" },
    { key: "elf", label: "ELF (electron localisation)" },
  ];
  const H_FIELDS = [
    { key: "psi", label: "wavefunction ψ (signed)" },
    { key: "dens", label: "probability density |ψ|²" },
  ];
  // slider ranges in log10 of the physical iso value (or linear for ELF) and defaults
  function isoRange(key, f) {
    if (key === "rho") return { lo: -3.5, hi: Math.min(0.5, f.lmax - 0.3), def: Math.log10(0.05), log: true };
    if (key === "drho") return { lo: -3.3, hi: -0.6, def: Math.log10(0.008), log: true };
    if (key === "homo" || key === "lumo") return { lo: -3, hi: -0.4, def: null, log: true };
    if (key === "elf") return { lo: 0.4, hi: 0.98, def: 0.8, log: false };
    if (key === "psi") { const m = Math.log10(f.vmax); return { lo: m - 3, hi: m - 0.05, def: null, log: true }; }
    if (key === "dens") { const m = f.lmax; return { lo: m - 6, hi: m - 0.1, def: null, log: true }; }
  }
  // default for orbitals: the iso value |ψ| = c whose surface encloses a given fraction of the probability
  function isoForProbability(p, frac) {
    const n = p.length, a = new Float32Array(n);
    let tot = 0;
    for (let i = 0; i < n; i++) { a[i] = Math.abs(p[i]); tot += p[i] * p[i]; }
    a.sort();
    let acc = 0;
    for (let i = n - 1; i >= 0; i--) { acc += a[i] * a[i]; if (acc >= frac * tot) return a[i]; }
    return a[0];
  }

  function fmtNum(v) {
    const a = Math.abs(v);
    if (a === 0) return "0";
    if (a >= 0.1) return v.toFixed(3);
    if (a >= 0.001) return v.toPrecision(2);
    return v.toExponential(1);
  }

  // ---------------------------------------------------------------- marching cubes
  let MC = null; // { edgeTable, triTable }
  const CORNER = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]];
  const EDGE = [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]];
  /** Isosurface T = level on a grid; normals point out of the region where sgn*(T - level) > 0. */
  function marchingCubes(T, dims, origin, h, level, sgn) {
    const { edgeTable, triTable } = MC;
    const [nx, ny, nz] = dims, sy = nx, sz = nx * ny;
    let cap = 1 << 15, pos = new Float32Array(cap * 9), nrm = new Float32Array(cap * 9), nt = 0;
    const cv = new Float64Array(8), cg = new Float64Array(24), ep = new Float64Array(36), en = new Float64Array(36);
    const coff = CORNER.map(c => c[0] + c[1] * sy + c[2] * sz);
    function grad(i, j, k, base, out, o) {
      const xm = i > 0 ? base - 1 : base, xp = i < nx - 1 ? base + 1 : base;
      const ym = j > 0 ? base - sy : base, yp = j < ny - 1 ? base + sy : base;
      const zm = k > 0 ? base - sz : base, zp = k < nz - 1 ? base + sz : base;
      out[o] = (T[xp] - T[xm]) / ((i > 0 && i < nx - 1) ? 2 : 1);
      out[o + 1] = (T[yp] - T[ym]) / ((j > 0 && j < ny - 1) ? 2 : 1);
      out[o + 2] = (T[zp] - T[zm]) / ((k > 0 && k < nz - 1) ? 2 : 1);
    }
    for (let k = 0; k < nz - 1; k++) for (let j = 0; j < ny - 1; j++) {
      let base = j * sy + k * sz;
      for (let i = 0; i < nx - 1; i++, base++) {
        let ci = 0;
        for (let c = 0; c < 8; c++) { const v = T[base + coff[c]]; cv[c] = v; if (v < level) ci |= 1 << c; }
        if (ci === 0 || ci === 255) continue;
        const bits = edgeTable[ci];
        if (!bits) continue;
        let gdone = 0;
        for (let e = 0; e < 12; e++) {
          if (!(bits & (1 << e))) continue;
          const a = EDGE[e][0], b = EDGE[e][1];
          for (const c of [a, b]) if (!(gdone & (1 << c))) {
            grad(i + CORNER[c][0], j + CORNER[c][1], k + CORNER[c][2], base + coff[c], cg, 3 * c); gdone |= 1 << c;
          }
          const d = cv[b] - cv[a], f = d !== 0 ? (level - cv[a]) / d : 0.5;
          const A = CORNER[a], B = CORNER[b], o = 3 * e;
          ep[o] = origin[0] + h * (i + A[0] + f * (B[0] - A[0]));
          ep[o + 1] = origin[1] + h * (j + A[1] + f * (B[1] - A[1]));
          ep[o + 2] = origin[2] + h * (k + A[2] + f * (B[2] - A[2]));
          let gx = cg[3 * a] + f * (cg[3 * b] - cg[3 * a]), gy = cg[3 * a + 1] + f * (cg[3 * b + 1] - cg[3 * a + 1]), gz = cg[3 * a + 2] + f * (cg[3 * b + 2] - cg[3 * a + 2]);
          const gl = Math.hypot(gx, gy, gz) || 1;
          en[o] = -sgn * gx / gl; en[o + 1] = -sgn * gy / gl; en[o + 2] = -sgn * gz / gl;
        }
        for (let m = ci * 16; triTable[m] !== -1; m += 3) {
          if (nt >= cap) {
            cap *= 2;
            const p2 = new Float32Array(cap * 9); p2.set(pos); pos = p2;
            const n2 = new Float32Array(cap * 9); n2.set(nrm); nrm = n2;
          }
          let e0 = 3 * triTable[m], e1 = 3 * triTable[m + 1], e2 = 3 * triTable[m + 2];
          // make the winding agree with the outward normal
          const ux = ep[e1] - ep[e0], uy = ep[e1 + 1] - ep[e0 + 1], uz = ep[e1 + 2] - ep[e0 + 2];
          const vx = ep[e2] - ep[e0], vy = ep[e2 + 1] - ep[e0 + 1], vz = ep[e2 + 2] - ep[e0 + 2];
          const fx = uy * vz - uz * vy, fy = uz * vx - ux * vz, fz = ux * vy - uy * vx;
          if (fx * (en[e0] + en[e1] + en[e2]) + fy * (en[e0 + 1] + en[e1 + 1] + en[e2 + 1]) + fz * (en[e0 + 2] + en[e1 + 2] + en[e2 + 2]) < 0) { const t = e1; e1 = e2; e2 = t; }
          const o = 9 * nt;
          for (const [s, e] of [[0, e0], [3, e1], [6, e2]]) {
            pos[o + s] = ep[e]; pos[o + s + 1] = ep[e + 1]; pos[o + s + 2] = ep[e + 2];
            nrm[o + s] = en[e]; nrm[o + s + 1] = en[e + 1]; nrm[o + s + 2] = en[e + 2];
          }
          nt++;
        }
      }
    }
    return { pos: pos.subarray(0, 9 * nt), nrm: nrm.subarray(0, 9 * nt), ntri: nt };
  }

  // ---------------------------------------------------------------- three.js scene
  async function initThree() {
    const test = document.createElement("canvas");
    const gl = test.getContext("webgl2") || test.getContext("webgl");
    if (!gl) throw new Error("nowebgl");
    let THREE, OrbitControls, mcmod;
    try {
      THREE = await import("three");
      ({ OrbitControls } = await import("three/addons/controls/OrbitControls.js"));
      mcmod = await import("three/addons/objects/MarchingCubes.js");
    } catch (e) { throw new Error("cdn"); }
    MC = { edgeTable: mcmod.edgeTable, triTable: mcmod.triTable };

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setClearColor(0x0f1320, 1);
    ui.view.insertBefore(renderer.domElement, ui.view.firstChild);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(35, 4 / 3, 0.05, 500);
    scene.add(camera);
    scene.add(new THREE.HemisphereLight(0xffffff, 0x404060, 1.1));
    const key = new THREE.DirectionalLight(0xffffff, 1.6); key.position.set(3, 4, 6); camera.add(key);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true; controls.dampingFactor = 0.12;
    controls.autoRotateSpeed = 1.2;
    const molGroup = new THREE.Group(), surfGroup = new THREE.Group();
    scene.add(molGroup); scene.add(surfGroup);
    const T3 = { THREE, renderer, scene, camera, controls, molGroup, surfGroup, labelEls: [], atomPos: [] };
    controls.addEventListener("start", () => { if (ui.spin.checked) { ui.spin.checked = false; controls.autoRotate = false; } });

    function resize() {
      const w = ui.view.clientWidth, h = Math.round(Math.min(560, Math.max(260, w * 0.72)));
      ui.view.style.height = h + "px";
      renderer.setSize(w, h, true);
      camera.aspect = w / h; camera.updateProjectionMatrix();
    }
    new ResizeObserver(resize).observe(ui.view);
    resize();

    const v = new THREE.Vector3();
    function tick() {
      controls.update();
      renderer.render(scene, camera);
      if (ui.lbl.checked) {
        const w = renderer.domElement.clientWidth, h = renderer.domElement.clientHeight;
        T3.labelEls.forEach((el, i) => {
          v.copy(T3.atomPos[i]).project(camera);
          el.style.transform = `translate(${((v.x + 1) / 2 * w).toFixed(1)}px, ${((1 - v.y) / 2 * h).toFixed(1)}px) translate(-50%, -50%)`;
          el.style.display = v.z < 1 ? "" : "none";
        });
      }
    }
    T3.setRunning = on => renderer.setAnimationLoop(on ? tick : null);
    return T3;
  }

  function clearGroup(g) {
    while (g.children.length) {
      const o = g.children.pop();
      o.traverse(c => { if (c.geometry) c.geometry.dispose(); if (c.material) c.material.dispose(); });
    }
  }

  function buildAtoms(atoms, bonds) {
    const T3 = st.three; if (!T3) return;
    const { THREE, molGroup } = T3;
    clearGroup(molGroup);
    ui.labels.innerHTML = "";
    T3.labelEls = []; T3.atomPos = [];
    const sph = new THREE.SphereGeometry(1, 28, 18);
    atoms.forEach(a => {
      const m = new THREE.Mesh(sph, new THREE.MeshPhongMaterial({ color: CPK[a.el] || "#ff1493", shininess: 60 }));
      const r = (RAD[a.el] || 0.3) * (a.small ? 0.45 : 1);
      m.scale.setScalar(r); m.position.set(a.xyz[0], a.xyz[1], a.xyz[2]);
      molGroup.add(m);
      T3.atomPos.push(m.position.clone());
      const el = document.createElement("span"); el.textContent = a.label || a.el;
      ui.labels.appendChild(el); T3.labelEls.push(el);
    });
    const cyl = new THREE.CylinderGeometry(0.075, 0.075, 1, 14, 1);
    const up = new THREE.Vector3(0, 1, 0);
    (bonds || []).forEach(([i, j]) => {
      const A = new THREE.Vector3(...atoms[i].xyz), B = new THREE.Vector3(...atoms[j].xyz);
      const mid = A.clone().add(B).multiplyScalar(0.5);
      [[A, atoms[i].el], [B, atoms[j].el]].forEach(([P, el]) => {
        const d = mid.clone().sub(P), len = d.length();
        const m = new THREE.Mesh(cyl, new THREE.MeshPhongMaterial({ color: CPK[el] || "#999", shininess: 40 }));
        m.scale.set(1, len, 1);
        m.position.copy(P).add(d.clone().multiplyScalar(0.5));
        m.quaternion.setFromUnitVectors(up, d.normalize());
        molGroup.add(m);
      });
    });
    molGroup.visible = ui.atoms.checked;
    ui.labels.style.display = ui.lbl.checked ? "" : "none";
  }

  function fitCamera() {
    const T3 = st.three, vol = st.vol; if (!T3 || !vol) return;
    const { THREE, camera, controls } = T3;
    const c = [0, 1, 2].map(a => vol.origin[a] + 0.5 * (vol.dims[a] - 1) * vol.h);
    let R;
    if (vol.hydrogen) R = st.hFitR || 0.5 * (vol.dims[0] - 1) * vol.h;
    else {
      R = 0;
      vol.mol.atoms.forEach(a => { R = Math.max(R, Math.hypot(a.xyz[0] - c[0], a.xyz[1] - c[1], a.xyz[2] - c[2])); });
      R += 1.7;
    }
    const dist = R / Math.sin(THREE.MathUtils.degToRad(camera.fov / 2)) * (camera.aspect < 1 ? 1.3 : 1.0);
    const dir = new THREE.Vector3(0.38, 0.42, 1).normalize();
    controls.target.set(c[0], c[1], c[2]);
    camera.position.set(c[0] + dir.x * dist, c[1] + dir.y * dist, c[2] + dir.z * dist);
    camera.near = dist / 50; camera.far = dist * 6; camera.updateProjectionMatrix();
    controls.update();
  }

  function buildSurfaces() {
    const T3 = st.three, vol = st.vol; if (!T3 || !vol || !MC) return 0;
    const { THREE, surfGroup } = T3;
    clearGroup(surfGroup);
    // hydrogen: show the z axis pointing up the screen (rotate the display only, not the data)
    surfGroup.rotation.x = T3.molGroup.rotation.x = vol.hydrogen ? -Math.PI / 2 : 0;
    const f = vol.fields[st.fieldKey];
    st.surfR = 0;
    const transp = ui.transp.checked;
    const levels = f.kind === "signed" ? [[st.isoT, 1, COL.pos], [-st.isoT, -1, COL.neg]]
      : [[st.isoT, 1, st.fieldKey === "elf" ? COL.elf : st.fieldKey === "dens" ? COL.pos : COL.rho]];
    let ntri = 0;
    for (const [lev, sgn, color] of levels) {
      const s = marchingCubes(f.T, vol.dims, vol.origin, vol.h, lev, sgn);
      ntri += s.ntri;
      if (!s.ntri) continue;
      for (let i = 0; i < s.pos.length; i += 3) {
        const r2 = s.pos[i] * s.pos[i] + s.pos[i + 1] * s.pos[i + 1] + s.pos[i + 2] * s.pos[i + 2];
        if (r2 > st.surfR) st.surfR = r2;
      }
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(s.pos, 3));
      g.setAttribute("normal", new THREE.BufferAttribute(s.nrm, 3));
      const mat = new THREE.MeshPhongMaterial({
        color, shininess: 70, specular: 0x333333,
        transparent: transp, opacity: transp ? 0.5 : 1, depthWrite: !transp,
        side: transp ? THREE.DoubleSide : THREE.FrontSide,
      });
      const mesh = new THREE.Mesh(g, mat);
      mesh.renderOrder = 1;
      surfGroup.add(mesh);
    }
    return ntri;
  }

  // ---------------------------------------------------------------- 2D slice
  const SW = 380, SH = 380;
  const sctx = Site.setupCanvas(ui.slice, SW, SH);
  const AX = { x: 0, y: 1, z: 2 };
  const PLANE_AXES = { z: [0, 1], y: [0, 2], x: [1, 2] };      // (horizontal, vertical) axes for each normal
  const AXN = ["x", "y", "z"];

  function sampleSlice(vol, f, normal, val) {
    const a = AX[normal], [u, w] = PLANE_AXES[normal];
    const [nx, ny] = vol.dims, d = vol.dims;
    const fi = Math.max(0, Math.min(d[a] - 1.0001, (val - vol.origin[a]) / vol.h));
    const i0 = Math.floor(fi), fr = fi - i0;
    const nu = d[u], nw = d[w];
    const Tt = new Float32Array(nu * nw), Vv = new Float32Array(nu * nw);
    const idx = [0, 0, 0];
    for (let jw = 0; jw < nw; jw++) for (let iu = 0; iu < nu; iu++) {
      idx[u] = iu; idx[w] = jw; idx[a] = i0;
      const p0 = idx[0] + nx * (idx[1] + ny * idx[2]);
      idx[a] = Math.min(i0 + 1, d[a] - 1);
      const p1 = idx[0] + nx * (idx[1] + ny * idx[2]);
      const k = iu + nu * jw;
      Tt[k] = (1 - fr) * f.T[p0] + fr * f.T[p1];
      Vv[k] = (1 - fr) * f.V[p0] + fr * f.V[p1];
    }
    return { Tt, Vv, nu, nw, u, w };
  }

  function contourSegments(T, nu, nw, level) {
    const segs = [];
    for (let j = 0; j < nw - 1; j++) for (let i = 0; i < nu - 1; i++) {
      const v0 = T[i + nu * j], v1 = T[i + 1 + nu * j], v2 = T[i + 1 + nu * (j + 1)], v3 = T[i + nu * (j + 1)];
      const c = (v0 > level ? 1 : 0) | (v1 > level ? 2 : 0) | (v2 > level ? 4 : 0) | (v3 > level ? 8 : 0);
      if (c === 0 || c === 15) continue;
      const pts = [];
      const ed = (va, vb, xa, ya, xb, yb) => { const t = (level - va) / (vb - va); pts.push([xa + t * (xb - xa), ya + t * (yb - ya)]); };
      if ((v0 > level) !== (v1 > level)) ed(v0, v1, i, j, i + 1, j);
      if ((v1 > level) !== (v2 > level)) ed(v1, v2, i + 1, j, i + 1, j + 1);
      if ((v2 > level) !== (v3 > level)) ed(v2, v3, i + 1, j + 1, i, j + 1);
      if ((v3 > level) !== (v0 > level)) ed(v3, v0, i, j + 1, i, j);
      if (pts.length >= 2) segs.push([pts[0], pts[1]]);
      if (pts.length === 4) segs.push([pts[2], pts[3]]);
    }
    return segs;
  }

  const off = document.createElement("canvas");
  function drawSlice() {
    const vol = st.vol; if (!vol) return;
    const f = vol.fields[st.fieldKey];
    const S = sampleSlice(vol, f, st.plane, st.planeVal);
    const { Tt, Vv, nu, nw, u, w } = S;
    // colour scale
    let tmaxAbs = 0, vmaxAbs = 0;
    for (let k = 0; k < Tt.length; k++) { tmaxAbs = Math.max(tmaxAbs, Math.abs(Tt[k])); vmaxAbs = Math.max(vmaxAbs, Math.abs(Vv[k])); }
    off.width = nu; off.height = nw;
    const octx = off.getContext("2d"), img = octx.createImageData(nu, nw);
    const tlo = f.kind === "log" ? f.toT(f.kind === "log" && st.fieldKey === "rho" ? 1e-4 : Math.pow(10, f.lmax - 6)) : 0;
    const thi = f.kind === "log" ? 255 : 1;
    for (let jw = 0; jw < nw; jw++) for (let iu = 0; iu < nu; iu++) {
      const t = Tt[iu + nu * jw];
      let rgb;
      if (f.kind === "signed") rgb = Site.diverging(tmaxAbs > 0 ? t / Math.max(tmaxAbs, 20) : 0);
      else if (f.kind === "log") rgb = Site.colormap((t - tlo) / (thi - tlo));
      else rgb = Site.colormap(t);
      const o = 4 * (iu + nu * (nw - 1 - jw));
      img.data[o] = rgb[0]; img.data[o + 1] = rgb[1]; img.data[o + 2] = rgb[2]; img.data[o + 3] = 255;
    }
    octx.putImageData(img, 0, 0);
    // fit with equal scale
    const pad = 26, ext = [(nu - 1) * vol.h, (nw - 1) * vol.h];
    const sc = Math.min((SW - 2 * pad) / ext[0], (SH - 2 * pad - 14) / ext[1]);
    const W = ext[0] * sc, H = ext[1] * sc, x0 = (SW - W) / 2, y0 = (SH - H) / 2 + 6;
    sctx.clearRect(0, 0, SW, SH);
    sctx.imageSmoothingEnabled = true;
    // pixel centres of the small image sit on the grid points; clip the half-pixel overhang
    sctx.save(); sctx.beginPath(); sctx.rect(x0, y0, W, H); sctx.clip();
    const hu = W / (nu - 1) / 2, hw = H / (nw - 1) / 2;
    sctx.drawImage(off, x0 - hu, y0 - hw, W + 2 * hu, H + 2 * hw);
    sctx.restore();
    const PX = iu => x0 + iu / (nu - 1) * W, PY = jw => y0 + H - jw / (nw - 1) * H;
    // contours
    const drawLevel = (lev, style, width, dash) => {
      const segs = contourSegments(Tt, nu, nw, lev);
      sctx.strokeStyle = style; sctx.lineWidth = width; sctx.setLineDash(dash || []);
      sctx.beginPath();
      segs.forEach(([p, q]) => { sctx.moveTo(PX(p[0]), PY(p[1])); sctx.lineTo(PX(q[0]), PY(q[1])); });
      sctx.stroke(); sctx.setLineDash([]);
    };
    const iso = f.fromT(st.isoT);
    if (f.kind === "signed") {
      for (let k = -3; k <= 6; k++) {
        if (k === 0) continue;
        const lv = iso * Math.pow(2, k);
        if (lv > vmaxAbs) break;
        drawLevel(f.toT(lv), "rgba(0,0,0,.35)", 0.8);
        drawLevel(f.toT(-lv), "rgba(0,0,0,.35)", 0.8, [3, 3]);
      }
      drawLevel(st.isoT, "#fff", 2.2); drawLevel(st.isoT, "#7a1d0e", 1.1);
      drawLevel(-st.isoT, "#fff", 2.2); drawLevel(-st.isoT, "#0d2c6b", 1.1, [4, 3]);
    } else if (f.kind === "log") {
      const top = st.fieldKey === "rho" ? 2 : f.lmax;
      for (let e = top; e >= top - 6; e -= 0.5) if (Math.abs(Math.pow(10, e) - iso) / iso > 0.05) drawLevel(f.toT(Math.pow(10, e)), "rgba(255,255,255,.35)", 0.8);
      drawLevel(st.isoT, "#111", 2.6); drawLevel(st.isoT, "#fff", 1.3);
    } else {
      for (let e = 0.1; e < 1; e += 0.1) drawLevel(e, "rgba(255,255,255,.3)", 0.8);
      drawLevel(st.isoT, "#111", 2.6); drawLevel(st.isoT, "#fff", 1.3);
    }
    // atoms near the plane
    const a = AX[st.plane];
    const atoms = vol.hydrogen ? [{ el: "H", xyz: [0, 0, 0] }] : vol.mol.atoms;
    sctx.font = "bold 12px sans-serif"; sctx.textAlign = "center"; sctx.textBaseline = "middle";
    atoms.forEach(at => {
      const d = Math.abs(at.xyz[a] - st.planeVal);
      if (d > 0.7) return;
      const X = x0 + (at.xyz[u] - vol.origin[u]) * sc, Y = y0 + H - (at.xyz[w] - vol.origin[w]) * sc;
      sctx.globalAlpha = d < 0.15 ? 1 : 0.5;
      sctx.beginPath(); sctx.arc(X, Y, 8, 0, 2 * Math.PI);
      sctx.fillStyle = CPK[at.el] || "#ccc"; sctx.fill(); sctx.strokeStyle = "#222"; sctx.lineWidth = 1; sctx.stroke();
      sctx.fillStyle = at.el === "N" || at.el === "C" ? "#fff" : "#111"; sctx.fillText(at.el, X, Y + 0.5);
      sctx.globalAlpha = 1;
    });
    // frame, axis labels, scale bar
    sctx.strokeStyle = "#8a92a3"; sctx.lineWidth = 1; sctx.strokeRect(x0, y0, W, H);
    sctx.fillStyle = "#4b5468"; sctx.font = "11px sans-serif"; sctx.textBaseline = "alphabetic";
    sctx.textAlign = "center"; sctx.fillText(AXN[u] + " →", x0 + W / 2, y0 + H + 16);
    sctx.save(); sctx.translate(x0 - 10, y0 + H / 2); sctx.rotate(-Math.PI / 2); sctx.fillText(AXN[w] + " →", 0, 0); sctx.restore();
    const bar = vol.hydrogen ? (ext[0] > 20 ? 5 : 1) : 1;
    sctx.fillStyle = f.kind === "signed" ? "#1d2330" : "#fff"; sctx.fillRect(x0 + 8, y0 + H - 12, bar * sc, 3);
    sctx.textAlign = "left"; sctx.fillText(bar + " Å", x0 + 8, y0 + H - 16);
    sctx.fillStyle = "#1d2330"; sctx.textAlign = "left"; sctx.font = "12px sans-serif";
    const planeName = { z: "xy", y: "xz", x: "yz" }[st.plane];
    sctx.fillText(`${planeName} plane, ${st.plane} = ${st.planeVal.toFixed(2)} Å — thick line = your iso-value`, 6, 13);
    // nodal-plane hint
    let gmax = 0; for (let k = 0; k < f.V.length; k++) gmax = Math.max(gmax, Math.abs(f.V[k]));
    let txt = "";
    if (f.kind === "signed" && st.fieldKey !== "drho" && vmaxAbs < 0.02 * gmax) txt = "ψ ≈ 0 everywhere on this plane: it is a nodal plane of the orbital. Pick another plane.";
    else if (f.kind === "signed") txt = st.fieldKey === "drho" ? "red = electrons gained (Δρ > 0), blue = lost (dashed contours)" : "red = ψ > 0, blue = ψ < 0 (dashed contours); the overall sign is arbitrary";
    else if (st.fieldKey === "elf") txt = "ELF: 1 = perfectly localised pair, 0.5 = like a uniform electron gas";
    else txt = "colour: log₁₀ of the density; contours every half decade";
    ui.sliceRead.textContent = txt;
  }

  // ---------------------------------------------------------------- readouts
  function isoReadout() {
    const vol = st.vol, f = vol.fields[st.fieldKey], iso = f.fromT(st.isoT);
    const dV = Math.pow(vol.h / BOHR, 3);                    // bohr³
    let s = "";
    if (st.fieldKey === "rho") {
      const m = vol.mol, N = m.nelectron;
      let below = 0; const V = f.V;
      for (let i = 0; i < V.length; i++) if (V[i] < iso) below += V[i];
      const inside = N - below * dV - m.n_outside_box;
      s = `iso ρ = ${fmtNum(iso)} e/bohr³ (${fmtNum(iso * A3)} e/Å³) · the surface encloses ${inside.toFixed(2)} of ${N} electrons (${(100 * inside / N).toFixed(1)} %)`;
    } else if (st.fieldKey === "drho") {
      let gp = 0, gn = 0; const V = f.V;
      for (let i = 0; i < V.length; i++) { if (V[i] > iso) gp += V[i]; else if (V[i] < -iso) gn += V[i]; }
      s = `iso Δρ = ±${fmtNum(iso)} e/bohr³ (±${fmtNum(iso * A3)} e/Å³) · charge inside red: +${(gp * dV).toFixed(2)} e, inside blue: ${(gn * dV).toFixed(2)} e`;
    } else if (f.kind === "signed") {
      let p = 0, tot = 0; const V = f.V;
      for (let i = 0; i < V.length; i++) { const q = V[i] * V[i]; tot += q; if (Math.abs(V[i]) > iso) p += q; }
      s = `iso ψ = ±${fmtNum(iso)} bohr⁻³ᐟ² · the red and blue surfaces together enclose ${(100 * p / tot).toFixed(1)} % of the probability |ψ|²`;
    } else if (st.fieldKey === "dens") {
      let p = 0, tot = 0; const V = f.V;
      for (let i = 0; i < V.length; i++) { tot += V[i]; if (V[i] > iso) p += V[i]; }
      s = `iso |ψ|² = ${fmtNum(iso)} bohr⁻³ · encloses ${(100 * p / tot).toFixed(1)} % of the probability`;
    } else {
      s = `iso ELF = ${iso.toFixed(2)} (dimensionless, 0…1)`;
    }
    return s;
  }

  function staticReadout() {
    const vol = st.vol;
    if (vol.hydrogen) {
      const o = vol.hydrogen, E = -0.5 / (o.n * o.n);
      ui.readout.innerHTML = `<div>Hydrogen ${o.lab.replace("_", "")} — exact solution of the non-relativistic Schrödinger equation:
        E<sub>n</sub> = −1/(2n²) Ha = ${(E * 27.211386).toFixed(3)} eV for n = ${o.n} · ${o.n - o.l - 1} radial node(s), ${o.l} angular nodal surface(s)</div>
        <div>∫|ψ|² dV on this ${H_N}³ grid = ${vol.norm.toFixed(4)} (exact: 1) · ψ in bohr⁻³ᐟ², lengths in Å</div>`;
      ui.note.textContent = "The nucleus is treated as infinitely heavy (the real proton mass shifts the energies by 0.05 %). " +
        "2p_x, 3d_xy and 3d_x²−y² are real combinations of the complex orbitals with m = ±1 or ±2; 2p_z and 3d_z² have m = 0. " +
        "All orbitals with the same n have the same energy — a degeneracy special to the 1/r potential.";
      return;
    }
    const m = vol.mol;
    const gap = m.lumo.energy_eV - m.homo.energy_eV;
    const deg = d => d > 1 ? ` (${d === 2 ? "doubly" : "triply"} degenerate)` : "";
    const el = m.atoms.map(a => a.el);
    const sgn = q => `${q >= 0 ? "+" : "−"}${Math.abs(q).toFixed(2)}`;
    const chg = arr => {                       // group symmetry-equivalent atoms: "C ×6 −0.05"
      const groups = [];
      arr.forEach((q, i) => {
        const g = groups.find(g => g.el === el[i] && Math.abs(g.q - q) < 0.005);
        if (g) g.n++; else groups.push({ el: el[i], q, n: 1 });
      });
      return groups.map(g => `${g.el}${g.n > 1 ? " ×" + g.n : ""} ${sgn(g.q)}`).join(", ");
    };
    const exp = m.exp_dipole_debye;
    const dip = exp > 0 ? `${m.dipole_abs_debye.toFixed(exp >= 2 ? 2 : 3)} D (experiment ${exp.toFixed(exp >= 2 ? 2 : 3)} D, NIST CCCBDB)` : `${m.dipole_abs_debye.toFixed(2)} D (zero by symmetry)`;
    ui.readout.innerHTML = `<div>${m.formula} · PBE0/def2-TZVPD · E = ${m.energy_hartree.toFixed(5)} Ha · ${m.nelectron} electrons</div>
      <div>HOMO ${m.homo.energy_eV.toFixed(2)} eV${deg(m.homo.degeneracy)} · LUMO ${m.lumo.energy_eV.toFixed(2)} eV${deg(m.lumo.degeneracy)} · Kohn–Sham gap ${gap.toFixed(2)} eV</div>
      <div>dipole ${dip}</div>
      <div>Hirshfeld charges: ${chg(m.charges_hirshfeld)} · (Mulliken: ${chg(m.charges_mulliken)})</div>`;
    let note = m.note;
    if ((st.fieldKey === "homo" && m.homo.degeneracy > 1) || (st.fieldKey === "lumo" && m.lumo.degeneracy > 1))
      note += " This orbital is degenerate: one member of the set is shown; any rotation within the set is an equally valid orbital (their summed density is what is physical).";
    if (st.fieldKey === "elf" && m.key === "h2") note += " H₂ has a single doubly occupied orbital, so ELF = 1 everywhere and there is no ELF isosurface to draw.";
    if (st.fieldKey === "lumo" && m.key === "lif") note += " The LiF LUMO is diffuse: about 5 % of it lies outside the box.";
    ui.note.textContent = note;
  }

  function updateIsoText() {
    ui.isoOut.textContent = fmtNum(st.vol.fields[st.fieldKey].fromT(st.isoT));
    ui.isoRead.textContent = isoReadout();
  }

  // ---------------------------------------------------------------- wiring
  let isoRange_ = null;
  function setupIsoSlider(keepValue) {
    const f = st.vol.fields[st.fieldKey];
    const R = isoRange(st.fieldKey, f);
    isoRange_ = R;
    ui.iso.min = R.lo; ui.iso.max = R.hi; ui.iso.step = (R.hi - R.lo) / 400;
    let def = R.def;
    if (def === null) {
      const psi = st.vol.hydrogen ? st.vol.fields.psi.V : f.V;
      // hydrogen: the textbook 90 % surface; molecular orbitals: 80 %, but not below 0.03 so that
      // diffuse LUMOs are not cut by the edge of the data box
      const c = st.vol.hydrogen ? isoForProbability(psi, 0.9) : Math.max(0.03, isoForProbability(psi, 0.8));
      def = Math.log10(st.fieldKey === "dens" ? c * c : c);
    }
    if (!keepValue) ui.iso.value = Math.max(R.lo, Math.min(R.hi, def));
    readIso();
  }
  function readIso() {
    const f = st.vol.fields[st.fieldKey];
    const x = +ui.iso.value;
    st.isoT = f.toT(isoRange_.log ? Math.pow(10, x) : x);
  }

  let pending = 0;
  function refresh(what) {
    // what: "all" | "iso" | "slice"
    if (pending) cancelAnimationFrame(pending);
    pending = requestAnimationFrame(() => {
      pending = 0;
      if (!st.vol) return;
      if (what !== "slice") {
        const ntri = buildSurfaces();
        if (st.fitH && st.vol.hydrogen && st.three) {          // frame the hydrogen orbital's surface
          st.fitH = false;
          st.hFitR = Math.max(0.6, 1.08 * Math.sqrt(st.surfR));
          fitCamera();
        }
        updateIsoText();
        if (st.three && ntri === 0) ui.isoRead.textContent += " · no surface at this value";
      }
      drawSlice();
    });
  }

  function setupPlane(defAxis, defVal) {
    st.plane = defAxis; ui.plane.value = defAxis;
    const vol = st.vol, a = AX[defAxis];
    ui.off.min = vol.origin[a]; ui.off.max = vol.origin[a] + (vol.dims[a] - 1) * vol.h; ui.off.step = vol.h / 4;
    st.planeVal = defVal; ui.off.value = defVal; ui.offOut.textContent = defVal.toFixed(2) + " Å";
  }

  function fillFields(list) {
    ui.field.innerHTML = list.map(f => `<option value="${f.key}">${f.label}</option>`).join("");
  }

  async function selectSystem(key) {
    if (key === "hydrogen") {
      fillFields(H_FIELDS);
      if (!["psi", "dens"].includes(st.fieldKey)) st.fieldKey = "psi";
      ui.field.value = st.fieldKey;
      ui.orbLab.style.display = "";
      selectHydrogen(st.hOrb);
      return;
    }
    ui.orbLab.style.display = "none";
    fillFields(MOL_FIELDS);
    if (!MOL_FIELDS.some(f => f.key === st.fieldKey)) st.fieldKey = "rho";
    ui.field.value = st.fieldKey;
    const m = st.man.molecules.find(x => x.key === key);
    if (!st.mols[key]) {
      msg("Loading " + m.formula + " …");
      const r = await fetch(DATA + m.file);
      if (!r.ok) throw new Error("HTTP " + r.status);
      st.mols[key] = decodeMolecule(m, await r.arrayBuffer());
      msg("");
    }
    st.vol = st.mols[key];
    buildAtoms(m.atoms, m.bonds);
    fitCamera();
    setupPlane(m.default_plane.axis, m.default_plane.value);
    setupIsoSlider(false);
    staticReadout();
    refresh("all");
  }

  function selectHydrogen(id) {
    const orb = H_ORBS.find(o => o.id === id);
    st.hOrb = id; ui.orb.value = id;
    st.vol = hydrogenVolume(orb);
    buildAtoms([{ el: "H", xyz: [0, 0, 0], small: true, label: "p⁺" }], []);
    st.fitH = true;
    setupPlane(orb.plane, 0);
    setupIsoSlider(false);
    staticReadout();
    refresh("all");
  }

  function wire() {
    ui.sys.addEventListener("change", () => selectSystem(ui.sys.value).catch(fail));
    ui.field.addEventListener("change", () => { st.fieldKey = ui.field.value; setupIsoSlider(false); staticReadout(); refresh("all"); });
    ui.orb.addEventListener("change", () => selectHydrogen(ui.orb.value));
    ui.iso.addEventListener("input", () => { readIso(); refresh("iso"); });
    ui.transp.addEventListener("change", () => refresh("all"));
    ui.atoms.addEventListener("change", () => { if (st.three) st.three.molGroup.visible = ui.atoms.checked; });
    ui.lbl.addEventListener("change", () => { ui.labels.style.display = ui.lbl.checked ? "" : "none"; });
    ui.spin.addEventListener("change", () => { if (st.three) st.three.controls.autoRotate = ui.spin.checked; });
    ui.reset.addEventListener("click", () => fitCamera());
    ui.plane.addEventListener("change", () => setupPlane(ui.plane.value, 0) || refresh("slice"));
    ui.off.addEventListener("input", () => { st.planeVal = +ui.off.value; ui.offOut.textContent = st.planeVal.toFixed(2) + " Å"; refresh("slice"); });
  }

  function fail(e) {
    console.error(e);
    msg("Could not load the density data (" + (e && e.message ? e.message : e) + "). The rest of the page is unaffected.");
  }

  async function start() {
    if (st.loaded) return;
    st.loaded = true;
    msg("Loading …");
    ui.orb.innerHTML = H_ORBS.map(o => `<option value="${o.id}">${o.lab.replace("_", "")}</option>`).join("");
    // 3D (optional) and data (needed) in parallel
    const threeP = initThree().then(t => { st.three = t; return null; }, e => e);
    let man;
    try {
      const r = await fetch(DATA + "manifest.json");
      if (!r.ok) throw new Error("HTTP " + r.status);
      man = await r.json();
    } catch (e) { fail(e); return; }
    st.man = man;
    ui.sys.innerHTML = man.molecules.map(m => `<option value="${m.key}">${m.formula} — ${m.name}</option>`).join("") +
      `<option value="hydrogen">H atom — exact orbitals</option>`;
    const err = await threeP;
    wire();
    ui.sys.value = "h2o";
    try { await selectSystem("h2o"); } catch (e) { fail(e); return; }
    if (err) {
      ui.view.classList.add("dftv-off");
      msg(err.message === "nowebgl"
        ? "3D view unavailable: WebGL is switched off or not supported in this browser. The slice panel still shows the same data."
        : "3D view unavailable: the three.js library could not be loaded from the CDN (offline?). The slice panel still shows the same data.");
    } else {
      ui.spin.checked = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      st.three.controls.autoRotate = ui.spin.checked;
      st.three.setRunning(st.visible);
    }
  }

  // lazy start when near the viewport; pause rendering when off-screen
  const near = new IntersectionObserver(es => {
    if (es.some(e => e.isIntersecting)) { near.disconnect(); start(); }
  }, { rootMargin: "600px 0px" });
  near.observe(root);
  Site.whenVisible(ui.view, () => { st.visible = true; if (st.three) st.three.setRunning(true); },
    () => { st.visible = false; if (st.three) st.three.setRunning(false); });
})();
