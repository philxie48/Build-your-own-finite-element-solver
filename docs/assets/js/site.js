/* Simulation Encyclopedia — shared page chrome.
   Each page sets <body data-root="./" or "../" data-page="<id>">,
   puts <div id="site-nav"></div> at the top and <div id="site-footer"></div> at the bottom,
   and loads this script. It builds the navigation, renders KaTeX math ($...$, $$...$$),
   and builds the prev/next pager.                                                         */
(function () {
  // Site structure: sections in reading order, pages in reading order within each section.
  // The prev/next pager walks this list; the top bar shows sections, the second bar the current section's pages.
  const SECTIONS = [
    { id: "modelling", title: "1 · Modelling", href: "modelling/index.html", color: "var(--c-model)" },
    { id: "levels", title: "2 · Levels", href: "levels/electronic.html", color: "var(--c-cont)" },
    { id: "physics", title: "3 · Physics", href: "physics/index.html", color: "var(--c-phys)" },
    { id: "methods", title: "4 · Methods", href: "methods/index.html", color: "var(--c-fem)" },
    { id: "projects", title: "5 · Projects", href: "projects/index.html", color: "var(--c-fvm)" },
    { id: "map", title: "6 · Map", href: "map.html", color: "var(--ink)" },
  ];
  const PAGES = [
    { id: "home", href: "index.html", title: "Home", section: null },
    { id: "modelling", href: "modelling/index.html", title: "Overview", section: "modelling" },
    { id: "m-problem", href: "modelling/problem-to-model.html", title: "From problem to model", section: "modelling" },
    { id: "m-scale", href: "modelling/choosing-scale.html", title: "Choosing the scale", section: "modelling" },
    { id: "m-equations", href: "modelling/choosing-equations.html", title: "Choosing the equations", section: "modelling" },
    { id: "m-simplify", href: "modelling/simplifying.html", title: "Simplifying", section: "modelling" },
    { id: "m-data", href: "modelling/parameters-and-data.html", title: "BCs, parameters & data", section: "modelling" },
    { id: "m-coupling", href: "modelling/coupling.html", title: "Coupling decisions", section: "modelling" },
    { id: "m-validation", href: "modelling/validation.html", title: "Verification & validation", section: "modelling" },
    { id: "electronic", href: "levels/electronic.html", title: "Electronic (DFT)", section: "levels", color: "var(--c-elec)" },
    { id: "atomistic", href: "levels/atomistic.html", title: "Atomistic (MD/MC)", section: "levels", color: "var(--c-atom)" },
    { id: "mesoscale", href: "levels/mesoscale.html", title: "Mesoscale (microstructure)", section: "levels", color: "var(--c-meso)" },
    { id: "continuum", href: "levels/continuum.html", title: "Continuum", section: "levels", color: "var(--c-cont)" },
    { id: "physics", href: "physics/index.html", title: "Overview", section: "physics" },
    { id: "ph-heat", href: "physics/heat.html", title: "Heat", section: "physics" },
    { id: "ph-solid", href: "physics/solid-mechanics.html", title: "Solid mechanics", section: "physics" },
    { id: "ph-fluid", href: "physics/fluid-flow.html", title: "Fluid flow", section: "physics" },
    { id: "ph-mass", href: "physics/mass-transport.html", title: "Mass transport", section: "physics" },
    { id: "ph-elec", href: "physics/electricity.html", title: "Electricity", section: "physics" },
    { id: "ph-mag", href: "physics/magnetism.html", title: "Magnetism & EM waves", section: "physics" },
    { id: "phase-field", href: "physics/phase-field.html", title: "Phase field", section: "physics" },
    { id: "methods", href: "methods/index.html", title: "Catalogue", section: "methods" },
    { id: "fdm", href: "methods/fdm.html", title: "Finite difference", section: "methods", color: "var(--c-fdm)" },
    { id: "fvm", href: "methods/fvm.html", title: "Finite volume", section: "methods", color: "var(--c-fvm)" },
    { id: "fem", href: "methods/fem.html", title: "Finite element", section: "methods", color: "var(--c-fem)" },
    { id: "advanced-disc", href: "methods/advanced-discretisation.html", title: "Spectral, DG, IGA, BEM", section: "methods" },
    { id: "meshless", href: "methods/meshless-particle.html", title: "Meshless & lattice Boltzmann", section: "methods" },
    { id: "sampling", href: "methods/sampling-dynamics.html", title: "Particles & sampling", section: "methods" },
    { id: "electronic-methods", href: "methods/electronic-methods.html", title: "Electronic-structure methods", section: "methods" },
    { id: "time-integration", href: "methods/time-integration.html", title: "Time integration", section: "methods" },
    { id: "linear-algebra", href: "methods/linear-algebra.html", title: "Linear & eigen solvers", section: "methods" },
    { id: "nonlinear", href: "methods/solving-methods.html", title: "Nonlinear solvers & coupling", section: "methods", color: "var(--ink-soft)" },
    { id: "multiscale", href: "methods/multiscale-coupling.html", title: "Multiscale coupling", section: "methods" },
    { id: "verification", href: "methods/verification.html", title: "Verification", section: "methods" },
    { id: "ml", href: "methods/machine-learning.html", title: "Machine learning", section: "methods" },
    { id: "projects", href: "projects/index.html", title: "All projects", section: "projects" },
    { id: "compare", href: "projects/three-discretisations.html", title: "1 · Three discretisations", section: "projects" },
    { id: "p-md", href: "projects/md-code.html", title: "2 · MD code", section: "projects" },
    { id: "p-pf", href: "projects/phase-field-solver.html", title: "3 · Phase-field solver", section: "projects" },
    { id: "p-nlfem", href: "projects/nonlinear-fem.html", title: "4 · Nonlinear FEM", section: "projects" },
    { id: "p-frac", href: "projects/coupled-fracture.html", title: "5 · Coupled fracture", section: "projects" },
    { id: "p-cfd", href: "projects/cfd-solver.html", title: "6 · CFD solver", section: "projects" },
    { id: "map", href: "map.html", title: "Levels & physics × methods", section: "map" },
  ];

  const body = document.body;
  const root = body.dataset.root || "./";
  const current = body.dataset.page || "";
  const curPage = PAGES.find(p => p.id === current);
  const curSection = curPage ? curPage.section : null;

  // ---- navigation ----
  const nav = document.getElementById("site-nav");
  if (nav) {
    let html = `<nav class="topnav"><div class="topnav-inner">
      <a class="brand" href="${root}index.html">Simulation <span>Encyclopedia</span></a><div class="navgroup">`;
    for (const s of SECTIONS) {
      html += `<a class="navlink${s.id === curSection ? " active" : ""}" href="${root}${s.href}">` +
              `<span class="dot" style="background:${s.color}"></span>${s.title}</a>`;
    }
    html += `</div></div>`;
    const sub = PAGES.filter(p => curSection && p.section === curSection);
    if (sub.length > 1) {
      html += `<div class="subnav"><div class="topnav-inner">`;
      for (const p of sub) {
        html += `<a class="sublink${p.id === current ? " active" : ""}" href="${root}${p.href}">` +
                (p.color ? `<span class="dot" style="background:${p.color}"></span>` : "") + `${p.title}</a>`;
      }
      html += `</div></div>`;
    }
    html += `</nav>`;
    nav.outerHTML = html;
  }

  // ---- footer ----
  const foot = document.getElementById("site-footer");
  if (foot) {
    foot.outerHTML = `<footer class="site-footer"><div class="inner">
      <p class="contact-line"><a href="${root}contact.html"${current === "contact" ? ' aria-current="page"' : ""}>Contact</a>
        <a href="https://github.com/philxie48/simulation-encyclopedia">Code on GitHub</a>
        <span>Researcher: DuoDuo</span>
        <span>Assistant's email: <a href="mailto:bxiework65@gmail.com">bxiework65@gmail.com</a></span></p>
      <p class="accuracy-note">This is a learning resource and may contain mistakes. Check the cited sources before using anything here
        for real design or research. Found an error? Please <a href="mailto:bxiework65@gmail.com">email us</a>.</p>
      Simulation Encyclopedia — from electrons to engineering parts. Interactive demos run in your browser;
      the reference solvers are in the <a href="https://github.com/philxie48/simulation-encyclopedia/tree/main/solvers"><code>solvers/</code></a> folder of the repository.
      <p class="licence-note">© 2026 BX. Text and figures: <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>.
        Code: <a href="https://github.com/philxie48/simulation-encyclopedia/blob/main/LICENSE">MIT</a>. <a href="https://github.com/philxie48/simulation-encyclopedia/blob/main/LICENSE-CONTENT.md">Details</a></p>
    </div></footer>`;
  }

  // ---- prev / next pager ----
  const pager = document.getElementById("site-pager");
  if (pager) {
    const i = PAGES.findIndex(p => p.id === current);
    const prev = i > 0 ? PAGES[i - 1] : null;
    const next = i >= 0 && i < PAGES.length - 1 ? PAGES[i + 1] : null;
    pager.outerHTML = `<div class="pager">
      ${prev ? `<a href="${root}${prev.href}">← ${prev.title}</a>` : "<span></span>"}
      ${next ? `<a href="${root}${next.href}">${next.title} →</a>` : "<span></span>"}
    </div>`;
  }

  // ---- KaTeX (local copy in assets/vendor) ----
  function loadCSS(href) { const l = document.createElement("link"); l.rel = "stylesheet"; l.href = href; document.head.appendChild(l); }
  function loadJS(src) { return new Promise((res, rej) => { const s = document.createElement("script"); s.src = src; s.onload = res; s.onerror = rej; document.head.appendChild(s); }); }
  const K = root + "assets/vendor/katex-0.16.11/";   // local copy (MIT), no CDN needed
  window.SiteMath = {
    ready: (async () => {
      loadCSS(K + "katex.min.css");
      await loadJS(K + "katex.min.js");
      await loadJS(K + "contrib/auto-render.min.js");
    })(),
    render(el) {
      return this.ready.then(() => window.renderMathInElement(el || document.body, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "\\[", right: "\\]", display: true },
          { left: "$", right: "$", display: false },
          { left: "\\(", right: "\\)", display: false },
        ],
        ignoredTags: ["script", "noscript", "style", "textarea", "pre", "code"],
        throwOnError: false,
      }));
    },
  };
  if (!body.hasAttribute("data-no-auto-math")) {
    document.addEventListener("DOMContentLoaded", () => window.SiteMath.render(document.body));
    if (document.readyState !== "loading") window.SiteMath.render(document.body);
  }

  // ---- start gate for live simulations (see Site.whenVisible) ----
  const gates = [];
  function gateFor(host) {
    let g = gates.find(x => x.host === host);
    if (g) return g;
    g = { host, subs: [], armed: false, veil: null };
    gates.push(g);
    if (getComputedStyle(host).position === "static") host.style.position = "relative";
    const veil = document.createElement("div");
    veil.className = "sim-gate";
    const label = host.dataset.gateLabel || "Start simulation";
    g.resumeLabel = label.replace(/^Start/, "Resume");
    veil.innerHTML = '<button type="button" class="sim-gate-btn">▶ <span></span></button>' +
      '<span class="sim-gate-note">runs live in your browser · one demo at a time</span>';
    veil.querySelector("span").textContent = label;
    veil.addEventListener("click", () => arm(g));
    host.appendChild(veil);
    g.veil = veil;
    return g;
  }
  function arm(g) {
    gates.forEach(o => {                      // pause every other running simulation
      if (o === g || !o.armed) return;
      o.armed = false;
      o.subs.forEach(s => { if (s.onHide) s.onHide(); });
      o.veil.querySelector("span").textContent = o.resumeLabel;
      o.veil.style.display = "";
    });
    g.armed = true;
    g.veil.style.display = "none";
    g.subs.forEach(s => { if (s.visible) s.onShow(); });
  }

  // ---- helpers shared by widgets ----
  window.Site = {
    /** Size a canvas for crisp drawing on HiDPI screens; returns the 2D context in CSS pixels. */
    setupCanvas(canvas, cssW, cssH) {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(cssW * dpr);
      canvas.height = Math.round(cssH * dpr);
      canvas.style.aspectRatio = `${cssW} / ${cssH}`;
      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      return ctx;
    },
    /** Bind a range input to an <output> and a callback. */
    bindRange(input, output, fmt, onChange) {
      const f = fmt || (v => v);
      const upd = () => { if (output) output.textContent = f(+input.value); if (onChange) onChange(+input.value); };
      input.addEventListener("input", upd); upd();
    },
    /** Run an animation loop only after the reader starts it, and only while it is on screen.
     *  Every live simulation is "gated": it shows its first frame under a Start button and
     *  computes nothing until the button is pressed. Starting one simulation pauses any other
     *  running one (it gets a Resume button), so at most one simulation runs at a time. */
    whenVisible(el, onShow, onHide) {
      const host = (el.closest && el.closest(".widget")) || el;
      const g = gateFor(host);
      const sub = { onShow, onHide, visible: false, previewed: false };
      g.subs.push(sub);
      const io = new IntersectionObserver(es => es.forEach(e => {
        sub.visible = e.isIntersecting;
        if (!g.armed) {
          // first time on screen: run a few frames so the reader sees the starting state, then stop
          if (e.isIntersecting && !sub.previewed) {
            sub.previewed = true;
            onShow();
            setTimeout(() => { if (!g.armed && onHide) onHide(); }, 120);
          }
          return;
        }
        if (e.isIntersecting) onShow(); else if (onHide) onHide();
      }));
      io.observe(el);
    },
    /** Map a value in [0,1] to an RGB colour on a perceptual-ish ramp (dark blue → teal → yellow). */
    colormap(t) {
      t = Math.max(0, Math.min(1, t));
      const stops = [[13, 8, 135], [84, 2, 163], [139, 10, 165], [185, 50, 137], [219, 92, 104], [244, 136, 73], [254, 188, 43], [240, 249, 33]];
      const x = t * (stops.length - 1), i = Math.min(Math.floor(x), stops.length - 2), f = x - i;
      const a = stops[i], b = stops[i + 1];
      return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
    },
    /** Diverging colormap for values in [-1,1] (blue → white → red). */
    diverging(t) {
      t = Math.max(-1, Math.min(1, t));
      if (t < 0) { const f = -t; return [255 - 196 * f, 255 - 146 * f, 255 - 75 * f]; }
      return [255 - 39 * t, 255 - 184 * t, 255 - 196 * t];
    },
  };
})();
