# Third-party libraries

Copies of these libraries are kept here so the site works without any external server.
All four are released under the MIT licence; the full licence texts are in each folder
(KaTeX `LICENSE`, three.js `LICENSE`, marked `LICENSE.md`) or reproduced below (mermaid).

| Library | Version | Used for | Source |
|---|---|---|---|
| [KaTeX](https://katex.org) | 0.16.11 | rendering the maths on every page (`katex.min.js`, `katex.min.css`, `contrib/auto-render.min.js`, `fonts/`) | npm `katex@0.16.11` |
| [three.js](https://threejs.org) | 0.160.0 | the 3D electron-density viewer (`build/three.module.js`, `examples/jsm/controls/OrbitControls.js`, `examples/jsm/objects/MarchingCubes.js`) | npm `three@0.160.0` |
| [mermaid](https://mermaid.js.org) | 10.9.8 | the FEM flowchart (`mermaid.min.js`) | npm `mermaid@10.9.8` |
| [marked](https://marked.js.org) | 12.0.2 | rendering the nonlinear-solvers notes from Markdown (`marked.min.js`) | npm `marked@12.0.2` |

To update one, replace its folder with the same files from the new npm version and change the
paths in `assets/js/site.js` (KaTeX), `levels/electronic.html` (three.js import map),
`methods/fem.html` (mermaid) and `methods/solving-methods.html` (marked).

## mermaid licence

The MIT License (MIT)

Copyright (c) 2014 - 2022 Knut Sveidqvist

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation files (the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge, publish, distribute,
sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT
OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.