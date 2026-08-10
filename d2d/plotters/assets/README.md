# assets

Empty on purpose. A `3Dmol-min.js` dropped here is inlined into every 3D view
instead of being fetched from a CDN, which makes the pages work with no
network — on a cluster, or over a connection that blocks one:

```bash
curl -o 3Dmol-min.js https://cdnjs.cloudflare.com/ajax/libs/3Dmol/2.0.4/3Dmol-min.js
```

It is about 500 kB, and every page written afterwards carries a copy of it.
`D2D_3DMOL=/path/to/3Dmol-min.js` names one somewhere else, `javascript=<path>`
names one for a single plot, and `javascript='cdn'` asks for the CDN even when
a copy is here.
