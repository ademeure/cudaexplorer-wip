# Third-party licences (`h5web_bundle`)

The compiled viewer bundle (`h5web_bundle.js` and `h5web_styles.css`) is built from the npm
packages pinned in `package-lock.json`. The table lists every package that lockfile installs except
the build-only dev dependencies (esbuild and its per-platform binaries), each with its version and
the licence identifier the package declares. It was generated from `package-lock.json` (one row per
entry not marked `dev`), so regenerate it whenever the lockfile changes.

Each package's full licence text ships inside that package (its `LICENSE` file, under
`node_modules/<package>/` after `npm ci` in this folder), and `h5web.txt` in this folder collects
them all. Anyone who redistributes the bundle must include those texts with it. The standalone
KernelBox accuracy report (`python -m kernelbox.report`) embeds the bundle only together with
`h5web.txt`, in a collapsed notices section at the end of the page.

`h5wasm` declares `SEE LICENSE IN LICENSE.txt`, and that file has two parts. The first is NIST's
software statement for h5wasm itself. It allows use, copying and distribution provided the entire
notice is kept intact, asks that modified works carry a notice of the date and nature of each
change, asks everyone to acknowledge NIST as the source, and notes that software developed by NIST
employees is not subject to copyright protection in the United States. The second is the BSD-style
copyright notice and licence terms of the HDF5 library compiled into its WebAssembly build,
including the UC LLNL statement. It is not an MIT licence. The HDF5 terms refer to LBNL's
copyright notice and licensing terms in a separate `COPYING_LBNL_HDF5` file, or at the HDF Group
URL they give. The h5wasm package does not ship that file, so `h5web.txt` does not include it.

| Package | Version | Licence |
|---|---|---|
| `@babel/runtime` | 7.29.2 | MIT |
| `@floating-ui/core` | 1.7.5 | MIT |
| `@floating-ui/dom` | 1.7.6 | MIT |
| `@floating-ui/react-dom` | 2.1.8 | MIT |
| `@floating-ui/react` | 0.27.16 | MIT |
| `@floating-ui/utils` | 0.2.11 | MIT |
| `@h5web/app` | 16.0.1 | MIT |
| `@h5web/h5wasm` | 16.0.1 | MIT |
| `@h5web/lib` | 16.0.1 | MIT |
| `@react-hookz/web` | 25.1.1 | MIT |
| `@react-three/fiber` | 8.18.0 | MIT |
| `@types/d3-array` | 3.0.3 | MIT |
| `@types/d3-array` | 3.2.2 | MIT |
| `@types/d3-color` | 3.1.0 | MIT |
| `@types/d3-color` | 3.1.3 | MIT |
| `@types/d3-delaunay` | 6.0.1 | MIT |
| `@types/d3-format` | 3.0.1 | MIT |
| `@types/d3-format` | 3.0.4 | MIT |
| `@types/d3-geo` | 3.1.0 | MIT |
| `@types/d3-interpolate` | 3.0.1 | MIT |
| `@types/d3-interpolate` | 3.0.4 | MIT |
| `@types/d3-path` | 1.0.11 | MIT |
| `@types/d3-scale-chromatic` | 3.1.0 | MIT |
| `@types/d3-scale` | 4.0.2 | MIT |
| `@types/d3-scale` | 4.0.9 | MIT |
| `@types/d3-shape` | 1.3.12 | MIT |
| `@types/d3-time-format` | 2.1.0 | MIT |
| `@types/d3-time` | 3.0.0 | MIT |
| `@types/d3-time` | 3.0.4 | MIT |
| `@types/geojson` | 7946.0.16 | MIT |
| `@types/lodash` | 4.17.24 | MIT |
| `@types/ndarray` | 1.0.14 | MIT |
| `@types/prop-types` | 15.7.15 | MIT |
| `@types/react-dom` | 19.2.3 | MIT |
| `@types/react-measure` | 2.0.12 | MIT |
| `@types/react-reconciler` | 0.26.7 | MIT |
| `@types/react-reconciler` | 0.28.9 | MIT |
| `@types/react-slider` | 1.3.6 | MIT |
| `@types/react` | 18.3.28 | MIT |
| `@types/react` | 19.2.14 | MIT |
| `@types/webxr` | 0.5.24 | MIT |
| `@ver0/deep-equal` | 1.0.1 | MIT |
| `@visx/axis` | 3.12.0 | MIT |
| `@visx/bounds` | 3.12.0 | MIT |
| `@visx/curve` | 3.12.0 | MIT |
| `@visx/drag` | 3.12.0 | MIT |
| `@visx/event` | 3.12.0 | MIT |
| `@visx/grid` | 3.12.0 | MIT |
| `@visx/group` | 3.12.0 | MIT |
| `@visx/point` | 3.12.0 | MIT |
| `@visx/scale` | 3.12.0 | MIT |
| `@visx/shape` | 3.12.0 | MIT |
| `@visx/text` | 3.12.0 | MIT |
| `@visx/tooltip` | 3.12.0 | MIT |
| `@visx/vendor` | 3.12.0 | MIT and ISC |
| `balanced-match` | 0.4.2 | MIT |
| `balanced-match` | 1.0.2 | MIT |
| `base64-js` | 1.5.1 | MIT |
| `buffer` | 6.0.3 | MIT |
| `classnames` | 2.5.1 | MIT |
| `comlink` | 4.4.2 | Apache-2.0 |
| `csstype` | 3.2.3 | MIT |
| `cwise-compiler` | 1.1.3 | MIT |
| `d3-array` | 3.2.1 | ISC |
| `d3-array` | 3.2.4 | ISC |
| `d3-color` | 3.1.0 | ISC |
| `d3-delaunay` | 6.0.2 | ISC |
| `d3-format` | 3.1.0 | ISC |
| `d3-geo` | 3.1.0 | ISC |
| `d3-interpolate` | 3.0.1 | ISC |
| `d3-path` | 1.0.9 | BSD-3-Clause |
| `d3-scale-chromatic` | 3.1.0 | ISC |
| `d3-scale` | 4.0.2 | ISC |
| `d3-shape` | 1.3.7 | BSD-3-Clause |
| `d3-time-format` | 4.1.0 | ISC |
| `d3-time` | 3.1.0 | ISC |
| `delaunator` | 5.1.0 | ISC |
| `get-node-dimensions` | 1.2.1 | MIT |
| `h5wasm` | 0.8.7 | SEE LICENSE IN LICENSE.txt |
| `ieee754` | 1.2.1 | BSD-3-Clause |
| `internmap` | 2.0.3 | ISC |
| `iota-array` | 1.0.0 | MIT |
| `is-buffer` | 1.1.6 | MIT |
| `its-fine` | 1.2.5 | MIT |
| `js-tokens` | 4.0.0 | MIT |
| `lodash.throttle` | 4.1.1 | MIT |
| `lodash` | 4.18.1 | MIT |
| `loose-envify` | 1.4.0 | MIT |
| `math-expression-evaluator` | 1.4.0 | MIT |
| `nanoid` | 5.1.6 | MIT |
| `ndarray-ops` | 1.2.2 | MIT |
| `ndarray` | 1.0.19 | MIT |
| `object-assign` | 4.1.1 | MIT |
| `prop-types` | 15.8.1 | MIT |
| `react-dom` | 18.3.1 | MIT |
| `react-error-boundary` | 6.0.0 | MIT |
| `react-icons` | 5.4.0 | MIT |
| `react-is` | 16.13.1 | MIT |
| `react-is` | 18.3.1 | MIT |
| `react-keyed-flatten-children` | 5.0.1 | MIT |
| `react-measure` | 2.5.2 | MIT |
| `react-reconciler` | 0.27.0 | MIT |
| `react-reflex` | 4.2.7 | MIT |
| `react-slider` | 2.0.6 | MIT |
| `react-use-measure` | 2.1.7 | MIT |
| `react-window` | 2.2.1 | MIT |
| `react` | 18.3.1 | MIT |
| `reduce-css-calc` | 1.3.0 | MIT |
| `reduce-function-call` | 1.0.3 | MIT |
| `resize-observer-polyfill` | 1.5.1 | MIT |
| `robust-predicates` | 3.0.3 | Unlicense |
| `scheduler` | 0.21.0 | MIT |
| `scheduler` | 0.23.2 | MIT |
| `suspend-react` | 0.1.3 | MIT |
| `tabbable` | 6.4.0 | MIT |
| `three` | 0.181.0 | MIT |
| `uniq` | 1.0.1 | MIT |
| `zustand` | 3.7.2 | MIT |
| `zustand` | 5.0.8 | MIT |
