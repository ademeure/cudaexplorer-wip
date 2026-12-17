// Entry point for bundling h5web + React into a single self-contained script.
// Exposes everything the viewer template needs as window globals.

import React from 'react';
import { createRoot } from 'react-dom/client';
import { App } from '@h5web/app';
import { H5WasmBufferProvider, H5WasmLocalFileProvider } from '@h5web/h5wasm';

window.__h5bundle = {
  React,
  createRoot,
  App,
  H5WasmBufferProvider,
  H5WasmLocalFileProvider,
};
