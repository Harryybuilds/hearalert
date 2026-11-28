/*
 * run-impulse.js — HearAlert
 * ---------------------------------------------------------------------------
 * Thin JavaScript wrapper around the Edge Impulse WebAssembly export
 * (edge-impulse-standalone.js + edge-impulse-standalone.wasm).
 *
 * Adapted from the pattern in Edge Impulse's "Run WebAssembly library
 * (browser)" tutorial (Edge Impulse, n.d.). The Edge Impulse export defines a
 * global `Module` object (Emscripten); this class waits for it to finish
 * loading, copies audio samples into WebAssembly memory and runs the full
 * impulse (MFE DSP block + neural network) in one call.
 *
 * Reference:
 *   Edge Impulse. (n.d.). Run WebAssembly library (browser).
 *   https://docs.edgeimpulse.com/hardware/deployments/run-webassembly-browser
 * ---------------------------------------------------------------------------
 */

/* global Module */

class EdgeImpulseClassifier {
  constructor() {
    this._initialized = false;
  }

  /**
   * Resolve once the WebAssembly runtime is ready.
   * Handles the case where the runtime finished loading before init() was
   * called (Module.calledRun is set by Emscripten when that happens).
   */
  init() {
    if (this._initialized) return Promise.resolve();

    return new Promise((resolve, reject) => {
      if (typeof Module === 'undefined') {
        reject(new Error(
          'edge-impulse-standalone.js not found. Copy the two files from your ' +
          'Edge Impulse WebAssembly export into this folder.'));
        return;
      }

      const finish = () => {
        // Newer SDK versions expose an explicit init() that must run once.
        if (typeof Module.init === 'function') Module.init();
        this._initialized = true;
        resolve();
      };

      if (Module.calledRun) {
        finish();
      } else {
        Module.onRuntimeInitialized = finish;
      }
    });
  }

  /**
   * Impulse metadata baked into the export, e.g.
   * { sensor, frequency: 16000, input_features_count: 16000, ... }
   */
  getProperties() {
    return Module.get_properties();
  }

  /**
   * Run DSP + inference on one window of raw features.
   * For audio impulses the raw features are PCM samples in int16 range
   * (-32768 … 32767), exactly as shown under "Raw features" in the Studio.
   *
   * @param {ArrayLike<number>} rawData  one window (input_features_count values)
   * @returns {{anomaly:number, results:{label:string, value:number}[]}}
   */
  classify(rawData, debug = false) {
    if (!this._initialized) throw new Error('Classifier is not initialised');

    // Copy the samples into the WebAssembly heap as 32-bit floats.
    const floats = rawData instanceof Float32Array ? rawData : new Float32Array(rawData);
    const numBytes = floats.length * floats.BYTES_PER_ELEMENT;
    const ptr = Module._malloc(numBytes);
    const heapView = new Uint8Array(Module.HEAPU8.buffer, ptr, numBytes);
    heapView.set(new Uint8Array(floats.buffer, floats.byteOffset, numBytes));

    let ret;
    try {
      ret = Module.run_classifier(heapView.byteOffset, floats.length, debug);
    } finally {
      Module._free(ptr); // always release heap memory, even on error
    }

    if (ret.result !== 0) {
      throw new Error('Classification failed (Edge Impulse error code ' + ret.result + ')');
    }

    // Convert the Emscripten vector into a plain JS object, freeing as we go.
    const out = { anomaly: ret.anomaly, results: [] };
    for (let i = 0; i < ret.size(); i++) {
      const c = ret.get(i);
      out.results.push({ label: c.label, value: c.value });
      if (typeof c.delete === 'function') c.delete();
    }
    if (typeof ret.delete === 'function') ret.delete();
    return out;
  }
}
