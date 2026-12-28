import { createRequire } from 'node:module';
import { apis } from '../env.js';

const ORT_SYMBOL = Symbol.for('onnxruntime');

let ONNX_NODE = null;
if (!(ORT_SYMBOL in globalThis) && apis.IS_NODE_ENV) {
    // Prefer this module's URL: `node -e` can expose the caller's __filename to ESM.
    // esbuild replaces import.meta with an empty object in CommonJS, where __filename is local.
    const requireFromHere = createRequire(import.meta.url ?? __filename);

    // Disable POSIX telemetry before loading the native binding.
    process.env.ORT_DISABLE_TELEMETRY = '1';

    ONNX_NODE = requireFromHere('onnxruntime-node');
}

export default ONNX_NODE;
