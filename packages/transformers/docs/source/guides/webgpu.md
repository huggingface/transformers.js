# Running models on WebGPU

WebGPU is a web standard for accelerated graphics and compute. The [API](https://developer.mozilla.org/en-US/docs/Web/API/WebGPU_API) enables web developers to use the underlying system's GPU to carry out high-performance computations directly in the browser. WebGPU is the successor to [WebGL](https://developer.mozilla.org/en-US/docs/Web/API/WebGL_API) and provides significantly better performance, because it allows for more direct interaction with modern GPUs. It also supports general-purpose GPU computation, making it well suited for machine learning.

> [!WARNING]
> As of March 2026, global WebGPU support is around 85% (according to [caniuse.com](https://caniuse.com/webgpu)), meaning some users may not be able to use the API.
>
> If the following demos do not work in your browser, you may need to enable it using a feature flag:
>
> - Firefox: with the `dom.webgpu.enabled` flag (see [here](https://developer.mozilla.org/en-US/docs/Mozilla/Firefox/Experimental_features#:~:text=tested%20by%20Firefox.-,WebGPU%20API,-The%20WebGPU%20API)).
> - Safari: support is version-dependent, with partial support in recent desktop Safari and support in recent iOS Safari.
> - Older Chromium browsers (on Windows, macOS, Linux): with the `enable-unsafe-webgpu` flag (see [here](https://developer.chrome.com/docs/web-platform/webgpu/troubleshooting-tips)).

## Usage

Thanks to our collaboration with [ONNX Runtime Web](https://www.npmjs.com/package/onnxruntime-web), enabling WebGPU acceleration is as simple as setting `device: 'webgpu'` when loading a model. Let's see some examples!

**Example:** Compute text embeddings on WebGPU

```js
import { pipeline } from "@huggingface/transformers";

// Create a feature-extraction pipeline
const extractor = await pipeline(
  "feature-extraction",
  "mixedbread-ai/mxbai-embed-xsmall-v1",
  { device: "webgpu" },
);

// Compute embeddings
const texts = ["Hello world!", "This is an example sentence."];
const embeddings = await extractor(texts, { pooling: "mean", normalize: true });
console.log(embeddings.tolist());
// [
//   [-0.016986183822155, 0.03228696808218956, -0.0013630966423079371, ... ],
//   [0.09050482511520386, 0.07207386940717697, 0.05762749910354614, ... ],
// ]
```

**Example:** Perform automatic speech recognition with OpenAI whisper on WebGPU

```js
import { pipeline } from "@huggingface/transformers";

// Create automatic speech recognition pipeline
const transcriber = await pipeline(
  "automatic-speech-recognition",
  "onnx-community/whisper-tiny.en",
  { device: "webgpu" },
);

// Transcribe audio from a URL
const url =
  "https://huggingface.co/datasets/Xenova/transformers.js-docs/resolve/main/jfk.wav";
const output = await transcriber(url);
console.log(output);
// { text: ' And so my fellow Americans ask not what your country can do for you, ask what you can do for your country.' }
```

**Example:** Perform image classification with MobileNetV4 on WebGPU

```js
import { pipeline } from "@huggingface/transformers";

// Create image classification pipeline
const classifier = await pipeline(
  "image-classification",
  "onnx-community/mobilenetv4_conv_small.e2400_r224_in1k",
  { device: "webgpu" },
);

// Classify an image from a URL
const url =
  "https://huggingface.co/datasets/Xenova/transformers.js-docs/resolve/main/tiger.jpg";
const output = await classifier(url);
console.log(output);
// [
//   { label: 'tiger, Panthera tigris', score: 0.6149784922599792 },
//   { label: 'tiger cat', score: 0.30281734466552734 },
//   { label: 'tabby, tabby cat', score: 0.0019135422771796584 },
//   { label: 'lynx, catamount', score: 0.0012161266058683395 },
//   { label: 'Egyptian cat', score: 0.0011465961579233408 }
// ]
```

## Text generation with a static KV cache

By default, text-generation models grow their key/value cache on every decoding step, which on WebGPU means destroying and re-creating GPU buffers as the context gets longer. The cost of this per-step reallocation grows with the context length and with the size of the model's KV cache, and for long generations it can become a significant part of the decoding time.

You can opt in to a `StaticCache`, which allocates each key/value cache entry once at a fixed capacity and writes the model's key/value outputs in place onto the same GPU buffers, eliminating per-step reallocations of the key/value cache:

```js
import { pipeline, StaticCache } from "@huggingface/transformers";

// Create a text generation pipeline on WebGPU
const generator = await pipeline(
  "text-generation",
  "onnx-community/Qwen3-0.6B-ONNX",
  { dtype: "q4f16", device: "webgpu" },
);

// Allocate a cache with room for up to 1024 tokens (prompt + generated)
const past_key_values = new StaticCache({ max_cache_len: 1024 });

try {
  const output = await generator("Write me a poem about Machine Learning.", {
    max_new_tokens: 512,
    past_key_values,
  });
  console.log(output[0].generated_text);
} finally {
  // The cache is owned by the caller and holds GPU memory: dispose it when done,
  // even if the generation fails
  await past_key_values.dispose();
  await generator.dispose();
}
```

The cache allocates its full capacity up front, however much of it ends up being used: every key and value tensor holds `max_cache_len` tokens. For the model above, 1024 tokens take about 120 MB of GPU memory, and 4096 tokens would take about 470 MB, close to the size of the model itself. Set `max_cache_len` to the longest sequence you expect (prompt plus generated tokens). A generation that does not fit fails with an error instead of growing the cache.

`StaticCache` has the following requirements:

- WebGPU in the browser only (`device: "webgpu"`; not in Node.js), without proxying the ONNX backend (`env.backends.onnx.wasm.proxy`).
- Decoder-only models with batch size 1.
- The exported model must support past/present cache entries sharing one buffer.
- A cache can only be used with the model it was first used with.

Exports that append new key/value tensors to the past cache with `Concat` produce growing outputs and cannot share fixed-size buffers. To tell whether an export is compatible, open it in a model viewer such as [Netron](https://netron.app/). The exports verified to work with `StaticCache` all have these two properties:

- The sequence axis of the `present.*` outputs has a name of its own, such as `total_sequence_length`, instead of being derived from the past length, as in `past_sequence_length + 1`.
- Each `present.*` output is produced directly by a `GroupQueryAttention` node that takes the matching `past_key_values.*` input, and not by a `Concat` node.

Only the first property is visible in the model's metadata. Metadata checks reject some incompatible exports before allocation, but passing them does not guarantee that the export supports buffer sharing on your WebGPU backend. A short generation with a `StaticCache` only checks for errors: an incompatible export that passes these checks is expected to fail on its first forward pass. It does not show that the output is correct. To check that, generate several steps with greedy decoding (`do_sample: false`) once with a `StaticCache` and once with the default dynamic cache, and compare the outputs. If you continue conversations on the same cache, also compare a second turn against continuing on a dynamic cache in the same way. A generation with a new dynamic cache on the whole conversation can differ after some tokens, even with the dynamic cache, as it processes the earlier generated tokens in one pass.

Some models keep other cache states besides the attention key/values, such as `past_conv` or `past_recurrent`. `StaticCache` does not write these in place. As with the dynamic cache, ONNX Runtime allocates them on every forward pass, and the cache replaces the previous ones. Only the attention key/values use the fixed-size buffers.

If any of these do not apply, simply omit `past_key_values` to use the default dynamic cache. There is one exception: if a forward pass has already failed inside ONNX Runtime (for example, with an export that passes the metadata checks but cannot share buffers), the model can be left unusable as of onnxruntime-web 1.31.1, whichever cache is used. Dispose the cache and the model or pipeline, and create them again before continuing.

A `StaticCache` serves one operation at a time. Do not run generations or direct forward passes that share a cache concurrently, and wait for them to finish before calling `dispose()`.

A `StaticCache` can only continue the sequence it holds. To continue a conversation, pass the whole conversation again, as with the dynamic cache. The tokenized conversation must start with exactly the tokens that the cache holds. This is not checked, so a different prefix can produce wrong output without any error. Some chat templates rewrite earlier turns when rendering the next one (for example, Qwen3 drops the reasoning of earlier turns), so start again with a new cache in that case. For unrelated input, dispose the cache and create a new one.

## Reporting bugs and providing feedback

Due to the experimental nature of WebGPU, especially in non-Chromium browsers, you may experience issues when trying to run a model (even if it can run in WASM). If you do, please open [an issue on GitHub](https://github.com/huggingface/transformers.js/issues/new?title=[WebGPU]%20Error%20running%20MODEL_GOES_HERE&assignees=&labels=bug,webgpu&projects=&template=1_bug-report.yml) and we'll do our best to address it. Thanks!
