import { StaticCache, Tensor, AutoModelForCausalLM, AutoTokenizer, Lfm2ForCausalLM, PretrainedConfig, GenerationConfig } from "../src/transformers.js";
import { presentNameToPastName } from "../src/cache_utils.js";
import { runDecoderSession } from "../src/models/modeling_utils.js";
import { sessionRun } from "../src/models/session.js";
import { createGpuBufferTensor } from "../src/backends/onnx.js";
// In Node, `src/backends/onnx.js` uses `onnxruntime-node`'s `env` and Tensor class, not the
// copy of `onnxruntime-common`, so the fake WebGPU device must be injected there, and
// fake ORT output tensors must be instances of its Tensor class.
import * as ONNX_NODE from "onnxruntime-node";

import { init, MAX_MODEL_LOAD_TIME, MAX_MODEL_DISPOSE_TIME, MAX_TEST_EXECUTION_TIME, DEFAULT_MODEL_OPTIONS } from "./init.js";

// Initialise the testing environment
init();

class FakeGpuBuffer {
  destroyed = false;
  constructor(descriptor) {
    this.size = descriptor.size;
    this.usage = descriptor.usage;
  }
  destroy() {
    this.destroyed = true;
  }
}

class FakeGpuDevice {
  /** @type {FakeGpuBuffer[]} */
  buffers = [];
  /** @type {{ filter: string, error: { message: string } | null }[]} */
  #errorScopes = [];
  #calls = 0;
  #failOnCall;
  #invalidOnCall;
  #invalidError;

  /**
   * @param {Object} [options]
   * @param {number} [options.failOnCall] The `createBuffer` call that throws.
   * @param {number} [options.invalidOnCall] The `createBuffer` call that fails like WebGPU does:
   *   it returns an invalid buffer and reports the error to the error scopes.
   * @param {"out-of-memory"|"validation"} [options.invalidError] The kind of error reported.
   * @param {number} [options.maxStorageBufferBindingSize] The device limit, in bytes.
   */
  constructor({ failOnCall = Infinity, invalidOnCall = Infinity, invalidError = "out-of-memory", maxStorageBufferBindingSize = Infinity } = {}) {
    this.#failOnCall = failOnCall;
    this.#invalidOnCall = invalidOnCall;
    this.#invalidError = invalidError;
    this.limits = { maxStorageBufferBindingSize };
  }

  /** The number of error scopes that were pushed but not popped. */
  get openErrorScopes() {
    return this.#errorScopes.length;
  }

  pushErrorScope(filter) {
    this.#errorScopes.push({ filter, error: null });
  }

  async popErrorScope() {
    return this.#errorScopes.pop().error;
  }

  createBuffer(descriptor) {
    const call = ++this.#calls;
    if (call === this.#failOnCall) {
      throw new Error("FakeGpuDevice: createBuffer failed.");
    }
    const buffer = new FakeGpuBuffer(descriptor);
    this.buffers.push(buffer);
    if (call === this.#invalidOnCall) {
      // The innermost scope with a matching filter captures the error.
      const scope = this.#errorScopes.findLast(({ filter }) => filter === this.#invalidError);
      if (scope) scope.error ??= { message: `FakeGpuDevice: ${this.#invalidError} error.` };
    }
    return buffer;
  }
}

// GPUBufferUsage flag values.
const GPU_BUFFER_USAGE = Object.freeze({ COPY_SRC: 0x0004, COPY_DST: 0x0008, STORAGE: 0x0080 });

const NUM_KV_HEADS = 8;
const HEAD_DIM = 64;

/**
 * Build a fake decoder session whose metadata mirrors a GQA-based WebGPU export.
 *
 * @param {Object} [options]
 * @param {number} [options.numLayers] Number of decoder layers.
 * @param {string|number} [options.pastSeqDim] Sequence-axis dim of the `past_key_values.*` inputs.
 * @param {string|number} [options.presentSeqDim] Sequence-axis dim of the `present.*` outputs.
 * @param {string} [options.device] The session's device.
 */
function makeGqaSession({ numLayers = 2, pastSeqDim = "past_sequence_length", presentSeqDim = "total_sequence_length", device = "webgpu" } = {}) {
  const inputMetadata = [{ name: "input_ids", isTensor: true, type: "int64", shape: ["batch_size", "sequence_length"] }];
  const outputMetadata = [{ name: "logits", isTensor: true, type: "float32", shape: ["batch_size", "sequence_length", 32064] }];
  for (let i = 0; i < numLayers; ++i) {
    for (const kv of ["key", "value"]) {
      inputMetadata.push({
        name: `past_key_values.${i}.${kv}`,
        isTensor: true,
        type: "float32",
        shape: ["batch_size", NUM_KV_HEADS, pastSeqDim, HEAD_DIM],
      });
      outputMetadata.push({
        name: `present.${i}.${kv}`,
        isTensor: true,
        type: "float32",
        shape: ["batch_size", NUM_KV_HEADS, presentSeqDim, HEAD_DIM],
      });
    }
  }
  return { config: { device }, inputMetadata, outputMetadata };
}

/**
 * Provide the global GPUBufferUsage flags, which `createGpuBufferTensor` reads but which
 * don't exist in Node, to the tests of the enclosing `describe` block.
 */
function useGpuBufferUsage() {
  let installed = false;
  beforeAll(() => {
    if (!("GPUBufferUsage" in globalThis)) {
      globalThis.GPUBufferUsage = GPU_BUFFER_USAGE;
      installed = true;
    }
  });
  afterAll(() => {
    if (installed) delete globalThis.GPUBufferUsage;
  });
}

/** Collect the cache input names of a fake session. */
function cacheInputNames(session) {
  return new Set(session.inputMetadata.map((m) => m.name).filter((name) => name.startsWith("past_")));
}

describe("StaticCache", () => {
  describe("state machine (no allocation)", () => {
    it("constructs with a positive integer max_cache_len", () => {
      const cache = new StaticCache({ max_cache_len: 4096 });
      expect(cache.max_cache_len).toBe(4096);
      expect(cache.allocated).toBe(false);
      expect(cache.get_seq_length()).toBe(0);
    });

    it("rejects invalid max_cache_len values", () => {
      for (const max_cache_len of [0, -1, 1.5, NaN, Infinity, "4096", null, undefined]) {
        expect(() => new StaticCache({ max_cache_len })).toThrow(/max_cache_len/);
      }
    });

    it("checks capacity without mutating state, and only _commit advances the length", () => {
      const cache = new StaticCache({ max_cache_len: 8 });

      expect(() => cache._checkCapacity(8)).not.toThrow();
      expect(() => cache._checkCapacity(9)).toThrow(/capacity exceeded/);
      expect(cache.get_seq_length()).toBe(0);

      cache._commit(5, {});
      expect(cache.get_seq_length()).toBe(5);
      expect(() => cache._checkCapacity(3)).not.toThrow();
      expect(() => cache._checkCapacity(4)).toThrow(/capacity exceeded/);
      // A failed check must leave the logical length untouched.
      expect(cache.get_seq_length()).toBe(5);

      cache._commit(3, {});
      expect(cache.get_seq_length()).toBe(8);
      expect(() => cache._checkCapacity(1)).toThrow(/capacity exceeded/);
    });

    it("update() is a no-op", () => {
      const cache = new StaticCache({ max_cache_len: 8 });
      cache._commit(2, {});
      expect(() => cache.update({})).not.toThrow();
      expect(cache.get_seq_length()).toBe(2);
      expect(Object.keys(cache)).toHaveLength(0);
    });

    it("cannot be acquired by two generations at once, nor disposed while in use", async () => {
      const cache = new StaticCache({ max_cache_len: 8 });
      cache._acquire();
      expect(() => cache._acquire()).toThrow(/already in use/);
      await expect(cache.dispose()).rejects.toThrow(/in use/);
      cache._release();
      // Released caches can be reused by a later generation, and disposed.
      expect(() => cache._acquire()).not.toThrow();
      cache._release();
      await expect(cache.dispose()).resolves.toBeUndefined();
    });

    it("rejects any use after dispose, and dispose is idempotent", async () => {
      const cache = new StaticCache({ max_cache_len: 8 });
      await cache.dispose();
      await expect(cache.dispose()).resolves.toBeUndefined();

      expect(() => cache._acquire()).toThrow(/disposed/);
      expect(() => cache._checkCapacity(1)).toThrow(/disposed/);
      await expect(cache._allocate({}, new Set(), {})).rejects.toThrow(/disposed/);
    });
  });

  describe("allocation (mocked WebGPU device)", () => {
    const ORT_ENV = ONNX_NODE.env;
    /** @type {FakeGpuDevice} */
    let device;

    useGpuBufferUsage();

    beforeEach(() => {
      device = new FakeGpuDevice();
      ORT_ENV.webgpu.device = device;
    });

    afterEach(() => {
      delete ORT_ENV.webgpu.device;
    });

    it("allocates one fixed-size GPU entry per cache input and binds present outputs in place", async () => {
      const cache = new StaticCache({ max_cache_len: 128 });
      const session = makeGqaSession();
      await cache._allocate(session, cacheInputNames(session), { batch_size: 1 });

      expect(cache.allocated).toBe(true);
      expect(Object.keys(cache).sort()).toEqual(["past_key_values.0.key", "past_key_values.0.value", "past_key_values.1.key", "past_key_values.1.value"]);

      // The symbolic sequence axis is pinned to max_cache_len; other symbols come from `symbols`.
      const entry = cache["past_key_values.0.key"];
      expect(entry.dims).toEqual([1, NUM_KV_HEADS, 128, HEAD_DIM]);
      expect(entry.location).toBe("gpu-buffer");

      // One zero-copy buffer per entry, sized for float32 and 16-byte aligned.
      expect(device.buffers).toHaveLength(4);
      const expectedBytes = 1 * NUM_KV_HEADS * 128 * HEAD_DIM * 4;
      for (const buffer of device.buffers) {
        expect(buffer.size).toBe(expectedBytes);
        expect(buffer.usage).toBe(GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC | GPU_BUFFER_USAGE.COPY_DST);
        expect(buffer.destroyed).toBe(false);
      }

      // Each `present.*` output is fetched into the matching `past.*` tensor (same wrapper),
      // while non-cache outputs stay ORT-allocated (null).
      const fetches = cache._getFetches();
      expect(fetches["present.0.key"]).toBe(cache["past_key_values.0.key"]);
      expect(fetches["present.1.value"]).toBe(cache["past_key_values.1.value"]);
      expect(fetches["logits"]).toBeNull();

      await cache.dispose();
    });

    it("starts non-attention states (hybrid caches) from zeros, without binding them in place", async () => {
      const cache = new StaticCache({ max_cache_len: 128 });
      const session = makeGqaSession({ numLayers: 1 });
      // Model a conv state entry: fixed dims apart from the batch axis.
      session.inputMetadata.push({ name: "past_conv.0", isTensor: true, type: "float32", shape: ["batch_size", 512, 3] });
      session.outputMetadata.push({ name: "present_conv.0", isTensor: true, type: "float32", shape: ["batch_size", 512, 3] });
      await cache._allocate(session, cacheInputNames(session), { batch_size: 1 });

      // The state is a zero-filled CPU tensor with fully-resolved dims, and needs no GPU buffer.
      const state = cache["past_conv.0"];
      expect(state.dims).toEqual([1, 512, 3]);
      expect(state.location).toBe("cpu");
      expect(state.data.every((x) => x === 0)).toBe(true);
      expect(device.buffers).toHaveLength(2);

      // Its output is allocated by ORT, while the attention outputs are still written in place.
      const fetches = cache._getFetches();
      expect(fetches["present_conv.0"]).toBeNull();
      expect(fetches["present.0.key"]).toBe(cache["past_key_values.0.key"]);

      await cache.dispose();
    });

    it("destroys a fresh buffer if wrapping it into a tensor fails", async () => {
      const original = ONNX_NODE.Tensor.fromGpuBuffer;
      ONNX_NODE.Tensor.fromGpuBuffer = () => {
        throw new Error("fromGpuBuffer failed.");
      };
      try {
        await expect(createGpuBufferTensor("float32", [1, 2, 2])).rejects.toThrow(/fromGpuBuffer failed/);
      } finally {
        ONNX_NODE.Tensor.fromGpuBuffer = original;
      }
      expect(device.buffers).toHaveLength(1);
      expect(device.buffers[0].destroyed).toBe(true);
    });

    it("rejects a buffer that WebGPU failed to allocate without throwing, and destroys it", async () => {
      // `createBuffer` does not throw when it runs out of memory or exceeds a limit: it returns
      // an invalid buffer, and the error is only visible through the error scopes.
      for (const invalidError of ["out-of-memory", "validation"]) {
        device = new FakeGpuDevice({ invalidOnCall: 1, invalidError });
        ORT_ENV.webgpu.device = device;
        await expect(createGpuBufferTensor("float32", [1, 2, 2])).rejects.toThrow(new RegExp(`Failed to allocate a GPU buffer of 16 bytes.*${invalidError}`));
        expect(device.buffers).toHaveLength(1);
        expect(device.buffers[0].destroyed).toBe(true);
        expect(device.openErrorScopes).toBe(0);
      }
    });

    it("rejects a buffer that is too large to be bound, without creating it", async () => {
      // Such a buffer could be created, but every run that binds it would fail.
      device = new FakeGpuDevice({ maxStorageBufferBindingSize: 16 });
      ORT_ENV.webgpu.device = device;
      await expect(createGpuBufferTensor("float32", [1, 2, 2, 2])).rejects.toThrow(/GPU buffer of 32 bytes.*up to 16 bytes.*maxStorageBufferBindingSize/);
      expect(device.buffers).toHaveLength(0);
      await expect(createGpuBufferTensor("float32", [1, 2, 2])).resolves.toBeDefined();
      expect(device.buffers).toHaveLength(1);
      expect(device.openErrorScopes).toBe(0);
    });

    it("rolls back when a buffer allocation fails without throwing", async () => {
      const cache = new StaticCache({ max_cache_len: 128 });
      const session = makeGqaSession();

      // The 3rd of 4 buffers cannot be allocated.
      device = new FakeGpuDevice({ invalidOnCall: 3 });
      ORT_ENV.webgpu.device = device;
      await expect(cache._allocate(session, cacheInputNames(session), { batch_size: 1 })).rejects.toThrow(/Failed to allocate a GPU buffer/);

      // Every buffer, including the invalid one, is destroyed and nothing remains on the cache.
      expect(device.buffers).toHaveLength(3);
      expect(device.buffers.every((buffer) => buffer.destroyed)).toBe(true);
      expect(device.openErrorScopes).toBe(0);
      expect(cache.allocated).toBe(false);
      expect(Object.keys(cache)).toHaveLength(0);
    });

    it("rolls back a mid-allocation failure and can retry cleanly", async () => {
      const cache = new StaticCache({ max_cache_len: 128 });
      const session = makeGqaSession();

      // Fail on the 3rd of 4 buffer allocations.
      device = new FakeGpuDevice({ failOnCall: 3 });
      ORT_ENV.webgpu.device = device;
      await expect(cache._allocate(session, cacheInputNames(session), { batch_size: 1 })).rejects.toThrow(/createBuffer failed/);

      // The two buffers created before the failure must be destroyed, and no partial
      // state may remain on the cache.
      expect(device.buffers).toHaveLength(2);
      expect(device.buffers.every((buffer) => buffer.destroyed)).toBe(true);
      expect(device.openErrorScopes).toBe(0);
      expect(cache.allocated).toBe(false);
      expect(Object.keys(cache)).toHaveLength(0);
      expect(cache._getFetches()).toBeNull();

      // A retry on a healthy device starts from a clean slate and succeeds.
      device = new FakeGpuDevice();
      ORT_ENV.webgpu.device = device;
      await expect(cache._allocate(session, cacheInputNames(session), { batch_size: 1 })).resolves.toBeUndefined();
      expect(cache.allocated).toBe(true);
      expect(device.buffers).toHaveLength(4);

      await cache.dispose();
    });

    it("destroys the buffers of a failed allocation even if a tensor cannot be released", async () => {
      const cache = new StaticCache({ max_cache_len: 128 });
      const session = makeGqaSession();

      // Fail on the 3rd of 4 buffer allocations, then fail to release the tensors created so far.
      device = new FakeGpuDevice({ failOnCall: 3 });
      ORT_ENV.webgpu.device = device;
      const dispose = Tensor.prototype.dispose;
      Tensor.prototype.dispose = () => {
        throw new Error("Tensor: dispose failed.");
      };
      try {
        await expect(cache._allocate(session, cacheInputNames(session), { batch_size: 1 })).rejects.toThrow();
      } finally {
        Tensor.prototype.dispose = dispose;
      }

      expect(device.buffers).toHaveLength(2);
      expect(device.buffers.every((buffer) => buffer.destroyed)).toBe(true);
      expect(cache.allocated).toBe(false);
      expect(Object.keys(cache)).toHaveLength(0);
    });

    it("throws on an unresolvable symbolic dimension instead of guessing, before allocating", async () => {
      const cache = new StaticCache({ max_cache_len: 128 });
      const session = makeGqaSession({ numLayers: 1 });
      // Only the second-to-last (sequence) axis of an attention entry may be inferred;
      // an unknown symbol elsewhere must be reported, not silently defaulted.
      session.inputMetadata.find((m) => m.name === "past_key_values.0.value").shape = ["batch_size", NUM_KV_HEADS, "past_sequence_length", "head_dim"];

      await expect(cache._allocate(session, cacheInputNames(session), { batch_size: 1 })).rejects.toThrow(/past_key_values\.0\.value.*head_dim|head_dim.*past_key_values\.0\.value/s);

      // All shapes are resolved before allocating, so no buffer was created for the valid entry.
      expect(device.buffers).toHaveLength(0);
      expect(cache.allocated).toBe(false);
      expect(Object.keys(cache)).toHaveLength(0);
    });

    it("rejects concatenation-style exports that cannot share past/present buffers", async () => {
      const cache = new StaticCache({ max_cache_len: 128 });
      // Non-GQA (MHA) exports declare the present sequence axis as an expression over
      // the past length, so the output grows every step.
      const session = makeGqaSession({ presentSeqDim: "past_sequence_length + 1" });

      await expect(cache._allocate(session, cacheInputNames(session), { batch_size: 1 })).rejects.toThrow(/past_present_share_buffer/);

      // The `present.*` shapes are checked before allocating, so no buffer was created.
      expect(device.buffers).toHaveLength(0);
      expect(cache.allocated).toBe(false);
    });

    it("rejects a fixed present sequence length that differs from max_cache_len", async () => {
      const cache = new StaticCache({ max_cache_len: 128 });
      const session = makeGqaSession({ presentSeqDim: 64 });
      await expect(cache._allocate(session, cacheInputNames(session), { batch_size: 1 })).rejects.toThrow(/does not match the allocated cache length/);
      expect(cache.allocated).toBe(false);

      // A fixed size that matches the allocated length is share-buffer compatible.
      const matching = makeGqaSession({ presentSeqDim: 128 });
      await cache._allocate(matching, cacheInputNames(matching), { batch_size: 1 });
      expect(cache.allocated).toBe(true);
      await cache.dispose();
    });

    it("rejects a fixed past sequence length that differs from max_cache_len", async () => {
      // A fixed-shape export, whose cache inputs and outputs hold exactly 64 tokens.
      const session = makeGqaSession({ pastSeqDim: 64, presentSeqDim: 64 });

      const cache = new StaticCache({ max_cache_len: 128 });
      await expect(cache._allocate(session, cacheInputNames(session), { batch_size: 1 })).rejects.toThrow(/past_key_values\.0\.key.*fixed sequence length of 64/s);

      // No 64-token buffer may back a cache whose capacity checks allow 128 tokens.
      expect(device.buffers.every((buffer) => buffer.destroyed)).toBe(true);
      expect(cache.allocated).toBe(false);
      expect(cache.max_cache_len).toBe(128);
      await cache.dispose();

      // A `max_cache_len` that matches the fixed length is allocated at exactly that length.
      const matching = new StaticCache({ max_cache_len: 64 });
      await matching._allocate(session, cacheInputNames(session), { batch_size: 1 });
      expect(matching.allocated).toBe(true);
      expect(matching["past_key_values.0.key"].dims).toEqual([1, NUM_KV_HEADS, 64, HEAD_DIM]);
      await matching.dispose();
    });

    it("rejects a cache input that no output is written back into, before allocating", async () => {
      const cache = new StaticCache({ max_cache_len: 128 });
      const session = makeGqaSession();
      // Without `present.1.value`, the `past_key_values.1.value` entry would be fed to the model
      // on every step, but never updated.
      session.outputMetadata = session.outputMetadata.filter((m) => m.name !== "present.1.value");

      await expect(cache._allocate(session, cacheInputNames(session), { batch_size: 1 })).rejects.toThrow(/past_key_values\.1\.value.*no matching output/s);
      expect(device.buffers).toHaveLength(0);
      expect(cache.allocated).toBe(false);
    });

    it("rejects a cache output whose data type, rank or fixed dims differ from its cache input, before allocating", async () => {
      // Each case changes the metadata of one output, so that it can no longer be written
      // into the buffer of its cache input.
      const cases = [
        { name: "present.0.key", change: { type: "float16" }, error: /present\.0\.key.*data type 'float16'.*past_key_values\.0\.key.*'float32'/s },
        { name: "present.0.key", change: { shape: ["batch_size", NUM_KV_HEADS, "total_sequence_length"] }, error: /present\.0\.key.*shape.*does not match.*past_key_values\.0\.key/s },
        { name: "present.1.value", change: { shape: ["batch_size", NUM_KV_HEADS, "total_sequence_length", 128] }, error: /present\.1\.value.*shape.*does not match.*past_key_values\.1\.value/s },
      ];
      for (const { name, change, error } of cases) {
        const session = makeGqaSession();
        session.inputMetadata.push({ name: "past_conv.0", isTensor: true, type: "float32", shape: ["batch_size", 512, 3] });
        session.outputMetadata.push({ name: "present_conv.0", isTensor: true, type: "float32", shape: ["batch_size", 512, 3] });
        Object.assign(
          session.outputMetadata.find((m) => m.name === name),
          change,
        );

        const cache = new StaticCache({ max_cache_len: 128 });
        await expect(cache._allocate(session, cacheInputNames(session), { batch_size: 1 })).rejects.toThrow(error);
        expect(cache.allocated).toBe(false);
      }
      expect(device.buffers).toHaveLength(0);
    });

    it("leaves non-attention states out of the buffer-sharing checks, as they are not written in place", async () => {
      // Such an export would fail in ONNX Runtime instead, as with the dynamic cache.
      const session = makeGqaSession();
      session.inputMetadata.push({ name: "past_conv.0", isTensor: true, type: "float32", shape: ["batch_size", 512, 3] });
      session.outputMetadata.push({ name: "present_conv.0", isTensor: true, type: "float16", shape: ["batch_size", 256, 3] });

      const cache = new StaticCache({ max_cache_len: 128 });
      await cache._allocate(session, cacheInputNames(session), { batch_size: 1 });
      expect(cache.allocated).toBe(true);
      expect(cache._getFetches()["present_conv.0"]).toBeNull();
      await cache.dispose();
    });

    it("rejects sessions that are not on the webgpu device", async () => {
      const cache = new StaticCache({ max_cache_len: 128 });
      const session = makeGqaSession({ device: "wasm" });
      await expect(cache._allocate(session, cacheInputNames(session), { batch_size: 1 })).rejects.toThrow(/webgpu/);
      expect(device.buffers).toHaveLength(0);
    });

    it("rejects sessions without cache inputs", async () => {
      const cache = new StaticCache({ max_cache_len: 128 });
      const session = {
        config: { device: "webgpu" },
        inputMetadata: [{ name: "input_ids", isTensor: true, type: "int64", shape: ["batch_size", "sequence_length"] }],
        outputMetadata: [{ name: "logits", isTensor: true, type: "float32", shape: ["batch_size", "sequence_length", 32064] }],
      };
      await expect(cache._allocate(session, new Set(), {})).rejects.toThrow(/no cache inputs/);
    });

    it("rejects sessions without attention key/value cache inputs", async () => {
      // Only attention entries are held in fixed-size buffers, so a StaticCache would bring no benefit.
      const session = makeGqaSession({ numLayers: 0 });
      session.inputMetadata.push({ name: "past_ssm.0", isTensor: true, type: "float32", shape: ["batch_size", 8, 16] });
      session.outputMetadata.push({ name: "present_ssm.0", isTensor: true, type: "float32", shape: ["batch_size", 8, 16] });

      const cache = new StaticCache({ max_cache_len: 128 });
      await expect(cache._allocate(session, cacheInputNames(session), { batch_size: 1 })).rejects.toThrow(/no attention key\/value cache inputs/);
      expect(cache.allocated).toBe(false);
      expect(device.buffers).toHaveLength(0);
    });

    it("dispose() destroys all buffers and fully resets the cache", async () => {
      const cache = new StaticCache({ max_cache_len: 128 });
      const session = makeGqaSession();
      await cache._allocate(session, cacheInputNames(session), { batch_size: 1 });
      cache._commit(100, {});

      await cache.dispose();

      expect(device.buffers).toHaveLength(4);
      expect(device.buffers.every((buffer) => buffer.destroyed)).toBe(true);
      expect(Object.keys(cache)).toHaveLength(0);
      expect(cache.allocated).toBe(false);
      expect(cache.get_seq_length()).toBe(0);
    });

    it("dispose() destroys all buffers even if a tensor cannot be released", async () => {
      const cache = new StaticCache({ max_cache_len: 128 });
      const session = makeGqaSession();
      await cache._allocate(session, cacheInputNames(session), { batch_size: 1 });
      cache["past_key_values.0.key"].dispose = () => {
        throw new Error("Tensor: dispose failed.");
      };

      await expect(cache.dispose()).rejects.toThrow(/dispose failed/);

      // A later call would not destroy them, as the cache is already marked as disposed.
      expect(device.buffers).toHaveLength(4);
      expect(device.buffers.every((buffer) => buffer.destroyed)).toBe(true);
      expect(cache.allocated).toBe(false);
      await expect(cache.dispose()).resolves.toBeUndefined();
    });

    it("releases the buffers of an allocation that is disposed mid-flight, instead of attaching them", async () => {
      const cache = new StaticCache({ max_cache_len: 128 });
      const session = makeGqaSession();

      // Dispose the cache while the 2nd of its 4 buffers is being created.
      const createBuffer = device.createBuffer.bind(device);
      let disposal;
      device.createBuffer = (descriptor) => {
        const buffer = createBuffer(descriptor);
        if (device.buffers.length === 2) disposal = cache.dispose();
        return buffer;
      };

      await expect(cache._allocate(session, cacheInputNames(session), { batch_size: 1 })).rejects.toThrow(/disposed/);
      await disposal;

      // The allocation stops at the buffer it was creating, and destroys what it created.
      expect(device.buffers).toHaveLength(2);
      expect(device.buffers.every((buffer) => buffer.destroyed)).toBe(true);
      // Nothing may be attached to the disposed cache.
      expect(cache.allocated).toBe(false);
      expect(Object.keys(cache)).toHaveLength(0);
      expect(cache._getFetches()).toBeNull();
    });

    it("dispose() resolves only once an in-flight allocation has released its buffers", async () => {
      const cache = new StaticCache({ max_cache_len: 128 });
      const session = makeGqaSession();

      // Capture the outcome up front, so that the allocation's rejection is always handled.
      const outcome = cache._allocate(session, cacheInputNames(session), { batch_size: 1 }).then(
        () => "allocated",
        (error) => error.message,
      );

      // No buffer exists yet: the allocation is still waiting for the device.
      expect(device.buffers).toHaveLength(0);
      await cache.dispose();

      // The buffer created after `dispose()` was called is already destroyed.
      expect(device.buffers).toHaveLength(1);
      expect(device.buffers[0].destroyed).toBe(true);
      expect(cache.allocated).toBe(false);
      expect(Object.keys(cache)).toHaveLength(0);

      expect(await outcome).toMatch(/disposed/);
    });

    it("every dispose() call waits for a pending allocation to release its buffers", async () => {
      const cache = new StaticCache({ max_cache_len: 128 });
      const session = makeGqaSession();

      // Hold the allocation pending: it cannot create its first buffer until the device resolves.
      let releaseDevice;
      ORT_ENV.webgpu.device = new Promise((resolve) => {
        releaseDevice = () => resolve(device);
      });
      const outcome = cache._allocate(session, cacheInputNames(session), { batch_size: 1 }).then(
        () => "allocated",
        (error) => error.message,
      );

      // Record, for each call, whether the allocation had released its buffer by the time it resolved.
      const resolved = [];
      const dispose = (call) => cache.dispose().then(() => resolved.push({ call, released: device.buffers.length === 1 && device.buffers[0].destroyed }));
      const calls = [dispose("first"), dispose("second")];

      // Neither call may resolve while the allocation is pending.
      await new Promise((resolve) => setTimeout(resolve, 0));
      expect(resolved).toEqual([]);

      releaseDevice();
      await Promise.all(calls);
      expect(resolved).toHaveLength(2);
      expect(resolved.every(({ released }) => released)).toBe(true);
      expect(await outcome).toMatch(/disposed/);
      expect(cache.allocated).toBe(false);

      // With nothing left pending, a further call resolves right away.
      await expect(cache.dispose()).resolves.toBeUndefined();
    });

    it("rejects a concurrent allocation instead of leaking the buffers of the first", async () => {
      const cache = new StaticCache({ max_cache_len: 128 });
      const session = makeGqaSession();

      const first = cache._allocate(session, cacheInputNames(session), { batch_size: 1 });
      await expect(cache._allocate(session, cacheInputNames(session), { batch_size: 1 })).rejects.toThrow(/already being allocated/);
      await first;

      // Only the first allocation created buffers, and the cache owns all of them.
      expect(cache.allocated).toBe(true);
      expect(device.buffers).toHaveLength(4);
      expect(device.buffers.every((buffer) => !buffer.destroyed)).toBe(true);

      await cache.dispose();
      expect(device.buffers.every((buffer) => buffer.destroyed)).toBe(true);
    });
  });

  describe("generate() integration (tiny model, CPU)", () => {
    const model_id = "hf-internal-testing/tiny-random-LlamaForCausalLM";

    /** @type {import("../src/transformers.js").PreTrainedModel} */
    let model;
    let tokenizer;
    let inputs;
    /** @type {number} Prompt length in tokens. */
    let n;

    beforeAll(async () => {
      model = await AutoModelForCausalLM.from_pretrained(model_id, DEFAULT_MODEL_OPTIONS);
      tokenizer = await AutoTokenizer.from_pretrained(model_id);
      inputs = tokenizer("hello");
      n = inputs.input_ids.dims.at(-1);
    }, MAX_MODEL_LOAD_TIME);

    afterAll(async () => {
      await model?.dispose();
    }, MAX_MODEL_DISPOSE_TIME);

    it(
      "capacity precheck is exact and fires before any inference runs",
      async () => {
        const max_new_tokens = 4;

        const tooSmall = new StaticCache({ max_cache_len: n + max_new_tokens - 2 });
        await expect(model.generate({ ...inputs, past_key_values: tooSmall, max_new_tokens, do_sample: false })).rejects.toThrow(/exceeds the StaticCache capacity/);

        expect(tooSmall.allocated).toBe(false);
        expect(() => tooSmall._acquire()).not.toThrow();
        tooSmall._release();
        await tooSmall.dispose();

        // Exactly `max_length - 1`.
        const exact = new StaticCache({ max_cache_len: n + max_new_tokens - 1 });
        await expect(model.generate({ ...inputs, past_key_values: exact, max_new_tokens, do_sample: false })).rejects.toThrow(/webgpu/);
        await exact.dispose();
      },
      MAX_TEST_EXECUTION_TIME,
    );

    /** Build `length` tokens. Their ids are irrelevant: none of the tests below reaches inference. */
    const makeTokens = (length) => new Tensor("int64", new BigInt64Array(length).fill(1n), [1, length]);

    /**
     * Continue a generation on a cache that already holds `num_cached` tokens, and check that
     * the precheck asks for exactly `required` tokens of capacity.
     */
    async function expectRequiredCapacity(continuation, { num_cached, max_new_tokens, required }) {
      const tooSmall = new StaticCache({ max_cache_len: required - 1 });
      tooSmall._commit(num_cached, {}); // Simulate the previous turn.
      await expect(model.generate({ ...continuation, past_key_values: tooSmall, max_new_tokens, do_sample: false })).rejects.toThrow(/exceeds the StaticCache capacity/);
      // Rejected before any inference ran, so the cache is untouched.
      expect(tooSmall.get_seq_length()).toBe(num_cached);
      expect(tooSmall.allocated).toBe(false);
      await tooSmall.dispose();

      // With exactly enough room, the precheck passes and the generation gets as far as allocation.
      const exact = new StaticCache({ max_cache_len: required });
      exact._commit(num_cached, {});
      await expect(model.generate({ ...continuation, past_key_values: exact, max_new_tokens, do_sample: false })).rejects.toThrow(/webgpu/);
      await exact.dispose();
    }

    it(
      "capacity precheck counts the tokens already cached when continuing with only the new tokens",
      async () => {
        const num_cached = 10;
        const num_new_inputs = 3;
        const max_new_tokens = 4;

        // The inputs hold only the new tokens, and the attention mask covers the whole sequence.
        const continuation = { input_ids: makeTokens(num_new_inputs), attention_mask: makeTokens(num_cached + num_new_inputs) };

        // Every new input is forwarded, and the last sampled token is not.
        await expectRequiredCapacity(continuation, { num_cached, max_new_tokens, required: num_cached + num_new_inputs + max_new_tokens - 1 });
      },
      MAX_TEST_EXECUTION_TIME,
    );

    it(
      "capacity precheck does not count cached tokens twice when continuing with the full sequence",
      async () => {
        const num_cached = 10;
        const num_new_inputs = 3;
        const max_new_tokens = 4;

        // The inputs hold the whole sequence, whose first `num_cached` tokens are already cached.
        const length = num_cached + num_new_inputs;
        const continuation = { input_ids: makeTokens(length), attention_mask: makeTokens(length) };

        await expectRequiredCapacity(continuation, { num_cached, max_new_tokens, required: length + max_new_tokens - 1 });
      },
      MAX_TEST_EXECUTION_TIME,
    );

    it(
      "fails with a clear error on non-WebGPU sessions and is released for retry",
      async () => {
        const cache = new StaticCache({ max_cache_len: 64 });
        await expect(model.generate({ ...inputs, past_key_values: cache, max_new_tokens: 2, do_sample: false })).rejects.toThrow(/webgpu/);
        expect(cache.allocated).toBe(false);

        // The `finally` in generate() must release the cache even on failure.
        await expect(model.generate({ ...inputs, past_key_values: cache, max_new_tokens: 2, do_sample: false })).rejects.toThrow(/webgpu/);
        await cache.dispose();
      },
      MAX_TEST_EXECUTION_TIME,
    );

    it(
      "cannot be used by a second generation while one is in flight",
      async () => {
        const cache = new StaticCache({ max_cache_len: 64 });
        cache._acquire(); // Simulate a generation in flight.
        await expect(model.generate({ ...inputs, past_key_values: cache, max_new_tokens: 2, do_sample: false })).rejects.toThrow(/already in use/);
        cache._release();
        await cache.dispose();
      },
      MAX_TEST_EXECUTION_TIME,
    );
  });
});

describe("sessionRun with pre-allocated outputs (fetches)", () => {
  /** Create a fake InferenceSession whose `run` is provided by the test. */
  function makeFakeSession(run) {
    return {
      inputNames: ["input_ids"],
      outputNames: ["logits", "present.0.key"],
      config: {},
      run,
    };
  }

  /** Create a Tensor wrapper backed by onnxruntime-node's Tensor class. */
  function makeCacheTensor() {
    return new Tensor(new ONNX_NODE.Tensor("float32", new Float32Array(8), [1, 2, 2, 2]));
  }

  const INPUTS = () => ({ input_ids: new Tensor("int64", new BigInt64Array([1n]), [1, 1]) });

  it("returns the caller's exact wrapper for outputs written in place", async () => {
    const present = makeCacheTensor();
    let receivedFetches;
    const session = makeFakeSession(async (feeds, fetches) => {
      receivedFetches = fetches;
      // ORT returns pre-allocated outputs as the exact tensor objects passed in `fetches`.
      return {
        logits: new ONNX_NODE.Tensor("float32", new Float32Array(2), [1, 2]),
        "present.0.key": fetches["present.0.key"],
      };
    });

    const outputs = await sessionRun(session, INPUTS(), { logits: null, "present.0.key": present });

    // The fetches are unwrapped before being handed to ORT: raw ort tensors and nulls.
    expect(receivedFetches["present.0.key"]).toBe(present.ort_tensor);
    expect(receivedFetches["logits"]).toBeNull();

    expect(outputs["present.0.key"]).toBe(present);
    expect(outputs["logits"]).toBeInstanceOf(Tensor);
    expect(outputs["logits"]).not.toBe(present);
  });

  it("wraps an output freshly if ORT did not write it into the requested tensor", async () => {
    const present = makeCacheTensor();
    const substitute = new ONNX_NODE.Tensor("float32", new Float32Array(8), [1, 2, 2, 2]);
    const session = makeFakeSession(async () => ({
      logits: new ONNX_NODE.Tensor("float32", new Float32Array(2), [1, 2]),
      "present.0.key": substitute,
    }));

    const outputs = await sessionRun(session, INPUTS(), { logits: null, "present.0.key": present });

    expect(outputs["present.0.key"]).not.toBe(present);
    expect(outputs["present.0.key"]).toBeInstanceOf(Tensor);
    expect(outputs["present.0.key"].ort_tensor).toBe(substitute);
  });
});

describe("runDecoderSession StaticCache integrity guard (mocked WebGPU device)", () => {
  const ORT_ENV = ONNX_NODE.env;
  /** @type {FakeGpuDevice} */
  let device;

  useGpuBufferUsage();

  beforeEach(() => {
    device = new FakeGpuDevice();
    ORT_ENV.webgpu.device = device;
  });

  afterEach(() => {
    delete ORT_ENV.webgpu.device;
  });

  /** Allocate a cache for the given session. */
  async function makeAllocatedCache(session) {
    const cache = new StaticCache({ max_cache_len: 128 });
    await cache._allocate(session, cacheInputNames(session), { batch_size: 1 });
    return cache;
  }

  /**
   * Create a fake decode session. `substituteName` selects a fetched output that ORT
   * "fails" to write in place, returning a freshly allocated tensor for it instead.
   * The tensors allocated by a run are GPU-backed, and `disposed` counts their releases
   * per output name. `runs` counts the calls that reached inference, and `feeds` holds their inputs.
   */
  function makeDecodeSession({ substituteName = null } = {}) {
    /** @type {Record<string, number>} */
    const disposed = {};
    const makeTransient = (name, dims) =>
      /** @type {any} */ (ONNX_NODE.Tensor).fromGpuBuffer(
        { destroy() {} },
        {
          dataType: "float32",
          dims,
          dispose: () => {
            disposed[name] = (disposed[name] ?? 0) + 1;
          },
        },
      );
    const session = {
      ...makeGqaSession(),
      inputNames: ["input_ids"],
      disposed,
      runs: 0,
      /** @type {Record<string, any>[]} */
      feeds: [],
      async run(feeds, fetches) {
        session.runs += 1;
        session.feeds.push(feeds);
        const outputs = {};
        for (const [name, tensor] of Object.entries(fetches)) {
          if (tensor === null) {
            // ORT allocates the outputs that are not written in place.
            const { shape } = session.outputMetadata.find((meta) => meta.name === name);
            outputs[name] = makeTransient(
              name,
              shape.map((d) => (typeof d === "number" ? d : 1)),
            );
            continue;
          }
          outputs[name] = name === substituteName ? makeTransient(name, tensor.dims) : tensor;
        }
        return outputs;
      },
    };
    return session;
  }

  const inputIds = (numTokens) => ({ input_ids: new Tensor("int64", new BigInt64Array(numTokens).fill(1n), [1, numTokens]) });

  it("commits the step when all cache outputs were written in place", async () => {
    const session = makeDecodeSession();
    const cache = await makeAllocatedCache(session);
    const outputs = await runDecoderSession(session, inputIds(3), cache);
    expect(cache.get_seq_length()).toBe(3);
    expect(outputs["present.0.key"]).toBe(cache["past_key_values.0.key"]);
    // The outputs now belong to the caller, so nothing was disposed.
    expect(session.disposed).toEqual({});
    await cache.dispose();
  });

  it("fails loudly without committing, and invalidates the cache, if an output was not written into the cache tensor", async () => {
    // ORT contractually writes fetched outputs in place; if a backend ever substituted
    // its own tensor, the new KV data would not be in the cache's buffers. Committing
    // would silently corrupt the cache, so the step must fail before `_commit`.
    const broken = makeDecodeSession({ substituteName: "present.1.value" });
    const cache = await makeAllocatedCache(broken);
    await expect(runDecoderSession(broken, inputIds(3), cache)).rejects.toThrow(/present\.1\.value.*not written into the pre-allocated cache tensor/);
    expect(cache.get_seq_length()).toBe(0);

    // The outputs never reach the caller, so the ones the cache does not own are disposed,
    // while the cache's own tensors stay alive.
    expect(broken.disposed).toEqual({ logits: 1, "present.1.value": 1 });
    expect(Object.values(cache).every((tensor) => tensor.location === "gpu-buffer")).toBe(true);

    // The other outputs may have been written in place by the failed pass, so an unchanged
    // length does not mean unchanged contents: the cache can only be disposed.
    await expect(runDecoderSession(broken, inputIds(2), cache)).rejects.toThrow(/inconsistent state/);
    expect(() => cache._acquire()).toThrow(/inconsistent state/);
    expect(broken.runs).toBe(1);
    await cache.dispose();
    expect(device.buffers.every((buffer) => buffer.destroyed)).toBe(true);
  });

  it("rejects dispose() while a forward pass is running", async () => {
    // Disposing would destroy the buffers that the pass is using.
    const session = makeDecodeSession();
    const cache = await makeAllocatedCache(session);
    const run = session.run;
    session.run = async (feeds, fetches) => {
      await expect(cache.dispose()).rejects.toThrow(/in use by a forward pass/);
      return run(feeds, fetches);
    };

    // The pass is unaffected: it completes and commits, and the buffers are still alive.
    const outputs = await runDecoderSession(session, inputIds(3), cache);
    expect(cache.get_seq_length()).toBe(3);
    expect(outputs["present.0.key"]).toBe(cache["past_key_values.0.key"]);
    expect(device.buffers.every((buffer) => !buffer.destroyed)).toBe(true);
    expect(session.disposed).toEqual({});

    // The cache can be disposed once the pass has finished.
    await expect(cache.dispose()).resolves.toBeUndefined();
    expect(device.buffers.every((buffer) => buffer.destroyed)).toBe(true);
  });

  it("checks the session and the batch size on every use, not only at allocation", async () => {
    const session = makeDecodeSession();
    const cache = await makeAllocatedCache(session);

    // The buffers and fetches belong to the session they were allocated for.
    const other = makeDecodeSession();
    await expect(runDecoderSession(other, inputIds(1), cache)).rejects.toThrow(/not allocated for this model session/);
    // A cache that skipped allocation has nothing to write into.
    await expect(runDecoderSession(session, inputIds(1), new StaticCache({ max_cache_len: 128 }))).rejects.toThrow(/not allocated for this model session/);

    const batched = { input_ids: new Tensor("int64", new BigInt64Array(4).fill(1n), [2, 2]) };
    await expect(runDecoderSession(session, batched, cache)).rejects.toThrow(/batch_size 1 \(got 2\)/);

    // No inference ran, and the cache still serves its own session.
    expect(session.runs).toBe(0);
    expect(other.runs).toBe(0);
    expect(cache.get_seq_length()).toBe(0);
    await runDecoderSession(session, inputIds(1), cache);
    expect(session.runs).toBe(1);
    expect(cache.get_seq_length()).toBe(1);
    await cache.dispose();
  });

  it("rejects an attention mask that does not match the cached length", async () => {
    // The model derives the past length from the attention mask. If it disagrees with the
    // cache, e.g. when the cache is reused for a shorter input, the new entries would be
    // written at the wrong position without any error.
    const session = makeDecodeSession();
    session.inputNames.push("attention_mask");
    const cache = await makeAllocatedCache(session);
    const inputs = (numTokens, maskLength) => ({
      ...inputIds(numTokens),
      attention_mask: new Tensor("int64", new BigInt64Array(maskLength).fill(1n), [1, maskLength]),
    });

    await runDecoderSession(session, inputs(3, 3), cache);
    expect(cache.get_seq_length()).toBe(3);

    // The mask only covers the new tokens, as if the cache were empty.
    await expect(runDecoderSession(session, inputs(2, 2), cache)).rejects.toThrow(/holds 3 tokens.*must cover 5 tokens.*got 2/s);
    expect(session.runs).toBe(1);
    expect(cache.get_seq_length()).toBe(3);

    await runDecoderSession(session, inputs(2, 5), cache);
    expect(cache.get_seq_length()).toBe(5);
    await cache.dispose();
  });

  it("rejects a forward pass while another one is running on the same cache", async () => {
    const session = makeDecodeSession();
    const cache = await makeAllocatedCache(session);
    const run = session.run;
    /** @type {() => void} */
    let finish;
    session.run = async (feeds, fetches) => {
      await new Promise((resolve) => {
        finish = resolve;
      });
      return run(feeds, fetches);
    };

    const first = runDecoderSession(session, inputIds(3), cache);
    await expect(runDecoderSession(session, inputIds(3), cache)).rejects.toThrow(/concurrent forward pass/);
    finish();
    await first;
    expect(session.runs).toBe(1);
    expect(cache.get_seq_length()).toBe(3);

    // The cache is free again once the pass has finished.
    session.run = run;
    await runDecoderSession(session, inputIds(1), cache);
    expect(cache.get_seq_length()).toBe(4);
    await cache.dispose();
  });

  it("treats only key/value entries as attention entries, whatever their prefix", async () => {
    // Zaya keeps its conv and shift states under the `past_key_values.` prefix as well. They
    // have no sequence axis, and are overwritten as a whole like any other state.
    const withState = (shape) => {
      const session = makeDecodeSession();
      session.inputMetadata.push({ name: "past_key_values.0.conv_state", isTensor: true, type: "float32", shape });
      session.outputMetadata.push({ name: "present.0.conv_state", isTensor: true, type: "float32", shape });
      return session;
    };

    // The second to last axis is not a sequence axis: it is neither compared to
    // `max_cache_len` (128) when fixed, nor replaced by it when symbolic.
    const session = withState(["batch_size", 16, 3]);
    const cache = await makeAllocatedCache(session);
    expect(cache["past_key_values.0.conv_state"].dims).toEqual([1, 16, 3]);
    expect(cache["past_key_values.0.key"].dims).toEqual([1, NUM_KV_HEADS, 128, HEAD_DIM]);
    const symbolic = withState(["batch_size", "state_length", 3]);
    await expect(makeAllocatedCache(symbolic)).rejects.toThrow(/unable to resolve dimension 1 \("state_length"\).*conv_state/s);

    // Like any other state, it is not written in place.
    expect(cache._getFetches()["present.0.conv_state"]).toBeNull();
    expect(cache._getFetches()["present.0.key"]).toBe(cache["past_key_values.0.key"]);
    await cache.dispose();
  });

  it("stays usable after a failed run that only wrote attention entries", async () => {
    // A failed run only wrote beyond the committed length, where the next run writes again.
    const session = makeDecodeSession();
    const cache = await makeAllocatedCache(session);
    const run = session.run;
    session.run = async () => {
      throw new Error("run failed");
    };
    await expect(runDecoderSession(session, inputIds(3), cache)).rejects.toThrow(/run failed/);
    expect(cache.get_seq_length()).toBe(0);

    session.run = run;
    await runDecoderSession(session, inputIds(3), cache);
    expect(cache.get_seq_length()).toBe(3);
    await cache.dispose();
  });

  /** Create a fake decode session with a conv state, which is fed to the model like the attention entries. */
  function makeHybridDecodeSession(options) {
    const session = makeDecodeSession(options);
    session.inputMetadata.push({ name: "past_conv.0", isTensor: true, type: "float32", shape: ["batch_size", 8, 3] });
    session.outputMetadata.push({ name: "present_conv.0", isTensor: true, type: "float32", shape: ["batch_size", 8, 3] });
    session.inputNames.push("past_conv.0");
    return session;
  }

  /** Run a step, feeding the cache's current entries like `addPastKeyValues` does. */
  const runStep = (session, numTokens, cache) => runDecoderSession(session, { ...inputIds(numTokens), "past_conv.0": cache["past_conv.0"] }, cache);

  it("replaces non-attention states with the new outputs after each run, and releases the previous ones", async () => {
    const session = makeHybridDecodeSession();
    const cache = await makeAllocatedCache(session);
    const initial = cache["past_conv.0"];

    // The first run is fed the initial (zero) state, which the cache keeps no GPU buffer for.
    const first = await runStep(session, 3, cache);
    expect(session.feeds[0]["past_conv.0"]).toBe(initial.ort_tensor);
    expect(cache["past_conv.0"]).toBe(first["present_conv.0"]);
    expect(session.disposed).toEqual({});

    // The next run is fed the new state, which is then released once it has been replaced.
    const second = await runStep(session, 1, cache);
    expect(session.feeds[1]["past_conv.0"]).toBe(first["present_conv.0"].ort_tensor);
    expect(cache["past_conv.0"]).toBe(second["present_conv.0"]);
    expect(session.disposed).toEqual({ "present_conv.0": 1 });
    expect(cache.get_seq_length()).toBe(4);

    // The current state is released with the cache.
    await cache.dispose();
    expect(session.disposed).toEqual({ "present_conv.0": 2 });
    expect(device.buffers.every((buffer) => buffer.destroyed)).toBe(true);
  });

  it("keeps the previous non-attention states after a failed run, so the cache stays usable", async () => {
    // These states are only replaced once a run has succeeded, and attention entries are only
    // written beyond the committed length, where the next run writes again.
    const session = makeHybridDecodeSession();
    const cache = await makeAllocatedCache(session);
    const first = await runStep(session, 3, cache);

    const run = session.run;
    session.run = async () => {
      throw new Error("run failed");
    };
    await expect(runStep(session, 1, cache)).rejects.toThrow(/run failed/);
    expect(cache.get_seq_length()).toBe(3);
    expect(cache["past_conv.0"]).toBe(first["present_conv.0"]);

    session.run = run;
    await runStep(session, 1, cache);
    expect(session.feeds.at(-1)["past_conv.0"]).toBe(first["present_conv.0"].ort_tensor);
    expect(cache.get_seq_length()).toBe(4);
    await cache.dispose();
  });

  it("releases new non-attention states without replacing the previous ones if an output was not written in place", async () => {
    const session = makeHybridDecodeSession({ substituteName: "present.1.value" });
    const cache = await makeAllocatedCache(session);
    const initial = cache["past_conv.0"];
    await expect(runStep(session, 3, cache)).rejects.toThrow(/present\.1\.value.*not written into the pre-allocated cache tensor/);
    expect(cache["past_conv.0"]).toBe(initial);
    expect(session.disposed).toEqual({ logits: 1, "present.1.value": 1, "present_conv.0": 1 });
    await cache.dispose();
  });

  it("keeps the previous GPU-backed state alive if a later output was not written in place", async () => {
    const session = makeHybridDecodeSession();
    const cache = await makeAllocatedCache(session);
    const first = await runStep(session, 3, cache);

    // Only the next run fails to write an output in place.
    const run = session.run;
    session.run = async (feeds, fetches) => {
      const outputs = await run(feeds, fetches);
      outputs["present.1.value"] = new ONNX_NODE.Tensor("float32", new Float32Array(8), [1, 2, 2, 2]);
      return outputs;
    };
    await expect(runStep(session, 1, cache)).rejects.toThrow(/present\.1\.value.*not written into the pre-allocated cache tensor/);

    // Only the new outputs were released, not the state that the cache still holds.
    expect(cache["past_conv.0"]).toBe(first["present_conv.0"]);
    expect(session.disposed).toEqual({ logits: 1, "present_conv.0": 1 });
    await cache.dispose();
    expect(session.disposed).toEqual({ logits: 1, "present_conv.0": 2 });
  });

  it("holds the new states even if releasing the previous ones fails", async () => {
    const session = makeHybridDecodeSession();
    const cache = await makeAllocatedCache(session);
    const first = await runStep(session, 3, cache);
    first["present_conv.0"].dispose = () => {
      throw new Error("dispose failed");
    };

    await expect(runStep(session, 1, cache)).rejects.toThrow(/dispose failed/);
    // The run succeeded, so the step is committed and the new state is not released.
    const state = cache["past_conv.0"];
    expect(state).not.toBe(first["present_conv.0"]);
    expect(cache.get_seq_length()).toBe(4);
    expect(session.disposed).toEqual({});

    await runStep(session, 1, cache);
    expect(session.feeds.at(-1)["past_conv.0"]).toBe(state.ort_tensor);
    expect(session.disposed).toEqual({ "present_conv.0": 1 });
    await cache.dispose();
  });

  it("keeps the states that the cache holds alive at the end of generate(), and feeds them to the next one", async () => {
    // A tiny LFM2 model with a conv layer and an attention layer, on a fake WebGPU session.
    const config = new PretrainedConfig({
      model_type: "lfm2",
      layer_types: ["conv", "full_attention"],
      num_hidden_layers: 2,
      hidden_size: 8,
      num_attention_heads: 2,
      num_key_value_heads: 2,
      head_dim: 4,
      vocab_size: 4,
    });
    const kvShape = (length) => ["batch_size", 2, length, 4];
    const inputs = { "past_conv.0": ["batch_size", 8, 3], "past_key_values.1.key": kvShape("past_sequence_length"), "past_key_values.1.value": kvShape("past_sequence_length") };
    const outputs = { logits: ["batch_size", "sequence_length", 4], "present_conv.0": ["batch_size", 8, 3], "present.1.key": kvShape("total_sequence_length"), "present.1.value": kvShape("total_sequence_length") };
    const metadata = (shapes) => Object.entries(shapes).map(([name, shape]) => ({ name, isTensor: true, type: "float32", shape }));
    /** @type {Map<any, boolean>} Whether each state output was released. */
    const released = new Map();
    /** @type {Record<string, any>[]} */
    const feedsPerRun = [];
    const session = {
      config: { device: "webgpu" },
      inputNames: ["input_ids", "attention_mask", ...Object.keys(inputs)],
      inputMetadata: metadata(inputs),
      outputMetadata: metadata(outputs),
      async run(feeds, fetches) {
        // Fed a released state, ONNX Runtime would fail or read freed memory.
        expect(released.get(feeds["past_conv.0"]) ?? false).toBe(false);
        feedsPerRun.push(feeds);
        const length = feeds.input_ids.dims[1];
        const outputs = { logits: new ONNX_NODE.Tensor("float32", new Float32Array(length * 4), [1, length, 4]) };
        for (const [name, tensor] of Object.entries(fetches)) {
          if (tensor !== null) {
            outputs[name] = tensor;
          } else if (name === "present_conv.0") {
            const state = /** @type {any} */ (ONNX_NODE.Tensor).fromGpuBuffer({ destroy() {} }, { dataType: "float32", dims: [1, 8, 3], dispose: () => released.set(state, true) });
            released.set(state, false);
            outputs[name] = state;
          }
        }
        return outputs;
      },
    };
    const model = new Lfm2ForCausalLM(config, { model: session }, { generation_config: new GenerationConfig({ eos_token_id: 3 }) });

    const cache = new StaticCache({ max_cache_len: 16 });
    const prompt = new Tensor("int64", new BigInt64Array([1n, 2n]), [1, 2]);
    const sequences = await model.generate({ input_ids: prompt, past_key_values: cache, max_new_tokens: 3, do_sample: false });
    expect(feedsPerRun).toHaveLength(3);
    const held = cache["past_conv.0"].ort_tensor;
    expect(released.get(held)).toBe(false);
    // Every earlier state was released once it had been replaced.
    expect([...released.values()].filter(Boolean)).toHaveLength(2);

    // The next generation continues on the same cache, starting from the state it holds.
    await model.generate({ input_ids: sequences, past_key_values: cache, max_new_tokens: 2, do_sample: false });
    expect(feedsPerRun[3]["past_conv.0"]).toBe(held);

    await cache.dispose();
    expect([...released.values()].every(Boolean)).toBe(true);
  });
});

describe("long-generation resource behaviour (mocked WebGPU device)", () => {
  const ORT_ENV = ONNX_NODE.env;
  /** @type {FakeGpuDevice} */
  let device;

  useGpuBufferUsage();

  beforeEach(() => {
    device = new FakeGpuDevice();
    ORT_ENV.webgpu.device = device;
  });

  afterEach(() => {
    delete ORT_ENV.webgpu.device;
  });

  it("holds one wrapper per entry and allocates zero buffers across hundreds of steps", async () => {
    const NUM_STEPS = 300;

    // A fake decode session faithful to ORT's `run(feeds, fetches)` contract: fetched
    // outputs are returned as the exact ort tensors that were passed in, while `logits`
    // is a freshly ORT-allocated GPU tensor on every step.
    const session = {
      ...makeGqaSession(),
      inputNames: ["input_ids"],
      async run(feeds, fetches) {
        const logitsBuffer = { destroyed: false, destroy() {} };
        const logits = /** @type {any} */ (ONNX_NODE.Tensor).fromGpuBuffer(logitsBuffer, { dataType: "float32", dims: [1, 1, 4] });
        const outputs = { logits };
        for (const [name, tensor] of Object.entries(fetches)) {
          if (tensor !== null) outputs[name] = tensor;
        }
        return outputs;
      },
    };

    const cache = new StaticCache({ max_cache_len: NUM_STEPS });
    await cache._allocate(session, cacheInputNames(session), { batch_size: 1 });
    expect(device.buffers).toHaveLength(4);

    const fetches = cache._getFetches();
    const presentNames = Object.keys(fetches).filter((name) => fetches[name] !== null);
    /** @type {Map<string, Set<Tensor>>} Every distinct wrapper observed per present output. */
    const seenWrappers = new Map(presentNames.map((name) => [name, new Set()]));

    for (let step = 0; step < NUM_STEPS; ++step) {
      const outputs = await runDecoderSession(session, { input_ids: new Tensor("int64", new BigInt64Array([1n]), [1, 1]) }, cache);

      for (const name of presentNames) {
        seenWrappers.get(name).add(outputs[name]);
      }

      // This is the test's own cleanup, not `generate()`'s: it applies the identity-based
      // filter that `generate()` uses on its final outputs, to verify that the filter never
      // selects the cache's own tensors.
      const cachedTensors = new Set(Object.values(cache));
      for (const tensor of Object.values(outputs)) {
        if (tensor.location === "gpu-buffer" && !cachedTensors.has(tensor)) {
          tensor.dispose();
        }
      }
    }

    expect(cache.get_seq_length()).toBe(NUM_STEPS);

    // Exactly one wrapper per cache entry across all steps: the cache's own. No per-step
    // alias wrappers accumulate for the GC.
    for (const name of presentNames) {
      const wrappers = seenWrappers.get(name);
      expect(wrappers.size).toBe(1);
      expect(wrappers.has(cache[presentNameToPastName(name)])).toBe(true);
    }

    // The cache's own tensors survived the per-step cleanup.
    for (const name of presentNames) {
      expect(cache[presentNameToPastName(name)].location).toBe("gpu-buffer");
    }
    expect(device.buffers).toHaveLength(4);
    expect(device.buffers.every((buffer) => !buffer.destroyed)).toBe(true);

    await cache.dispose();
    expect(device.buffers.every((buffer) => buffer.destroyed)).toBe(true);
  });
});
