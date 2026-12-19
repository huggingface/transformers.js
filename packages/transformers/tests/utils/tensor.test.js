import { Tensor, cat, stack, layer_norm, mean_pooling, ones_like, zeros_like, full_like, rand, std_mean } from "../../src/transformers.js";
import { init } from "../init.js";

init();

describe("Tensor operations", () => {
  describe("constructor", () => {
    it("should wrap the ONNX Runtime tensor of another Tensor", () => {
      // The tensors Transformers.js creates and the ones the runtime returns must share one class.
      const t1 = new Tensor("float32", [1, 2, 3], [3]);
      const t2 = new Tensor(t1.ort_tensor);
      expect(t2.ort_tensor).toBe(t1.ort_tensor);
      expect(t2.tolist()).toEqual([1, 2, 3]);
    });
  });

  describe("cat", () => {
    it("should concatenate on dim=0", () => {
      const t1 = new Tensor("float32", [1, 2, 3], [1, 3]);
      const t2 = new Tensor("float32", [4, 5, 6, 7, 8, 9], [2, 3]);
      const t3 = new Tensor("float32", [10, 11, 12], [1, 3]);

      const target1 = new Tensor("float32", [1, 2, 3, 4, 5, 6, 7, 8, 9], [3, 3]);
      const target2 = new Tensor("float32", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], [4, 3]);

      // 2 tensors
      const concatenated1 = cat([t1, t2], 0);
      expect(concatenated1).toEqual(target1);

      // 3 tensors
      const concatenated2 = cat([t1, t2, t3], 0);
      expect(concatenated2).toEqual(target2);
    });

    it("should concatenate on dim=1", () => {
      const t1 = new Tensor("float32", [1, 2, 3, -1, -2, -3], [2, 3, 1]);
      const t2 = new Tensor("float32", [4, -4], [2, 1, 1]);
      const t3 = new Tensor("float32", [5, 6, -5, -6], [2, 2, 1]);

      const target1 = new Tensor("float32", [1, 2, 3, 4, -1, -2, -3, -4], [2, 4, 1]);
      const target2 = new Tensor("float32", [1, 2, 3, 4, 5, 6, -1, -2, -3, -4, -5, -6], [2, 6, 1]);

      // 2 tensors
      const concatenated1 = cat([t1, t2], 1);
      expect(concatenated1).toEqual(target1);

      // 3 tensors
      const concatenated2 = cat([t1, t2, t3], 1);
      expect(concatenated2).toEqual(target2);
    });

    it("should concatenate on dim=-2", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15, 16], [2, 1, 3, 2]);
      const t2 = new Tensor("float32", [7, 8, 9, 10, 17, 18, 19, 20], [2, 1, 2, 2]);

      const target = new Tensor("float32", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20], [2, 1, 5, 2]);

      const concatenated = cat([t1, t2], -2);

      expect(concatenated).toEqual(target);
    });

    it("should throw when non-concatenated dimensions do not match", () => {
      const a = new Tensor("float32", [1, 2, 3, 4, 5, 6], [2, 3]);
      const b = new Tensor("float32", [1, 2, 3, 4, 5, 6], [3, 2]);

      expect(() => cat([a, b], 0)).toThrow("Tensor 1 has shape [3,2]; expected rank 2 and sizes matching [2,3] except in dimension 0.");
      expect(() => cat([a, b], -2)).toThrow("except in dimension 0.");
      // Matching on the non-concatenated dim is still fine
      const c = new Tensor("float32", [7, 8, 9, 10], [2, 2]);
      expect(cat([a, c], 1)).toEqual(new Tensor("float32", [1, 2, 3, 7, 8, 4, 5, 6, 9, 10], [2, 5]));
    });

    it("should throw when tensors have different ranks", () => {
      const a = new Tensor("float32", [1, 2, 3, 4, 5, 6], [2, 3]);
      const b = new Tensor("float32", [1, 2, 3], [3]);

      expect(() => cat([a, b], 0)).toThrow("Tensor 1 has shape [3]; expected rank 2 and sizes matching [2,3] except in dimension 0.");
    });

    it("should throw on an empty list", () => {
      expect(() => cat([])).toThrow("Expected a non-empty list of tensors to concatenate.");
    });
  });

  describe("slice", () => {
    it("should return a given row dim", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4, 5, 6], [3, 2]);
      const t2 = t1.slice(1);
      const target = new Tensor("float32", [3, 4], [2]);
      expect(t2).toEqual(target);
    });

    it("should return a range of rows", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4, 5, 6], [3, 2]);
      const t2 = t1.slice([1, 3]);
      const target = new Tensor("float32", [3, 4, 5, 6], [2, 2]);
      expect(t2).toEqual(target);
    });

    it("should return a crop", () => {
      const t1 = new Tensor(
        "float32",
        Array.from({ length: 28 }, (_, i) => i + 1),
        [4, 7],
      );
      const t2 = t1.slice([1, -1], [1, -1]);
      const target = new Tensor("float32", [9, 10, 11, 12, 13, 16, 17, 18, 19, 20], [2, 5]);
      expect(t2).toEqual(target);
    });

    it("should return the whole tensor when all indices are null/unset", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4, 5, 6], [3, 2]);
      const t2 = t1.slice();
      expect(t2).toEqual(t1);
    });

    it("should return the whole dimension when index is null", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4, 5, 6], [3, 2]);
      const t2 = t1.slice(null);
      expect(t2).toEqual(t1);
    });

    it("should slice from index to end when [start, null] is used", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4, 5, 6], [3, 2]);
      const t2 = t1.slice([1, null]);
      const target = new Tensor("float32", [3, 4, 5, 6], [2, 2]);
      expect(t2).toEqual(target);
    });

    it("should slice from beginning to index when [null, end] is used", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4, 5, 6], [3, 2]);
      const t2 = t1.slice([null, 2]);
      const target = new Tensor("float32", [1, 2, 3, 4], [2, 2]);
      expect(t2).toEqual(target);
    });

    it("should handle [null, null] as full slice", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4, 5, 6], [3, 2]);
      const t2 = t1.slice([null, null]);
      expect(t2).toEqual(t1);
    });

    it("should select a single element when a number is used in slice", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4, 5, 6], [3, 2]);
      const t2 = t1.slice(2, 1);
      const target = new Tensor("float32", [6], []);
      expect(t2).toEqual(target);
    });

    it("should select a single row when a number is used in slice", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4, 5, 6], [3, 2]);
      const t2 = t1.slice(0);
      const target = new Tensor("float32", [1, 2], [2]);
      expect(t2).toEqual(target);
    });

    it("should select a single column when a number is used in slice", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4, 5, 6], [3, 2]);
      const t2 = t1.slice(null, 1);
      const target = new Tensor("float32", [2, 4, 6], [3]);
      expect(t2).toEqual(target);
    });

    it("should handle negative indices in slice", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4, 5, 6], [3, 2]);
      const t2 = t1.slice(-1);
      const target = new Tensor("float32", [5, 6], [2]);
      expect(t2).toEqual(target);
    });
  });

  describe("stack", () => {
    const t1 = new Tensor("float32", [0, 1, 2, 3, 4, 5], [1, 3, 2]);

    it("should throw when tensors have different shapes", () => {
      const t2 = new Tensor("float32", [0, 1, 2, 3], [1, 2, 2]);
      expect(() => stack([t1, t2], 0)).toThrow("Tensor 1 has shape [1,1,2,2]");
    });

    it("should stack on dim=0", () => {
      const target1 = new Tensor("float32", [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5], [2, 1, 3, 2]);
      const target2 = new Tensor("float32", [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5], [3, 1, 3, 2]);

      // 2 tensors
      const stacked1 = stack([t1, t1], 0);
      expect(stacked1).toEqual(target1);

      // 3 tensors
      const stacked2 = stack([t1, t1, t1], 0);
      expect(stacked2).toEqual(target2);
    });

    it("should stack on dim=1", () => {
      const target1 = new Tensor("float32", [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5], [1, 2, 3, 2]);
      const target2 = new Tensor("float32", [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5], [1, 3, 3, 2]);

      // 2 tensors
      const stacked1 = stack([t1, t1], 1);
      expect(stacked1).toEqual(target1);

      // 3 tensors
      const stacked2 = stack([t1, t1, t1], 1);
      expect(stacked2).toEqual(target2);
    });

    it("should stack on dim=-1", () => {
      const target1 = new Tensor("float32", [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5], [1, 3, 2, 2]);
      const target2 = new Tensor("float32", [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5], [1, 3, 2, 3]);

      // 2 tensors
      const stacked1 = stack([t1, t1], -1);
      expect(stacked1).toEqual(target1);

      // 3 tensors
      const stacked2 = stack([t1, t1, t1], -1);
      expect(stacked2).toEqual(target2);
    });
  });

  describe("permute", () => {
    it("should permute", () => {
      const x = new Tensor("float32", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23], [2, 3, 4]);
      // Permute axes to (0, 1, 2) - No change
      const permuted_1 = x.permute(0, 1, 2);
      const target_1 = x;
      expect(permuted_1).toEqual(target_1);

      // Permute axes to (0, 2, 1)
      const permuted_2 = x.permute(0, 2, 1);
      const target_2 = new Tensor("float32", [0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11, 12, 16, 20, 13, 17, 21, 14, 18, 22, 15, 19, 23], [2, 4, 3]);
      expect(permuted_2).toEqual(target_2);

      // Permute axes to (1, 0, 2)
      const permuted_3 = x.permute(1, 0, 2);
      const target_3 = new Tensor("float32", [0, 1, 2, 3, 12, 13, 14, 15, 4, 5, 6, 7, 16, 17, 18, 19, 8, 9, 10, 11, 20, 21, 22, 23], [3, 2, 4]);
      expect(permuted_3).toEqual(target_3);

      // Permute axes to (1, 2, 0)
      const permuted_4 = x.permute(1, 2, 0);
      const target_4 = new Tensor("float32", [0, 12, 1, 13, 2, 14, 3, 15, 4, 16, 5, 17, 6, 18, 7, 19, 8, 20, 9, 21, 10, 22, 11, 23], [3, 4, 2]);
      expect(permuted_4).toEqual(target_4);

      // Permute axes to (2, 0, 1)
      const permuted_5 = x.permute(2, 0, 1);
      const target_5 = new Tensor("float32", [0, 4, 8, 12, 16, 20, 1, 5, 9, 13, 17, 21, 2, 6, 10, 14, 18, 22, 3, 7, 11, 15, 19, 23], [4, 2, 3]);
      expect(permuted_5).toEqual(target_5);

      // Permute axes to (2, 1, 0)
      const permuted_6 = x.permute(2, 1, 0);
      const target_6 = new Tensor("float32", [0, 12, 4, 16, 8, 20, 1, 13, 5, 17, 9, 21, 2, 14, 6, 18, 10, 22, 3, 15, 7, 19, 11, 23], [4, 3, 2]);
      expect(permuted_6).toEqual(target_6);
    });
  });

  describe("map", () => {
    it("should double", () => {
      const original = new Tensor("float32", [1, 2, 3, 4, 5, 6], [2, 3]);
      const target = new Tensor("float32", [2, 4, 6, 8, 10, 12], [2, 3]);

      const doubled = original.map((x) => x * 2);
      expect(doubled).toEqual(target);
    });
  });

  describe("mean", () => {
    const t1 = new Tensor("float32", [1, 2, 3, 4, 5, 6], [2, 3, 1]);
    it("should calculate mean over the entire tensor", () => {
      const target = new Tensor("float32", [3.5], []);
      expect(t1.mean()).toBeCloseToNested(target);
    });

    it("should calculate mean over dimension 0", () => {
      const target0 = new Tensor("float32", [2.5, 3.5, 4.5], [3, 1]);
      expect(t1.mean(0)).toBeCloseToNested(target0);
    });

    it("should calculate mean over dimension 1", () => {
      const target1 = new Tensor("float32", [2, 5], [2, 1]);
      expect(t1.mean(1)).toBeCloseToNested(target1);
    });

    it("should calculate mean over dimension -1", () => {
      const target2 = new Tensor("float32", [1, 2, 3, 4, 5, 6], [2, 3]);
      expect(t1.mean(-1)).toBeCloseToNested(target2);
    });
  });

  describe("std_mean", () => {
    it("should return std_mean for the entire tensor", () => {
      const t = new Tensor("float32", [1, 2, 3, 4, 5, 6], [2, 3]);
      const [stdVal, meanVal] = std_mean(t);
      expect(stdVal).toBeCloseToNested(new Tensor("float32", [1.8708287477493286], []));
      expect(meanVal).toBeCloseToNested(new Tensor("float32", [3.5], []));
    });
  });

  describe("min", () => {
    it("should return the minimum over the entire tensor", () => {
      const t1 = new Tensor("float32", [3, -2, 5, 0], [2, 2]);
      const target = new Tensor("float32", [-2], []);
      const result = t1.min();
      expect(result).toEqual(target);
    });

    it("should return the minimum over dimension 1", () => {
      const t2 = new Tensor("float32", [4, 2, -1, 0, 6, 5], [3, 2]);
      const target = new Tensor("float32", [2, -1, 5], [3]);
      const result = t2.min(1);
      expect(result).toEqual(target);
    });
  });

  describe("max", () => {
    it("should return the maximum over the entire tensor", () => {
      const t1 = new Tensor("float32", [3, 10, -2, 7], [2, 2]);
      const target = new Tensor("float32", [10], []);
      const result = t1.max();
      expect(result).toEqual(target);
    });

    it("should return the maximum over dimension 0", () => {
      const t2 = new Tensor("float32", [1, 2, 4, 5, 9, 3], [3, 2]);
      const target = new Tensor("float32", [9, 5], [2]);
      const result = t2.max(0);
      expect(result).toEqual(target);
    });
  });

  describe("sum", () => {
    it("should calculate sum over entire tensor", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4, 5, 6], [2, 3]);
      const target = new Tensor("float32", [21], []);
      const result = t1.sum();
      expect(result).toBeCloseToNested(target);
    });

    it("should calculate sum over dimension 0", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4, 5, 6], [2, 3]);
      const target = new Tensor("float32", [5, 7, 9], [3]);
      const result = t1.sum(0);
      expect(result).toBeCloseToNested(target);
    });

    it("should calculate sum over dimension 1", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4, 5, 6], [2, 3]);
      const target = new Tensor("float32", [6, 15], [2]);
      const result = t1.sum(1);
      expect(result).toBeCloseToNested(target);
    });

    it("should keep the sign of negative values", () => {
      const t1 = new Tensor("float32", [-1, 2, -3, 4], [2, 2]);
      expect(t1.sum().item()).toBeCloseTo(2);
      expect(t1.sum(1)).toBeCloseToNested(new Tensor("float32", [1, 1], [2]));
    });

    it("should sum int64 tensors", () => {
      const t1 = new Tensor("int64", [-1n, 2n, 3n, 4n], [2, 2]);
      expect(t1.sum().item()).toEqual(8n);
      expect(t1.sum(0).tolist()).toEqual([2n, 6n]);
    });
  });

  describe("norm", () => {
    it("should calculate L2 norm over entire tensor", () => {
      const t1 = new Tensor("float32", [3, 4], [2]);
      const target = new Tensor("float32", [5], []);
      const result = t1.norm();
      expect(result).toBeCloseToNested(target);
    });

    it("should calculate L2 norm over dimension 0", () => {
      const t1 = new Tensor("float32", [3, 4, 6, 8], [2, 2]);
      const target = new Tensor("float32", [6.7082, 8.9443], [2]);
      const result = t1.norm(2, 0);
      expect(result).toBeCloseToNested(target);
    });

    it("should use absolute values for the L1 norm", () => {
      const t1 = new Tensor("float32", [-3, 4, 1, -2], [2, 2]);
      expect(t1.norm(1).item()).toBeCloseTo(10);
      expect(t1.norm(1, 1)).toBeCloseToNested(new Tensor("float32", [7, 3], [2]));
    });

    it("should use absolute values for odd p", () => {
      const t1 = new Tensor("float32", [-3, 4], [2]);
      expect(t1.norm(3).item()).toBeCloseTo(Math.cbrt(91));
    });

    it("should return the max absolute value for p=Infinity", () => {
      const t1 = new Tensor("float32", [-3, 2, 1, -5], [2, 2]);
      expect(t1.norm(Infinity).item()).toBeCloseTo(5);
      expect(t1.norm(Infinity, 1)).toBeCloseToNested(new Tensor("float32", [3, 5], [2]));
      expect(t1.norm(Infinity, 0, true)).toBeCloseToNested(new Tensor("float32", [3, 5], [1, 2]));
    });

    it("should return the min absolute value for p=-Infinity", () => {
      const t1 = new Tensor("float32", [-3, 2, 1, -5], [2, 2]);
      expect(t1.norm(-Infinity).item()).toBeCloseTo(1);
      expect(t1.norm(-Infinity, 1)).toBeCloseToNested(new Tensor("float32", [2, 1], [2]));
      expect(t1.norm(-Infinity, 0, true)).toBeCloseToNested(new Tensor("float32", [1, 2], [1, 2]));
    });
  });

  describe("normalize", () => {
    it("should normalize a vector correctly", () => {
      const t1 = new Tensor("float32", [3, 4], [1, 2]);
      const target = new Tensor("float32", [0.6, 0.8], [1, 2]);
      const normalized = t1.normalize();
      expect(normalized).toBeCloseToNested(target);
    });

    it("should normalize along dimension", () => {
      const t1 = new Tensor("float32", [1, 2, 2, 3], [2, 2]);
      const target = new Tensor("float32", [0.4472, 0.8944, 0.5547, 0.8321], [2, 2]);
      const normalized = t1.normalize();
      expect(normalized).toBeCloseToNested(target);
    });

    it("should L1-normalize vectors with negative values", () => {
      const t1 = new Tensor("float32", [-3, 4, 1, -1], [2, 2]);
      const target = new Tensor("float32", [-3 / 7, 4 / 7, 0.5, -0.5], [2, 2]);
      const normalized = t1.normalize(1, 1);
      expect(normalized).toBeCloseToNested(target);
    });
  });

  describe("mean_pooling", () => {
    it("should average only the attended tokens", () => {
      // 2 sequences of 3 tokens, embedDim 2; the second sequence has one padding token.
      const hidden = new Tensor("float32", [1, 2, 3, 4, 5, 6, 10, 20, 30, 40, 99, 99], [2, 3, 2]);
      const mask = new Tensor("int64", [1n, 1n, 1n, 1n, 1n, 0n], [2, 3]);
      const target = new Tensor("float32", [3, 4, 20, 30], [2, 2]);
      expect(mean_pooling(hidden, mask)).toEqual(target);
    });

    it("should match a per-dimension reference implementation exactly", () => {
      const [batchSize, seqLength, embedDim] = [3, 7, 16];
      const hidden = rand([batchSize, seqLength, embedDim]);
      // Trailing padding, padding between tokens, and weights other than 1.
      // prettier-ignore
      const maskData = new BigInt64Array([
        1n, 1n, 1n, 1n, 1n, 1n, 1n,
        1n, 0n, 0n, 0n, 0n, 0n, 0n,
        1n, 0n, 2n, 3n, 0n, 1n, 0n,
      ]);
      const mask = new Tensor("int64", maskData, [batchSize, seqLength]);

      const expected = new Float32Array(batchSize * embedDim);
      for (let i = 0; i < batchSize; ++i) {
        for (let k = 0; k < embedDim; ++k) {
          let sum = 0;
          let count = 0;
          for (let j = 0; j < seqLength; ++j) {
            const attn = Number(maskData[i * seqLength + j]);
            count += attn;
            sum += hidden.data[(i * seqLength + j) * embedDim + k] * attn;
          }
          expected[i * embedDim + k] = sum / count;
        }
      }
      expect(mean_pooling(hidden, mask).data).toEqual(expected);
    });

    it("returns zeros for a sequence with no attended tokens", () => {
      // Matches sentence-transformers, which clamps the denominator to 1e-9
      // so an all-padding row produces zeros rather than NaN.
      const hidden = new Tensor("float32", [1, 2, 3, 4], [1, 2, 2]);
      const mask = new Tensor("int64", [0n, 0n], [1, 2]);
      expect(Array.from(mean_pooling(hidden, mask).data)).toEqual([0, 0]);
    });

    it("should ignore non-finite values at padding positions", () => {
      const hidden = new Tensor("float32", [1, 2, 3, 4, NaN, Infinity], [1, 3, 2]);
      const mask = new Tensor("int64", [1n, 1n, 0n], [1, 3]);
      expect(Array.from(mean_pooling(hidden, mask).data)).toEqual([2, 3]);
    });
  });

  describe("layer_norm", () => {
    it("should calculate layer norm", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4, 5, 6], [2, 3]);

      const target = new Tensor("float32", [-1.2247356176376343, 0.0, 1.2247356176376343, -1.2247357368469238, -1.1920928955078125e-7, 1.2247354984283447], [2, 3]);

      const norm = layer_norm(t1, [t1.dims.at(-1)]);
      expect(norm).toBeCloseToNested(target);
    });
  });

  describe("sigmoid", () => {
    it("should apply the sigmoid function to each element in the tensor", () => {
      const t1 = new Tensor("float32", [0, 1, -1, 5, -5], [5]);
      const target = new Tensor("float32", [0.5, 1 / (1 + Math.exp(-1)), 1 / (1 + Math.exp(1)), 1 / (1 + Math.exp(-5)), 1 / (1 + Math.exp(5))], [5]);

      const result = t1.sigmoid();
      expect(result).toBeCloseToNested(target);
    });
  });

  describe("tolist", () => {
    it("should work with scalar tensors", () => {
      const t1 = new Tensor("float32", [42], []);
      const arr = t1.tolist();
      expect(arr).toBe(42);
    });
    it("should return nested arrays for a 2D tensor", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4], [2, 2]);
      const arr = t1.tolist();
      expect(arr).toEqual([
        [1, 2],
        [3, 4],
      ]);
    });
  });

  describe("mul", () => {
    it("should multiply constant", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4], [2, 2]);
      const target = new Tensor("float32", [2, 4, 6, 8], [2, 2]);

      const result = t1.mul(2);
      expect(result).toBeCloseToNested(target);
    });
  });

  describe("div", () => {
    it("should divide constant", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4], [2, 2]);
      const target = new Tensor("float32", [0.5, 1, 1.5, 2], [2, 2]);

      const result = t1.div(2);
      expect(result).toBeCloseToNested(target);
    });
  });

  describe("add", () => {
    it("should add constant", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4], [2, 2]);
      const target = new Tensor("float32", [3, 4, 5, 6], [2, 2]);

      const result = t1.add(2);
      expect(result).toBeCloseToNested(target);
    });
  });

  describe("sub", () => {
    it("should subtract constant", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4], [2, 2]);
      const target = new Tensor("float32", [-1, 0, 1, 2], [2, 2]);

      const result = t1.sub(2);
      expect(result).toBeCloseToNested(target);
    });
  });

  describe("remainder", () => {
    it.each(["uint8", "uint16", "uint32", "uint64", "bool"])("should reject negative divisors for %s without mutating the input", (type) => {
      const values = type === "uint64" ? [1n, 0n] : [1, 0];
      const tensor = new Tensor(type, values, [2]);
      for (const divisor of [-1, -2, -1n, -2n]) {
        expect(() => tensor.remainder(divisor)).toThrow("Negative divisors are not supported");
        expect(Array.from(tensor.data)).toEqual(values);
        expect(() => tensor.remainder_(divisor)).toThrow("Negative divisors are not supported");
        expect(Array.from(tensor.data)).toEqual(values);
      }
    });
    it.each(["uint8", "uint16", "uint32", "uint64", "bool"])("should still support positive divisors for %s", (type) => {
      const values = type === "uint64" ? [1n, 0n] : [1, 0];
      for (const divisor of [2, 2n]) {
        const tensor = new Tensor(type, values, [2]);
        expect(Array.from(tensor.remainder(divisor).data)).toEqual(values);
        expect(Array.from(tensor.data)).toEqual(values);
        expect(tensor.remainder_(divisor)).toBe(tensor);
        expect(Array.from(tensor.data)).toEqual(values);
      }
    });
    it.each(["int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64", "bool"])("should reject zero divisors for %s without mutating the input", (type) => {
      const values = type.endsWith("64") ? [1n, 0n] : [1, 0];
      const tensor = new Tensor(type, values, [2]);
      for (const divisor of [0, -0, 0n]) {
        expect(() => tensor.remainder(divisor)).toThrow("Division by zero");
        expect(() => tensor.remainder_(divisor)).toThrow("Division by zero");
        expect(Array.from(tensor.data)).toEqual(values);
      }
    });
    it.each(["float32", "float64"])("should return NaN for %s with a zero divisor", (type) => {
      const tensor = new Tensor(type, [1, 0, -1], [3]);
      expect(Array.from(tensor.remainder(0).data)).toEqual([NaN, NaN, NaN]);
      expect(Array.from(tensor.data)).toEqual([1, 0, -1]);
      expect(Array.from(tensor.remainder_(0).data)).toEqual([NaN, NaN, NaN]);
    });
    it.each(["float32", "float64"])("should preserve small %s remainders with large same-sign divisors", (type) => {
      for (const [divisor, values] of [
        [1e20, [1, 3]],
        [-1e20, [-1, -3]],
      ]) {
        const tensor = new Tensor(type, values, [2]);
        expect(Array.from(tensor.remainder(divisor).data)).toEqual(values);
        expect(Array.from(tensor.data)).toEqual(values);
        expect(Array.from(tensor.remainder_(divisor).data)).toEqual(values);
      }
    });
    it("should follow the sign of the divisor (python-style modulo)", () => {
      const t1 = new Tensor("float32", [-3, -1, 0, 1, 3, 4.5], [6]);
      const target = new Tensor("float32", [1, 1, 0, 1, 1, 0.5], [6]);

      const result = t1.remainder(2);
      expect(result).toBeCloseToNested(target);
    });
    it("should support a negative divisor", () => {
      const t1 = new Tensor("float32", [3, -3], [2]);
      const target = new Tensor("float32", [-1, -1], [2]);

      const result = t1.remainder(-2);
      expect(result).toBeCloseToNested(target);
    });
    it("should support int64 (bigint) tensors", () => {
      const t1 = new Tensor("int64", [-3n, -1n, 0n, 1n, 3n], [5]);
      const target = new Tensor("int64", [1n, 1n, 0n, 1n, 1n], [5]);

      const result = t1.remainder(2);
      expect(result).toEqual(target);
    });
    it("should support negative bigint divisors and leave exact multiples at zero", () => {
      const tensor = new Tensor("int64", [-4n, -3n, 0n, 3n, 4n], [5]);
      const expected = [0n, -1n, 0n, -1n, 0n];
      expect(Array.from(tensor.remainder(-2n).data)).toEqual(expected);
      expect(Array.from(tensor.remainder_(-2n).data)).toEqual(expected);
    });
    it("should operate in place with remainder_", () => {
      const t1 = new Tensor("int64", [-1n], []);
      const result = t1.remainder_(2);
      expect(result).toBe(t1);
      expect(t1.item()).toBe(1n);
    });
  });
  describe("gt", () => {
    it("should perform element-wise greater than comparison with a scalar", () => {
      const t1 = new Tensor("float32", [1, 5, 3, 7], [4]);
      const target = new Tensor("bool", [0, 1, 0, 1], [4]);
      const result = t1.gt(4);
      expect(result).toEqual(target);
    });
  });

  describe("lt", () => {
    it("should perform element-wise less than comparison with a scalar", () => {
      const t1 = new Tensor("float32", [1, 5, 3, 7], [4]);
      const target = new Tensor("bool", [1, 0, 1, 0], [4]);
      const result = t1.lt(4);
      expect(result).toEqual(target);
    });
  });

  describe("squeeze", () => {
    it("should remove all dimensions of size 1", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4], [1, 4]);
      const target = new Tensor("float32", [1, 2, 3, 4], [4]);

      const result = t1.squeeze();
      expect(result).toEqual(target);
    });
    it("should remove a specified dimension", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4], [1, 1, 2, 2]);
      const result = t1.squeeze(1);
      const target = new Tensor("float32", [1, 2, 3, 4], [1, 2, 2]);
      expect(result).toEqual(target);
    });
    it("should remove multiple dimensions", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4], [1, 1, 2, 1, 2]);
      const result = t1.squeeze([0, 3]);
      const target = new Tensor("float32", [1, 2, 3, 4], [1, 2, 2]);
      expect(result).toEqual(target);
    });
  });

  describe("unsqueeze", () => {
    it("should add a dimension at the specified axis", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4], [4]);
      const target = new Tensor("float32", [1, 2, 3, 4], [1, 4]);

      const result = t1.unsqueeze(0);
      expect(result).toEqual(target);
    });
  });

  describe("flatten", () => {
    it("should flatten a 2D tensor into 1D by default", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4, 5, 6], [2, 3]);
      const target = new Tensor("float32", [1, 2, 3, 4, 5, 6], [6]);

      const result = t1.flatten();
      expect(result).toEqual(target);
    });
  });

  describe("neg", () => {
    it("should compute the negative of each element in the tensor", () => {
      const t1 = new Tensor("float32", [1, -2, 0, 3], [4]);
      const target = new Tensor("float32", [-1, 2, -0, -3], [4]);

      const result = t1.neg();
      expect(result).toEqual(target);
    });
  });

  describe("view", () => {
    it("should reshape the tensor to the specified dimensions", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4, 5, 6], [2, 3]);
      const target = new Tensor("float32", [1, 2, 3, 4, 5, 6], [3, 2]);

      const result = t1.view(3, 2);
      expect(result).toEqual(target);
    });

    it("should reshape the tensor with an inferred dimension (-1)", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4, 5, 6], [2, 3]);
      const target = new Tensor("float32", [1, 2, 3, 4, 5, 6], [1, 6]);

      const result = t1.view(1, -1);
      expect(result).toEqual(target);
    });

    it("should throw if multiple inferred dimensions are used", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4, 5, 6], [2, 3]);
      expect(() => t1.view(-1, -1)).toThrow();
    });
  });

  describe("clamp", () => {
    it("should clamp values between min and max", () => {
      const t1 = new Tensor("float32", [-2, -1, 0, 1, 2, 3], [6]);
      const target = new Tensor("float32", [-1, -1, 0, 1, 2, 2], [6]);

      const result = t1.clamp(-1, 2);
      expect(result).toEqual(target);
    });
  });

  describe("round", () => {
    it("should round elements to the nearest integer", () => {
      const t1 = new Tensor("float32", [0.1, 1.4, 2.5, 3.9, -1.2], [5]);
      const target = new Tensor("float32", [0, 1, 3, 4, -1], [5]);

      const result = t1.round();
      expect(result).toEqual(target);
    });
  });

  describe("ones_like", () => {
    it("should create a tensor of all ones with the same shape as the input", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4], [2, 2]);
      const result = ones_like(t1);
      const target = new Tensor("int64", [1n, 1n, 1n, 1n], [2, 2]);
      expect(result).toEqual(target);
    });
  });

  describe("zeros_like", () => {
    it("should create a tensor of all zeros with the same shape as the input", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4], [2, 2]);
      const result = zeros_like(t1);
      const target = new Tensor("int64", [0n, 0n, 0n, 0n], [2, 2]);
      expect(result).toEqual(target);
    });
  });

  describe("full_like", () => {
    it("should create a tensor filled with a number, matching the shape of the original", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4], [2, 2]);
      const result = full_like(t1, 10);
      const target = new Tensor("float32", [10, 10, 10, 10], [2, 2]);
      expect(result).toEqual(target);
    });
    it("should create a boolean tensor with the same shape", () => {
      const t2 = new Tensor("bool", [true, false], [2]);
      const result = full_like(t2, true);
      const target = new Tensor("bool", [true, true], [2]);
      expect(result).toEqual(target);
    });

    it("should create a bigint tensor with the same shape", () => {
      const t3 = new Tensor("int64", [1n, 2n], [2]);
      const result = full_like(t3, 123n);
      const target = new Tensor("int64", [123n, 123n], [2]);
      expect(result).toEqual(target);
    });
  });

  describe("rand", () => {
    it("should create a tensor of random values between 0 and 1 with the given shape", () => {
      const shape = [2, 2];
      const random = rand(shape);
      expect(random.type).toBe("float32");
      expect(random.dims).toEqual(shape);
      random.data.forEach((val) => {
        expect(val).toBeGreaterThanOrEqual(0);
        expect(val).toBeLessThan(1);
      });
    });
  });

  describe("to", () => {
    it("float32 to int32 (number to number)", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4, 5, 6], [2, 3]);

      const target = new Tensor("int32", [1, 2, 3, 4, 5, 6], [2, 3]);

      const t2 = t1.to("int32");
      expect(t2).toEqual(target);
    });
    it("float32 to int64 (number to bigint)", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4, 5, 6], [2, 3]);

      const target = new Tensor("int64", [1n, 2n, 3n, 4n, 5n, 6n], [2, 3]);

      const t2 = t1.to("int64");
      expect(t2).toEqual(target);
    });
    it("int64 to float32 (bigint to number)", () => {
      const t1 = new Tensor("int64", [1n, 2n, 3n, 4n, 5n, 6n], [2, 3]);

      const target = new Tensor("float32", [1, 2, 3, 4, 5, 6], [2, 3]);

      const t2 = t1.to("float32");
      expect(t2).toEqual(target);
    });
    it("int32 to uint32", () => {
      const t1 = new Tensor("int32", [-1, 2, -3, 4, -5, 6], [2, 3]);

      const target = new Tensor("uint32", [4294967295, 2, 4294967293, 4, 4294967291, 6], [2, 3]);

      const t2 = t1.to("uint32");
      expect(t2).toEqual(target);
    });
    it("int16 to int8 (overflow)", () => {
      const t1 = new Tensor("int16", [0, 1, 128, 256, 257, 512], [2, 3]);

      const target = new Tensor("int8", [0, 1, -128, 0, 1, 0], [2, 3]);

      const t2 = t1.to("int8");
      expect(t2).toEqual(target);
    });
  });

  describe("repeat", () => {
    it("should repeat a 1D tensor", () => {
      const t1 = new Tensor("float32", [1, 2, 3], [3]);
      const t2 = t1.repeat(2);
      const target = new Tensor("float32", [1, 2, 3, 1, 2, 3], [6]);
      expect(t2).toEqual(target);
    });

    it("should repeat a 2D tensor along both dimensions", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4], [2, 2]);
      const t2 = t1.repeat(2, 3);
      // Shape becomes [4, 6]
      // [[1, 2], [3, 4]] repeated 2x along dim0 and 3x along dim1
      const target = new Tensor("float32", [1, 2, 1, 2, 1, 2, 3, 4, 3, 4, 3, 4, 1, 2, 1, 2, 1, 2, 3, 4, 3, 4, 3, 4], [4, 6]);
      expect(t2).toEqual(target);
    });

    it("should repeat with more dimensions than tensor has (prepend 1s)", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4], [2, 2]);
      const t2 = t1.repeat(2, 1, 1);
      // Tensor is treated as [1, 2, 2], repeated [2, 1, 1] -> [2, 2, 2]
      const target = new Tensor("float32", [1, 2, 3, 4, 1, 2, 3, 4], [2, 2, 2]);
      expect(t2).toEqual(target);
    });

    it("should repeat a 3D tensor", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4], [1, 2, 2]);
      const t2 = t1.repeat(2, 1, 1);
      const target = new Tensor("float32", [1, 2, 3, 4, 1, 2, 3, 4], [2, 2, 2]);
      expect(t2).toEqual(target);
    });

    it("should repeat with ones (no actual repetition)", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4, 5, 6], [2, 3]);
      const t2 = t1.repeat(1, 1);
      const target = new Tensor("float32", [1, 2, 3, 4, 5, 6], [2, 3]);
      expect(t2).toEqual(target);
    });

    it("should repeat a scalar tensor", () => {
      const t1 = new Tensor("float32", [5], [1]);
      const t2 = t1.repeat(4);
      const target = new Tensor("float32", [5, 5, 5, 5], [4]);
      expect(t2).toEqual(target);
    });

    it("should handle int64 tensor type", () => {
      const t1 = new Tensor("int64", [1n, 2n, 3n], [3]);
      const t2 = t1.repeat(2);
      const target = new Tensor("int64", [1n, 2n, 3n, 1n, 2n, 3n], [6]);
      expect(t2).toEqual(target);
    });

    it("should throw error when repeats has fewer dimensions than tensor", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4, 5, 6], [2, 3]);
      expect(() => t1.repeat(2)).toThrow();
    });

    it("should optimize when all repeats are ones (same dims)", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4, 5, 6], [2, 3]);
      const t2 = t1.repeat(1, 1);
      const target = new Tensor("float32", [1, 2, 3, 4, 5, 6], [2, 3]);
      expect(t2).toEqual(target);
      // Verify it's a copy, not the same reference
      expect(t2.data).not.toBe(t1.data);
    });

    it("should optimize when all repeats are ones (expanded dims)", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4], [2, 2]);
      const t2 = t1.repeat(1, 1, 1);
      const target = new Tensor("float32", [1, 2, 3, 4], [1, 2, 2]);
      expect(t2).toEqual(target);
    });
  });

  describe("tile", () => {
    it("should tile a 1D tensor", () => {
      const t1 = new Tensor("float32", [1, 2, 3], [3]);
      const t2 = t1.tile(2);
      const target = new Tensor("float32", [1, 2, 3, 1, 2, 3], [6]);
      expect(t2).toEqual(target);
    });

    it("should tile a 2D tensor along both dimensions", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4], [2, 2]);
      const t2 = t1.tile(2, 3);
      const target = new Tensor("float32", [1, 2, 1, 2, 1, 2, 3, 4, 3, 4, 3, 4, 1, 2, 1, 2, 1, 2, 3, 4, 3, 4, 3, 4], [4, 6]);
      expect(t2).toEqual(target);
    });

    it("should tile with fewer repeats than tensor dims (prepend 1s to repeats)", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4, 5, 6], [2, 3]);
      // Only tile along the last dimension
      const t2 = t1.tile(2);
      const target = new Tensor("float32", [1, 2, 3, 1, 2, 3, 4, 5, 6, 4, 5, 6], [2, 6]);
      expect(t2).toEqual(target);
    });

    it("should tile with more repeats than tensor dims (prepend 1s to dims)", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4], [2, 2]);
      const t2 = t1.tile(2, 1, 1);
      const target = new Tensor("float32", [1, 2, 3, 4, 1, 2, 3, 4], [2, 2, 2]);
      expect(t2).toEqual(target);
    });

    it("should tile with ones (no actual tiling)", () => {
      const t1 = new Tensor("float32", [1, 2, 3, 4, 5, 6], [2, 3]);
      const t2 = t1.tile(1, 1);
      const target = new Tensor("float32", [1, 2, 3, 4, 5, 6], [2, 3]);
      expect(t2).toEqual(target);
    });

    it("should handle int64 tensor type", () => {
      const t1 = new Tensor("int64", [1n, 2n, 3n], [3]);
      const t2 = t1.tile(2);
      const target = new Tensor("int64", [1n, 2n, 3n, 1n, 2n, 3n], [6]);
      expect(t2).toEqual(target);
    });
  });
});
