import { Tensor } from "../../src/transformers.js";
import { LogitsSampler } from "../../src/generation/logits_sampler.js";

import { init } from "../init.js";
init();

/**
 * Returns all tokens the sampler can choose from, with their probabilities (most likely first).
 * Instead of drawing at random, every candidate is selected once.
 */
const get_candidates = async (scores, config) => {
  const generation_config = { do_sample: true, num_beams: 1, ...config };
  const sampler = LogitsSampler.getSampler(generation_config);
  const logits = new Tensor("float32", Float32Array.from(scores), [scores.length]);

  let count;
  sampler.randomSelect = (probabilities) => {
    count = probabilities.length;
    return 0;
  };
  await sampler(logits);

  let index = 0;
  sampler.randomSelect = () => index++;
  generation_config.num_beams = count;
  const samples = await sampler(logits);
  return samples
    .map(([id, score]) => ({ id: Number(id), probability: Math.exp(score) }))
    .filter(({ probability }) => probability > 0)
    .sort((a, b) => b.probability - a.probability);
};

describe("Multinomial sampler", () => {
  const PROBS = [0.05, 0.3, 0.02, 0.2, 0.1, 0.25, 0.08];

  // Expected tokens are from `TopKLogitsWarper` and `TopPLogitsWarper` in the Python library.
  it.each([
    // top_k, top_p, expected
    [0, 1e-6, [1]],
    [0, 0.4, [1, 5]],
    [0, 0.7, [1, 5, 3]],
    [0, 0.9, [1, 5, 3, 4, 6]],
    [0, 1, [1, 5, 3, 4, 6, 0, 2]],
    [null, null, [1, 5, 3, 4, 6, 0, 2]],

    [1, 0.9, [1]],
    [1, 1, [1]],

    // top_p applies to the tokens that top_k keeps, after renormalizing their probabilities
    [3, 1e-6, [1]],
    [3, 0.4, [1]],
    [3, 0.7, [1, 5]],
    [3, 0.9, [1, 5, 3]],
    [3, 1, [1, 5, 3]],
    [5, 0.4, [1, 5]],
    [5, 0.9, [1, 5, 3, 4]],
    [5, 1, [1, 5, 3, 4, 6]],

    // top_k is larger than the vocabulary
    [100, 0.7, [1, 5, 3]],
    [100, 1, [1, 5, 3, 4, 6, 0, 2]],
  ])("top_k=%p, top_p=%p", async (top_k, top_p, expected) => {
    const candidates = await get_candidates(PROBS.map(Math.log), { top_k, top_p });
    expect(candidates.map((x) => x.id)).toEqual(expected);

    // The probabilities of the candidates are renormalized
    const total = expected.reduce((sum, id) => sum + PROBS[id], 0);
    candidates.forEach(({ id, probability }) => expect(probability).toBeCloseTo(PROBS[id] / total, 5));
  });

  it("ignores masked tokens", async () => {
    const scores = PROBS.map(Math.log);
    scores[1] = scores[5] = -Infinity; // The remaining probabilities add up to 0.45
    for (const [top_k, top_p, expected] of [
      [0, 1, [3, 4, 6, 0, 2]],
      [0, 0.6, [3, 4]],
      [3, 0.6, [3, 4]],
      [6, 1, [3, 4, 6, 0, 2]],
    ]) {
      const candidates = await get_candidates(scores, { top_k, top_p });
      expect(candidates.map((x) => x.id)).toEqual(expected);
    }
  });

  it("keeps only as many equally likely tokens as needed", async () => {
    const candidates = await get_candidates(new Array(10).fill(1.5), { top_k: 0, top_p: 0.8 });
    expect(candidates.map((x) => x.id)).toEqual([0, 1, 2, 3, 4, 5, 6, 7]);
  });

  it("supports top_p when many tokens are needed", async () => {
    // The probability of token `i` is proportional to `i + 1`.
    const vocab_size = 5000;
    const scores = Array.from({ length: vocab_size }, (_, i) => Math.log(i + 1));
    const total = (vocab_size * (vocab_size + 1)) / 2;

    // Chosen such that 100, 1000 and 4000 tokens are needed
    for (const count of [100, 1000, 4000]) {
      const rest = vocab_size - count;
      const top_p = 1 - (rest * (rest + 1)) / 2 / total - 0.5 / total;
      const candidates = await get_candidates(scores, { top_k: 0, top_p });
      expect(Math.abs(candidates.length - count)).toBeLessThanOrEqual(1); // float32 rounding
      expect(candidates[0].id).toEqual(vocab_size - 1);
      expect(candidates.at(-1).id).toEqual(vocab_size - candidates.length);
      expect(candidates.reduce((sum, x) => sum + x.probability, 0)).toBeCloseTo(1, 5);
    }
  });
});
