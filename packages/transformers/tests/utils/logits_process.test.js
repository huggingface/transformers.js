import {
  // Pipelines
  pipeline,
  TextGenerationPipeline,

  // Logits processors and warpers
  LogitsProcessor,
  LogitsProcessorList,
  TopKLogitsWarper,
  TopPLogitsWarper,
  Tensor,
  random,
} from "../../src/transformers.js";
import { LogitsSampler } from "../../src/generation/logits_sampler.js";

import { init } from "../init.js";
init();

const MAX_MODEL_LOAD_TIME = 10_000; // 10 seconds
const MAX_TEST_EXECUTION_TIME = 10_000; // 10 seconds
const MAX_MODEL_DISPOSE_TIME = 1_000; // 1 second

const DEFAULT_MODEL_OPTIONS = {
  dtype: "fp32",
};

describe("Logits Processors", () => {
  describe("text-generation", () => {
    const model_id = "hf-internal-testing/tiny-random-LlamaForCausalLM";

    /** @type {TextGenerationPipeline} */
    let pipe;
    beforeAll(async () => {
      pipe = await pipeline("text-generation", model_id, {
        // TODO move to config
        ...DEFAULT_MODEL_OPTIONS,
      });
    }, MAX_MODEL_LOAD_TIME);

    describe("bad_word_ids", () => {
      it(
        "basic",
        async () => {
          const text_input = "hello";

          const generated_text_target = "\uff0d Giuseppeitte natoud";
          const text_target = [{ generated_text: text_input + generated_text_target }];

          const output = await pipe(text_input, {
            max_new_tokens: 5,
            bad_words_ids: [
              // default: [1n, 22172n, 18547n, 8143n, 22202n, 9456n, 17213n]
              [18547],

              // block #1: [1n, 22172n, 31583n, 18824n, 16621n, 8136n, 16012n]
              [18824, 16621],
            ],
          });
          expect(output).toEqual(text_target);
        },
        MAX_TEST_EXECUTION_TIME,
      );

      it(
        "many bad words",
        async () => {
          const text_input = "hello";

          const generated_text_target = "erdingsdelete войsequ族";
          const text_target = [{ generated_text: text_input + generated_text_target }];

          // Construct long list of bad words
          const bad_words_ids = [];
          // default: [1n, 22172n, 18547n, 8143n, 22202n, 9456n, 17213n]
          for (let i = 0; i < 100000; ++i) {
            bad_words_ids.push([i * 2]); // block all even numbers
          }
          // block #1: [1n, 22172n, 18547n, 8143n, 30327n, 624n, 2806n, 2004n]
          bad_words_ids.push([8143, 30327]);

          // block #2: [1n, 22172n, 18547n, 8143n, 29485n, 3799n, 29331n]
          bad_words_ids.push([18547, 8143, 29485]);

          // block #3: [1n, 22172n, 18547n, 8143n, 7587n, 6831n, 30999n]
          const output = await pipe(text_input, { max_new_tokens: 5, bad_words_ids });
          expect(output).toEqual(text_target);
        },
        MAX_TEST_EXECUTION_TIME,
      );

      it(
        "different lengths",
        async () => {
          const text_input = "this is a test";

          const generated_text_target = "кт México constructed lake års";
          const text_target = [{ generated_text: text_input + generated_text_target }];

          const output = await pipe(text_input, {
            max_new_tokens: 5,
            bad_words_ids: [
              // default: [1n, 445n, 338n, 263n, 1243n, 3931n, 14756n, 7811n, 21645n, 31252n]
              [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3931], // should never trigger (longer than input sequence)

              // block #1: [1n, 445n, 338n, 263n, 1243n, 3931n, 14756n, 7811n, 21645n, 31252n]
              [3931, 14756, 7811],

              // result: [1n, 445n, 338n, 263n, 1243n, 3931n, 14756n, 13319n, 19437n, 21948n]
            ],
          });
          expect(output).toEqual(text_target);
        },
        MAX_TEST_EXECUTION_TIME,
      );
    });

    describe("top_p", () => {
      it(
        "a very small top_p is the same as greedy search",
        async () => {
          const text_input = "hello";
          const greedy = await pipe(text_input, { max_new_tokens: 2 });

          // Only the most likely token is left to sample from. `top_k: 0` disables top-k.
          const output = await pipe(text_input, { max_new_tokens: 2, do_sample: true, top_k: 0, top_p: 1e-6 });
          expect(output).toEqual(greedy);
        },
        MAX_TEST_EXECUTION_TIME,
      );
    });

    describe("sampling with top_k and top_p", () => {
      // The tests whose result depends on the random draw set the scores of every step with a logits
      // processor, so the sampled tokens for a given seed do not depend on the model. Only a few tokens
      // are generated, to keep these tests fast.

      // Replaces the scores of every step by the given probabilities (token id -> probability).
      class FixedScores extends LogitsProcessor {
        constructor(probs) {
          super();
          this.probs = probs;
        }
        _call(input_ids, logits) {
          logits.data.fill(-Infinity);
          for (const [token_id, prob] of Object.entries(this.probs)) {
            logits.data[token_id] = Math.log(prob);
          }
          return logits;
        }
      }

      /** Samples `max_new_tokens` tokens (seed 0) with the given processor, and returns them. */
      const sample = async (processor, options, max_new_tokens) => {
        const logits_processor = new LogitsProcessorList();
        logits_processor.push(processor);

        random.seed(0);
        const input_ids = new Tensor("int64", [1n, 22172n], [1, 2]);
        const output = await pipe.model.generate({
          input_ids,
          max_new_tokens,
          do_sample: true,
          logits_processor,
          ...options,
        });
        return Array.from(output.data.slice(input_ids.dims[1]), Number);
      };

      /** The tokens that are sampled (seed 0) from the given candidates, in the order of the sampler. */
      const expected_samples = (token_ids, weights, length) => {
        random.seed(0);
        return Array.from({ length }, () => random.choices(token_ids, weights));
      };

      it(
        "keeps the tokens tied at the top-k cutoff when top_p is set",
        async () => {
          // top-k keeps all four tokens (three are tied for second place), and top-p needs all of them.
          const processor = new FixedScores({ 10: 0.4, 11: 0.2, 12: 0.2, 13: 0.2 });
          const expected = expected_samples([10, 11, 12, 13], [0.4, 0.2, 0.2, 0.2], 2);
          expect(expected).toEqual([13, 12]);
          expect(await sample(processor, { top_k: 2, top_p: 0.99 }, 2)).toEqual(expected);
        },
        MAX_TEST_EXECUTION_TIME,
      );

      it(
        "custom logits processors run before the cutoff",
        async () => {
          // Raises the score of one token, which is not among the most likely tokens of the model.
          class Boost extends LogitsProcessor {
            _call(input_ids, logits) {
              logits.data[77] += 1000;
              return logits;
            }
          }
          for (const options of [{ top_k: 1 }, { top_k: 1, top_p: 0.9 }]) {
            expect(await sample(new Boost(), options, 1)).toEqual([77]);
          }
        },
        MAX_TEST_EXECUTION_TIME,
      );

      it(
        "sampling without top_p gives the same tokens as before",
        async () => {
          // Generated on `main`, before `top_p` was applied.
          const processor = new FixedScores({ 3: 0.05, 5: 0.4, 7: 0.1, 9: 0.25, 11: 0.2 });
          expect(await sample(processor, { top_k: 3, top_p: 1 }, 3)).toEqual([11, 9, 5]);
        },
        MAX_TEST_EXECUTION_TIME,
      );

      it(
        "throws if the logits processors leave no token to sample from",
        async () => {
          class MaskAll extends LogitsProcessor {
            _call(input_ids, logits) {
              logits.data.fill(-Infinity);
              return logits;
            }
          }
          for (const options of [{ top_k: 50 }, { top_k: 50, top_p: 0.9 }]) {
            await expect(sample(new MaskAll(), options, 1)).rejects.toThrow("No eligible scores remain");
          }
        },
        MAX_TEST_EXECUTION_TIME,
      );
    });

    afterAll(async () => {
      await pipe?.dispose();
    }, MAX_MODEL_DISPOSE_TIME);
  });

  describe("sampler", () => {
    // The sampler is called directly, with the scores of a vocabulary of 16 tokens.
    const VOCAB_SIZE = 16;
    const make_scores = (probs) => {
      const data = new Float32Array(VOCAB_SIZE).fill(-Infinity);
      for (const [token_id, prob] of Object.entries(probs)) {
        data[token_id] = Math.log(prob);
      }
      return new Tensor("float32", data, [VOCAB_SIZE]);
    };

    /** Samples `length` tokens (seed 0) from the given scores. */
    const sample = async (scores, config, length = 20) => {
      const sampler = LogitsSampler.getSampler({ do_sample: true, num_beams: 1, ...config });
      random.seed(0);
      const tokens = [];
      for (let i = 0; i < length; ++i) {
        const [[token_id]] = await sampler(scores);
        tokens.push(Number(token_id));
      }
      return tokens;
    };

    /** The distinct tokens in 100 samples. */
    const sampled_set = async (probs, config) => {
      const tokens = await sample(make_scores(probs), config, 100);
      return [...new Set(tokens)].sort((a, b) => a - b);
    };

    it("samples from all tokens that are tied at the top-k cutoff", async () => {
      // top-k keeps all four tokens (three are tied for second place), and top-p needs all of them.
      const probs = { 10: 0.4, 11: 0.2, 12: 0.2, 13: 0.2 };
      expect(await sampled_set(probs, { top_k: 2, top_p: 0.99 })).toEqual([10, 11, 12, 13]);
    });

    it("keeps only as many tokens tied at the top-p cutoff as needed", async () => {
      const probs = { 10: 0.7, 11: 0.1, 12: 0.1, 13: 0.1 };
      expect(await sampled_set(probs, { top_k: 0, top_p: 0.75 })).toEqual([10, 11]);
    });

    it("keeps eight of ten equally likely tokens for top_p = 0.8", async () => {
      const probs = Object.fromEntries(Array.from({ length: 10 }, (_, i) => [i, 0.1]));
      expect(await sampled_set(probs, { top_k: 0, top_p: 0.8 })).toEqual([0, 1, 2, 3, 4, 5, 6, 7]);
    });

    it("applies top-p to the tokens that top-k keeps", async () => {
      const probs = { 10: 0.4, 11: 0.3, 12: 0.2, 13: 0.1 };

      // Over the whole vocabulary, three tokens are needed to reach 0.75.
      expect(await sampled_set(probs, { top_k: 0, top_p: 0.75 })).toEqual([10, 11, 12]);

      // top-k keeps 0.4, 0.3 and 0.2, which are renormalized to 4/9, 3/9 and 2/9. Two tokens reach 0.75.
      expect(await sampled_set(probs, { top_k: 3, top_p: 0.75 })).toEqual([10, 11]);
    });

    it("top-k alone samples from exactly top_k tokens", async () => {
      const probs = { 10: 0.4, 11: 0.3, 12: 0.2, 13: 0.1 };
      expect(await sampled_set(probs, { top_k: 2 })).toEqual([10, 11]);
    });

    it("sampling without top_p gives the same tokens as before", async () => {
      // Generated on `main`, before `top_p` was applied.
      const scores = make_scores({ 3: 0.05, 5: 0.4, 7: 0.1, 9: 0.25, 11: 0.2 });
      const top_k_3 = [11, 9, 5, 5, 9, 5, 11, 5, 9, 9, 11, 9, 5, 9, 9, 5, 11, 11, 11, 11];
      expect(await sample(scores, { top_k: 3, top_p: 1 })).toEqual(top_k_3);
      expect(await sample(scores, { top_k: 3 })).toEqual(top_k_3);

      const top_k_0 = [11, 11, 9, 5, 9, 9, 11, 5, 9, 9, 7, 9, 5, 11, 9, 5, 7, 3, 11, 7];
      expect(await sample(scores, { top_k: 0, top_p: 1 })).toEqual(top_k_0);
      expect(await sample(scores, { top_k: 0 })).toEqual(top_k_0);
    });

    it("does not keep a second token for beam sampling", async () => {
      const sampler = LogitsSampler.getSampler({ do_sample: true, num_beams: 2, top_k: 0, top_p: 1e-6 });
      const samples = await sampler(make_scores({ 10: 0.4, 11: 0.3, 12: 0.2, 13: 0.1 }));
      // A log probability of 0 shows that token 10 was the only candidate.
      expect(samples).toEqual([
        [10n, 0],
        [10n, 0],
      ]);
    });

    it("throws if there is no score to sample from", async () => {
      for (const config of [{ top_k: 50 }, { top_k: 50, top_p: 0.9 }, { top_k: 0, top_p: 0.9 }]) {
        for (const value of [-Infinity, NaN]) {
          const scores = new Tensor("float32", new Float32Array(VOCAB_SIZE).fill(value), [VOCAB_SIZE]);
          await expect(sample(scores, config, 1)).rejects.toThrow("No eligible scores remain");
        }
      }
    });

    it("throws for a NaN or +Infinity score when top_p is set", async () => {
      for (const config of [{ top_p: 0.9 }, { top_k: 2, top_p: 0.9 }]) {
        for (const value of [NaN, Infinity]) {
          const scores = make_scores({ 10: 0.6, 11: 0.4 });
          scores.data[12] = value;
          await expect(sample(scores, { top_k: 0, ...config }, 1)).rejects.toThrow(`one is ${value}`);
        }
      }
    });
  });

  describe("warpers", () => {
    // Two sequences with the probabilities of four tokens each
    const PROBS = [
      [0.1, 0.4, 0.2, 0.3],
      [0.7, 0.15, 0.1, 0.05],
    ];
    const INPUT_IDS = [[0n], [0n]];
    const make_logits = () => new Tensor("float32", PROBS.flat().map(Math.log), [2, 4]);

    /** Applies the warper and returns which tokens are kept. */
    const kept = (warper, logits = make_logits()) => {
      const output = warper(INPUT_IDS, logits);
      const original = make_logits().data;
      return [0, 1].map((i) =>
        Array.from(output.data.subarray(4 * i, 4 * (i + 1)), (x, j) => {
          if (x !== -Infinity) expect(x).toEqual(original[4 * i + j]); // kept scores are not modified
          return x !== -Infinity;
        }),
      );
    };

    describe("TopPLogitsWarper", () => {
      // Expected values are from `TopPLogitsWarper` in the Python library.
      it("keeps the most likely tokens whose probabilities add up to top_p", () => {
        expect(kept(new TopPLogitsWarper(0.5))).toEqual([
          [false, true, false, true],
          [true, false, false, false],
        ]);
        expect(kept(new TopPLogitsWarper(0.75))).toEqual([
          [false, true, true, true],
          [true, true, false, false],
        ]);
      });

      it("keeps a single token for a very small top_p", () => {
        expect(kept(new TopPLogitsWarper(1e-6))).toEqual([
          [false, true, false, false],
          [true, false, false, false],
        ]);
      });

      it("supports min_tokens_to_keep", () => {
        expect(kept(new TopPLogitsWarper(1e-6, { min_tokens_to_keep: 2 }))).toEqual([
          [false, true, false, true],
          [true, true, false, false],
        ]);
      });

      it("supports filter_value", () => {
        const output = new TopPLogitsWarper(0.5, { filter_value: -100 })(INPUT_IDS, make_logits());
        expect(Array.from(output.data.subarray(0, 4), (x) => x === -100)).toEqual([true, false, true, false]);
      });

      it("keeps only as many tokens with the same score as needed", () => {
        // One of the three tied tokens is needed to reach 0.75. The one with the lowest token id is kept.
        const logits = new Tensor("float32", [0.1, 0.7, 0.1, 0.1].map(Math.log), [1, 4]);
        const output = new TopPLogitsWarper(0.75)([[0n]], logits);
        expect(Array.from(output.data, (x) => x !== -Infinity)).toEqual([true, true, false, false]);

        // Two of them are needed to reach 0.85.
        const logits2 = new Tensor("float32", [0.1, 0.7, 0.1, 0.1].map(Math.log), [1, 4]);
        const output2 = new TopPLogitsWarper(0.85)([[0n]], logits2);
        expect(Array.from(output2.data, (x) => x !== -Infinity)).toEqual([true, true, true, false]);
      });

      it("keeps eight of ten equal scores for top_p = 0.8", () => {
        // Adding up 0.1 eight times gives less than 0.8 in floating point.
        for (const [length, top_p, expected] of [
          [10, 0.8, 8],
          [10, 0.3, 3],
          [25, 0.28, 7],
          [6, 5 / 6, 5],
        ]) {
          const logits = new Tensor("float32", new Float32Array(length).fill(1.5), [1, length]);
          const output = new TopPLogitsWarper(top_p)([[0n]], logits);
          expect(Array.from(output.data, (x) => x !== -Infinity)).toEqual(Array.from({ length }, (_, i) => i < expected));
        }
      });

      it("filters in place and returns the input tensor", () => {
        const logits = make_logits();
        const output = new TopPLogitsWarper(0.5)(INPUT_IDS, logits);
        expect(output).toBe(logits);
        expect(Array.from(logits.data.subarray(0, 4), (x) => x !== -Infinity)).toEqual([false, true, false, true]);
      });

      it("does nothing for top_p = 1", () => {
        // The last token has a probability of about 4e-18, so the others already add up to 1 in floating point.
        const scores = [0, -1, -40, -Infinity];
        const output = new TopPLogitsWarper(1)([[0n]], new Tensor("float32", scores, [1, 4]));
        expect(Array.from(output.data)).toEqual(scores);

        // Just below 1, the tail is removed.
        const output2 = new TopPLogitsWarper(1 - 1e-9)([[0n]], new Tensor("float32", scores, [1, 4]));
        expect(Array.from(output2.data)).toEqual([0, -1, -Infinity, -Infinity]);
      });

      it("leaves scores that are already -Infinity masked, also with a finite filter_value", () => {
        const logits = make_logits();
        logits.data[1] = -Infinity; // the remaining probabilities are 1/6, 2/6 and 3/6
        const [, , c, d] = make_logits().data;
        const output = new TopPLogitsWarper(0.6, { filter_value: -100 })(INPUT_IDS, logits);
        expect(Array.from(output.data.subarray(0, 4))).toEqual([-100, -Infinity, c, d]);
      });

      it("ignores tokens that are already filtered", () => {
        const logits = make_logits();
        logits.data[1] = -Infinity; // the remaining probabilities are 1/6, 2/6 and 3/6
        expect(kept(new TopPLogitsWarper(0.6), logits)[0]).toEqual([false, false, true, true]);
      });

      it("does not depend on the order of many small probabilities", () => {
        // Each of the small tokens has a probability of about 4e-17, too small to change a sum of 2 when added
        // to it, but together they make the first large token fall just short of 0.5, so both are needed.
        const small = new Array(32766).fill(-37);
        for (const scores of [
          [0, 0, ...small],
          [...small, 0, 0],
        ]) {
          const output = new TopPLogitsWarper(0.5)([[0n]], new Tensor("float32", scores, [1, scores.length]));
          // Only the two large tokens are kept.
          expect(Array.from(output.data).filter((x) => x !== -Infinity)).toEqual([0, 0]);
        }
      });

      it("adds up many small probabilities after a large one", () => {
        // `top_p` leaves out half of the total probability of the small tokens, so half of them are needed.
        // Without compensation, they would not change the running sum, and all of them would be kept.
        const small = new Array(32766).fill(-37);
        const top_p = 1 - (small.length * Math.exp(-37)) / 4;
        for (const scores of [
          [0, 0, ...small],
          [...small, 0, 0],
        ]) {
          const output = new TopPLogitsWarper(top_p)([[0n]], new Tensor("float32", scores, [1, scores.length]));
          const num_kept = Array.from(output.data).filter((x) => x !== -Infinity).length;
          // A few tokens more or less are possible, since `top_p` itself is rounded.
          expect(Math.abs(num_kept - (2 + small.length / 2))).toBeLessThan(10);
        }
      });
    });

    describe("invalid scores", () => {
      it("throws for NaN and +Infinity scores", () => {
        for (const warper of [new TopPLogitsWarper(0.9), new TopKLogitsWarper(1)]) {
          for (const value of [NaN, Infinity]) {
            const logits = new Tensor("float32", [0, value, 1], [1, 3]);
            expect(() => warper([[0n]], logits)).toThrow(`Scores must be finite or \`-Infinity\`, but one is ${value}.`);
          }
        }
      });
    });

    describe("TopKLogitsWarper", () => {
      it("keeps the top_k most likely tokens", () => {
        expect(kept(new TopKLogitsWarper(2))[0]).toEqual([false, true, false, true]);
        expect(kept(new TopKLogitsWarper(1))[0]).toEqual([false, true, false, false]);
      });

      it("keeps tokens with the same score as the last one", () => {
        const logits = new Tensor("float32", [0.7, 0.1, 0.1, 0.1].map(Math.log), [1, 4]);
        const output = new TopKLogitsWarper(2)([[0n]], logits);
        expect(Array.from(output.data, (x) => x !== -Infinity)).toEqual([true, true, true, true]);
      });

      it("does nothing if top_k is not smaller than the vocabulary", () => {
        for (const top_k of [4, 10]) {
          const output = new TopKLogitsWarper(top_k, { filter_value: -100 })(INPUT_IDS, make_logits());
          expect(Array.from(output.data)).toEqual(Array.from(make_logits().data));
        }
      });

      it("leaves scores that are already -Infinity masked, also with a finite filter_value", () => {
        const [a, , c, d] = make_logits().data;

        const logits = make_logits();
        logits.data[1] = -Infinity;
        const output = new TopKLogitsWarper(2, { filter_value: -100 })(INPUT_IDS, logits);
        expect(Array.from(output.data.subarray(0, 4))).toEqual([-100, -Infinity, c, d]);

        // Fewer tokens are left than top_k: nothing changes.
        const logits2 = make_logits();
        logits2.data[1] = logits2.data[2] = -Infinity;
        const output2 = new TopKLogitsWarper(3, { filter_value: -100 })(INPUT_IDS, logits2);
        expect(Array.from(output2.data.subarray(0, 4))).toEqual([a, -Infinity, -Infinity, d]);
      });

      it("filters in place and returns the input tensor", () => {
        const logits = make_logits();
        const output = new TopKLogitsWarper(2)(INPUT_IDS, logits);
        expect(output).toBe(logits);
        expect(Array.from(logits.data.subarray(0, 4), (x) => x !== -Infinity)).toEqual([false, true, false, true]);
      });

      it("validates top_k", () => {
        for (const top_k of [0, -1, 1.5]) {
          expect(() => new TopKLogitsWarper(top_k)).toThrow("`top_k` must be a positive integer");
        }
      });

      it("validates min_tokens_to_keep", () => {
        for (const min_tokens_to_keep of [0, 1.5, -1]) {
          expect(() => new TopKLogitsWarper(2, { min_tokens_to_keep })).toThrow("`min_tokens_to_keep` must be a positive integer");
          expect(() => new TopPLogitsWarper(0.5, { min_tokens_to_keep })).toThrow("`min_tokens_to_keep` must be a positive integer");
        }
        // At least `min_tokens_to_keep` tokens are kept.
        expect(kept(new TopKLogitsWarper(1, { min_tokens_to_keep: 2 }))[0]).toEqual([false, true, false, true]);
      });

      it("can be combined with top_p", () => {
        // top-k keeps the probabilities 0.4, 0.3 and 0.2, which are renormalized to 4/9, 3/9 and 2/9
        const logits = new TopKLogitsWarper(3)(INPUT_IDS, make_logits());
        expect(kept(new TopPLogitsWarper(0.7), logits)[0]).toEqual([false, true, false, true]);
      });
    });
  });
});
