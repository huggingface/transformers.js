import { GraniteSpeech5FeatureExtractor } from "../../../src/transformers.js";

import { load_cached_audio } from "../../asset_cache.js";
import { MAX_TEST_EXECUTION_TIME } from "../../init.js";

export default () => {
  describe("GraniteSpeech5FeatureExtractor", () => {
    // Same values as `ibm-granite/granite-speech-5.0-470m-turboctc`
    const feature_extractor = new GraniteSpeech5FeatureExtractor({
      delta_win_length: 3,
      feature_size: 320,
      hop_length: 160,
      logmel_floor_db: 8.0,
      n_fft: 512,
      num_mel_bins: 80,
      sampling_rate: 16000,
      win_length: 400,
    });

    // Expected values were generated with the Python `GraniteSpeech5FeatureExtractor`
    it(
      "full audio",
      async () => {
        const audio = await load_cached_audio("mlk");
        const { input_features, attention_mask } = await feature_extractor(audio);

        expect(input_features.dims).toEqual([1, 650, 320]);
        expect(attention_mask.dims).toEqual([1, 650]);
        expect(attention_mask.data.every((x) => x === 1n)).toBe(true);

        const { data } = input_features;
        expect(input_features.mean().item()).toBeCloseTo(0.35465994, 4);
        expect(data[0]).toBeCloseTo(0.726300835609436, 4); // log-mel of first frame
        expect(data[80]).toBeCloseTo(-0.047955989837646484, 4); // delta of first frame
        expect(data[160]).toBeCloseTo(0.6303888559341431, 4); // log-mel of second frame
        expect(data[240]).toBeCloseTo(-0.09113186597824097, 4); // delta of second frame
        expect(data[104000]).toBeCloseTo(-0.13678216934204102, 4);
        expect(data[207999]).toBeCloseTo(0.025391101837158203, 4);
      },
      MAX_TEST_EXECUTION_TIME,
    );

    it(
      "pads an odd number of frames",
      async () => {
        const audio = await load_cached_audio("mlk");

        // 1121 samples = 7 frames, which is padded to 8 frames (4 pairs)
        const { input_features, attention_mask } = await feature_extractor(audio.slice(0, 1121));

        expect(input_features.dims).toEqual([1, 4, 320]);
        expect(attention_mask.tolist()).toEqual([[1n, 1n, 1n, 1n]]);

        const { data } = input_features;
        expect(input_features.mean().item()).toBeCloseTo(0.3199402, 4);
        expect(data[640]).toBeCloseTo(-0.15654683113098145, 4);
        expect(data[1000]).toBeCloseTo(0.794008731842041, 4);
        expect(data[1279]).toBeCloseTo(-0.0028511881828308105, 4);
      },
      MAX_TEST_EXECUTION_TIME,
    );
  });
};
