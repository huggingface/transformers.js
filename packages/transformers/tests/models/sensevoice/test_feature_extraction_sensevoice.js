import { SenseVoiceFeatureExtractor } from "../../../src/transformers.js";

import { MAX_TEST_EXECUTION_TIME } from "../../init.js";

export default () => {
  describe("SenseVoiceFeatureExtractor", () => {
    // Synthetic CMVN statistics, so that the test does not depend on a hosted `am.mvn`.
    const channels = Array.from({ length: 560 }, (_, c) => c);
    const config = {
      feature_extractor_type: "SenseVoiceFeatureExtractor",
      sampling_rate: 16000,
      num_mel_bins: 80,
      feature_size: 560,
      window_type: "hamming",
      frame_length: 25,
      frame_shift: 10,
      lfr_m: 7,
      lfr_n: 6,
      cmvn_shift: channels.map((c) => -(c % 80) / 10 - 8),
      cmvn_scale: channels.map((c) => 0.25 + (c % 7) / 20),
      padding_value: 0.0,
      return_attention_mask: true,
    };

    // Deterministic chirp + tone, in [-0.6, 0.6].
    const signal = (n) => Float32Array.from({ length: n }, (_, i) => 0.5 * Math.sin(2 * Math.PI * (200 + (1000 * i) / n) * (i / 16000)) + 0.1 * Math.sin(2 * Math.PI * 3000 * (i / 16000)));

    const feature_extractor = new SenseVoiceFeatureExtractor(config);

    // Reference values: `torchaudio.compliance.kaldi.fbank` (FunASR `WavFrontend` settings, dither=0)
    // followed by FunASR's `apply_lfr` and `apply_cmvn`.
    it(
      "default",
      async () => {
        const { input_features, attention_mask } = await feature_extractor(signal(32123));
        expect(input_features.dims).toEqual([1, 34, 560]);
        expect(attention_mask.dims).toEqual([1, 34]);
        expect(Number(attention_mask.data.reduce((a, b) => a + b, 0n))).toEqual(34);

        expect(input_features.mean().item()).toBeCloseTo(1.465118, 3);
        expect(input_features.data[0]).toBeCloseTo(1.92817, 3);
        expect(input_features.data[1]).toBeCloseTo(1.30042, 3);
        expect(input_features.data[79]).toBeCloseTo(-1.0066, 3);
        expect(input_features.data[80]).toBeCloseTo(3.08507, 3);
        expect(input_features.data[559]).toBeCloseTo(-2.39584, 3);
        expect(input_features.data[560]).toBeCloseTo(1.20674, 3);
        expect(input_features.data[1000]).toBeCloseTo(0.67085, 3);
        expect(input_features.data.at(-1)).toBeCloseTo(-1.17369, 3);
      },
      MAX_TEST_EXECUTION_TIME,
    );

    it(
      "one second (98 fbank frames)",
      async () => {
        const { input_features } = await feature_extractor(signal(16000));
        expect(input_features.dims).toEqual([1, 17, 560]);
        expect(input_features.mean().item()).toBeCloseTo(1.476655, 3);
        expect(input_features.data[0]).toBeCloseTo(1.84578, 3);
        expect(input_features.data[559]).toBeCloseTo(-1.39304, 3);
        expect(input_features.data[1000]).toBeCloseTo(1.00844, 3);
        expect(input_features.data.at(-1)).toBeCloseTo(-0.19501, 3);
      },
      MAX_TEST_EXECUTION_TIME,
    );

    it(
      "fbank frame count at the lfr_n boundary",
      async () => {
        // 96 fbank frames (divisible by lfr_n = 6) -> 16 LFR frames; one more frame -> 17.
        expect((await feature_extractor(signal(15759))).input_features.dims).toEqual([1, 16, 560]);
        expect((await feature_extractor(signal(15760))).input_features.dims).toEqual([1, 17, 560]);
      },
      MAX_TEST_EXECUTION_TIME,
    );

    it(
      "audio shorter than one window",
      async () => {
        expect((await feature_extractor(signal(400))).input_features.dims).toEqual([1, 1, 560]);
        for (const n of [399, 160, 1]) {
          await expect(feature_extractor(signal(n))).rejects.toThrow("Audio is too short");
        }
      },
      MAX_TEST_EXECUTION_TIME,
    );

    it(
      "short audio (single LFR frame)",
      async () => {
        const { input_features } = await feature_extractor(signal(1000));
        expect(input_features.dims).toEqual([1, 1, 560]);
        expect(input_features.mean().item()).toBeCloseTo(1.918911, 3);
        expect(input_features.data[0]).toBeCloseTo(1.49065, 3);
        expect(input_features.data[80]).toBeCloseTo(2.38505, 3);
        expect(input_features.data[559]).toBeCloseTo(-2.73864, 3);
      },
      MAX_TEST_EXECUTION_TIME,
    );
  });
};
