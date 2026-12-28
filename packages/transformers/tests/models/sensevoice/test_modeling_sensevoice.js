import { AutomaticSpeechRecognitionPipeline, Tensor } from "../../../src/transformers.js";

import { MAX_TEST_EXECUTION_TIME } from "../../init.js";

export default () => {
  describe("SenseVoice automatic-speech-recognition pipeline", () => {
    // Mocked model / processor / tokenizer, so that the test does not depend on a hosted model.
    const lid_dict = { auto: 0, zh: 3, en: 4, yue: 7, ja: 11, ko: 12, nospeech: 13 };
    const vocab_size = 8;
    const seen_language_ids = [];

    // Per-frame argmax: blank, 5, 5, blank, 5, 6, 6 -> CTC collapse -> [5, 5, 6]
    const frame_ids = [0, 5, 5, 0, 5, 6, 6];
    const logits = new Float32Array(frame_ids.length * vocab_size);
    frame_ids.forEach((id, t) => (logits[t * vocab_size + id] = 1));

    const model = async ({ language }) => {
      seen_language_ids.push(language ? Number(language.data[0]) : null);
      return { logits: new Tensor("float32", logits, [1, frame_ids.length, vocab_size]) };
    };
    model.config = { model_type: "sensevoice", lid_dict, blank_id: 0 };

    const processor = async () => ({});
    processor.feature_extractor = { config: { sampling_rate: 16000 } };
    const tokenizer = { decode: (ids) => ` ${ids.join(",")} ` };

    const pipe = new AutomaticSpeechRecognitionPipeline({ task: "automatic-speech-recognition", model, processor, tokenizer });
    const audio = new Float32Array(16000);

    it(
      "CTC greedy decoding",
      async () => {
        expect(await pipe(audio)).toEqual({ text: "5,5,6" });
        expect(await pipe([audio, audio])).toEqual([{ text: "5,5,6" }, { text: "5,5,6" }]);
      },
      MAX_TEST_EXECUTION_TIME,
    );

    it(
      "language hints",
      async () => {
        const cases = [
          ["yue", 7],
          ["<|yue|>", 7],
          ["Cantonese", 7],
          ["cantonese", 7],
          ["zh", 3],
          ["chinese", 3],
          ["English", 4],
          ["japanese", 11],
          ["korean", 12],
          ["auto", 0],
        ];
        for (const [language, id] of cases) {
          seen_language_ids.length = 0;
          await pipe(audio, { language });
          expect([language, seen_language_ids]).toEqual([language, [id]]);
        }

        seen_language_ids.length = 0;
        await pipe(audio);
        expect(seen_language_ids).toEqual([null]); // model falls back to `config.default_language`

        for (const language of ["french", "fr", "klingon"]) {
          await expect(pipe(audio, { language })).rejects.toThrow("Unsupported language");
        }
      },
      MAX_TEST_EXECUTION_TIME,
    );
  });
};
