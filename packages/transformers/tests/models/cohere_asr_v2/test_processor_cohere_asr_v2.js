import { AutoProcessor, CohereAsrV2Processor, Tensor } from "../../../src/transformers.js";
import { MAX_PROCESSOR_LOAD_TIME } from "../../init.js";

export default () => {
  describe("CohereAsrV2Processor", () => {
    const model_id = "onnx-community/cohere-transcribe-2.0-nano-ONNX";
    const VOCAB_SIZE = 14965;
    const BLANK = VOCAB_SIZE - 1;

    /** @type {CohereAsrV2Processor} */
    let processor;
    beforeAll(async () => {
      processor = await AutoProcessor.from_pretrained(model_id);
    }, MAX_PROCESSOR_LOAD_TIME);

    /** Outputs of the alignment heads for the given label of each 80 ms frame, with word boundaries at the given 10 ms frames. */
    const alignment_logits = (frame_labels, { starts = [], ends = [], num_frames = 8 * frame_labels.length } = {}) => {
      const word_timestamp_logits = new Float32Array(frame_labels.length * VOCAB_SIZE).fill(-20);
      frame_labels.forEach((id, i) => (word_timestamp_logits[i * VOCAB_SIZE + id] = 0));
      const word_boundary_logits = new Float32Array(num_frames * 2);
      starts.forEach((i) => (word_boundary_logits[2 * i] = 10));
      ends.forEach((i) => (word_boundary_logits[2 * i + 1] = 10));
      return {
        word_timestamp_logits: new Tensor("float32", word_timestamp_logits, [1, frame_labels.length, VOCAB_SIZE]),
        word_boundary_logits: new Tensor("float32", word_boundary_logits, [1, num_frames, 2]),
      };
    };
    const labels = (word) => processor.alignment_tokenizer.encode(word, { add_special_tokens: false }).filter((id) => id !== BLANK);

    it("builds the decoder prompt", async () => {
      expect(processor.get_decoder_prompt_ids("en")).toEqual([13764, 7, 4, 5, 221, 62]);
      expect(processor.get_decoder_prompt_ids("ja", "clean")).toEqual([13764, 7, 4, 5, 222, 98]);
      expect(processor.get_decoder_prompt_ids()).toEqual([13764, 7, 4, 5, 221, 21]); // <|unklang|>
      expect(() => processor.get_decoder_prompt_ids("invalid")).toThrow(/language/);
      expect(() => processor.get_decoder_prompt_ids(null, "invalid")).toThrow(/transcript_mode/);

      const inputs = await processor(new Float32Array(2721), { language: "en" });
      expect(inputs.input_features.dims).toEqual([1, 17, 128]); // without padding
      expect(inputs.decoder_input_ids.tolist()).toEqual([[13764n, 7n, 4n, 5n, 221n, 62n]]);
    });

    it("joins chunks with or without spaces", () => {
      const { join_chunks } = CohereAsrV2Processor;
      expect(join_chunks(["one ", "", " two"], "en")).toBe("one two");
      expect(join_chunks(["漢字", "かな"], "ja")).toBe("漢字かな");
      expect(join_chunks(["漢字", "かな"])).toBe("漢字かな");
      expect(join_chunks(["one", "two"])).toBe("one two");
    });

    describe("align_word_timestamps", () => {
      it("times words, ignoring case and punctuation", () => {
        const logits = alignment_logits([BLANK, ...labels("strasse"), BLANK, ...labels("word"), BLANK]);
        const n = labels("strasse").length;
        const start = 0.08 * (n + 2);
        expect(processor.align_word_timestamps("Straße ... word.", logits, "de")).toEqual({
          chunks: [
            { text: "Straße", timestamp: [0.08, expect.closeTo(0.08 * (n + 1))] },
            { text: "word.", timestamp: [expect.closeTo(start), expect.closeTo(start + 0.08 * labels("word").length)] },
          ],
          alignment_error: null,
        });
        expect(processor.align_word_timestamps("...", logits)).toEqual({ chunks: [], alignment_error: null });
      });

      it.each([
        { reason: "a stronger late match", early: [-1, 1, -4, -4], late: [-2, -1, 4, 4], starts: [8, 160, 192], ends: [14, 193], expected: [1.6, 1.92] },
        { reason: "a stronger early match", early: [4, 4, -1, -2], late: [-4, -4, 1, -1], starts: [186], ends: [40, 192], expected: [0.08, 0.4] },
        { reason: "equal label support", early: [1, 1, -4, -4], late: [-1, -1, 4, 4], expected: [0.08, 1.92] },
        { reason: "equal scores", early: [4, -3, -1, -1], late: [-1, -3, 1, 2], expected: [0.08, 1.92] },
        { reason: "two partial matches above blank", early: [4, 4, -1, -1], late: [-1, 1, 5, 5], expected: [0.08, 1.92] },
        { reason: "a complete late match", early: [4, 4, -1, -1], late: [1, 1, 5, 5], expected: [1.6, 1.92] },
        { reason: "a stronger original start", early: [-1, 1, -4, -4], late: [-2, -1, 4, 4], starts: [9], expected: [0.09, 1.92] },
        { reason: "a stronger original end", early: [4, 4, -1, -2], late: [-4, -4, 1, -1], ends: [191], expected: [0.08, 1.91] },
      ])("times a word spanning a long gap with $reason", ({ early, late, starts, ends, expected }) => {
        // The first two labels align to the earlier speech and the last two to the later speech.
        // Peaks inside the gap can attract a neighbor if the corrected word is refined jointly with it.
        const [a] = labels("a");
        const logits = alignment_logits([a, ...new Array(23).fill(BLANK), a], { starts, ends });
        const data = logits.word_timestamp_logits.data;
        labels("هتدور").forEach((id, i) => {
          data[(1 + i) * VOCAB_SIZE + id] = early[i];
          data[(20 + i) * VOCAB_SIZE + id] = late[i];
        });
        expect(processor.align_word_timestamps("a هتدور a", logits, "ar")).toEqual({
          chunks: [
            { text: "a", timestamp: [0, 0.08] },
            { text: "هتدور", timestamp: expected },
            { text: "a", timestamp: [1.92, 2] },
          ],
          alignment_error: null,
        });
      });

      it("refines the times with the word boundary head", () => {
        const word = labels("word");
        const frames = [BLANK, BLANK, ...word, BLANK, BLANK];
        const { chunks } = processor.align_word_timestamps("word", alignment_logits(frames, { starts: [13], ends: [30] }), "en");
        expect(chunks).toEqual([{ text: "word", timestamp: [0.13, 0.3] }]);
      });

      it("times characters outside of the vocabulary", () => {
        const text = "野生児は捨てられた";
        // The tokenizer has no "捨", so it is three byte tokens which cannot be decoded separately.
        expect(processor.tokenizer.tokenize(text).slice(5, 8)).toEqual(["<0xE6>", "<0x8D>", "<0xA8>"]);

        const words = ["野", "生", "児", "は", "捨", "て", "ら", "れた"];
        const frames = words.flatMap((word) => [BLANK, ...labels(word)]);
        for (const language of ["ja", null]) {
          const { chunks, alignment_error } = processor.align_word_timestamps(text, alignment_logits(frames), language);
          expect(chunks.map(({ text }) => text)).toEqual(words);
          expect(chunks[4].timestamp).toEqual([0.72, 0.96]);
          expect(alignment_error).toBeNull();
        }
      });

      it("splits frames for fast speech, up to a limit", () => {
        const text = "a b a b";
        const count = labels("a").length * 2 + labels("b").length * 2;

        // Too fast to refine: keep the times of the CTC head
        const fast = processor.align_word_timestamps(text, alignment_logits(new Array(Math.ceil(count / 2)).fill(BLANK), { num_frames: 10 }), "en");
        expect(fast.chunks.map(({ text }) => text)).toEqual(["a", "b", "a", "b"]);
        expect(fast.chunks[0].timestamp).toEqual([0, 0.04]);
        expect(fast.chunks[3].timestamp[1]).toBe(0.1); // end of the audio
        expect(fast.alignment_error).toMatch(/too close together/);

        const too_fast = processor.align_word_timestamps(text, alignment_logits([BLANK]), "en");
        expect(too_fast.chunks).toEqual([]);
        expect(too_fast.alignment_error).toMatch(/too short/);
      });
    });
  });
};
