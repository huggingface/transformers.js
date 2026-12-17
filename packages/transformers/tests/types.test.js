import ts from "typescript";
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const TSCONFIG_PATH = resolve(__dirname, "..", "tsconfig.json");

function loadCompilerOptions() {
  const raw = ts.parseConfigFileTextToJson(TSCONFIG_PATH, readFileSync(TSCONFIG_PATH, "utf8"));
  if (raw.error) throw new Error(ts.flattenDiagnosticMessageText(raw.error.messageText, "\n"));
  const parsed = ts.parseJsonConfigFileContent(raw.config, ts.sys, dirname(TSCONFIG_PATH));
  return {
    ...parsed.options,
    // Tests don't emit.
    noEmit: true,
    declaration: false,
    declarationMap: false,
    emitDeclarationOnly: false,
    composite: false,
    outDir: undefined,
    rootDir: undefined,
    strict: true,
  };
}

const TS_OPTIONS = loadCompilerOptions();

function getDiagnostics(file) {
  const program = ts.createProgram([file], TS_OPTIONS);
  const absFile = resolve(file);
  return ts.getPreEmitDiagnostics(program).filter((d) => d.file && resolve(d.file.fileName) === absFile);
}

function formatDiagnostics(diagnostics) {
  const formatHost = {
    getCanonicalFileName: (path) => path,
    getCurrentDirectory: ts.sys.getCurrentDirectory,
    getNewLine: () => ts.sys.newLine,
  };
  return ts.formatDiagnosticsWithColorAndContext(diagnostics, formatHost);
}

/**
 * Compile an inline TypeScript source string and return diagnostics.
 * Uses a virtual file path under tests/types/ so relative imports resolve correctly.
 */
function getDiagnosticsFromSource(source) {
  const virtualPath = "tests/types/__virtual.ts";
  const defaultHost = ts.createCompilerHost(TS_OPTIONS);
  const host = {
    ...defaultHost,
    fileExists: (f) => f === virtualPath || defaultHost.fileExists(f),
    readFile: (f) => (f === virtualPath ? source : defaultHost.readFile(f)),
    getSourceFile: (f, lang) => (f === virtualPath ? ts.createSourceFile(f, source, lang, true) : defaultHost.getSourceFile(f, lang)),
  };
  const program = ts.createProgram([virtualPath], TS_OPTIONS, host);
  return [...ts.getPreEmitDiagnostics(program)].filter((d) => d.file && d.file.fileName === virtualPath);
}

describe("TypeScript compilation succeeds", () => {
  const DIR = "tests/types/";
  const FILES = ["pipelines.ts", "cache.ts", "tokenizers.ts", "model_registry.ts"];
  for (const file of FILES) {
    it(`compiles ${file} without errors`, () => {
      const diagnostics = getDiagnostics(`${DIR}${file}`);
      if (diagnostics.length > 0) {
        throw new Error(formatDiagnostics(diagnostics));
      }
    });
  }
});

describe("Strict consumer", () => {
  it("compiles declaration files with skipLibCheck: false", () => {
    const program = ts.createProgram([resolve(__dirname, "..", "types", "transformers.d.ts")], { ...TS_OPTIONS, skipLibCheck: false });
    const diagnostics = ts.getPreEmitDiagnostics(program);
    if (diagnostics.length > 0) {
      throw new Error(formatDiagnostics(diagnostics));
    }
  });
});

describe("TypeScript expected errors", () => {
  /**
   * Helper: generates inline source for a pipeline error test.
   * @param {string} task Pipeline task name
   * @param {string} callArgs Arguments to pass to the pipeline call (e.g., `'"hi", { top_k: "bad" }')`)
   */
  const src = (task, callArgs) => `
    import { pipeline } from "../../types/transformers.js";
    const p = await pipeline("${task}", "model-id");
    await p(${callArgs});
  `;

  /** @param {string} task @param {string} callArgs */
  const srcWithDynamicCache = (task, callArgs) => `
    import { DynamicCache, pipeline } from "../../types/transformers.js";
    const p = await pipeline("${task}", "model-id");
    await p(${callArgs});
  `;

  /**
   * Pipeline error test cases.
   *
   * Each pipeline task maps to an array of test cases. Each test case has:
   * - `name`: test description
   * - `code`: inline TypeScript source (use `src()` helper for convenience)
   * - `errors`: expected diagnostics (empty = should compile without errors)
   *
   * @type {Record<string, Array<{ name: string, code: string, errors: Array<{ code: number, underline: string, messageIncludes: string }> }>>}
   */
  const PIPELINE_CASES = {
    "text-generation": [
      {
        name: "past_key_values rejects string (chat input)",
        code: src("text-generation", `[{role:"user",content:"hi"}], { past_key_values: "bad" }`),
        errors: [{ code: 2322, underline: "past_key_values", messageIncludes: "DynamicCache" }],
      },
      {
        name: "past_key_values rejects string (string input)",
        code: src("text-generation", `"hi", { past_key_values: "bad" }`),
        errors: [{ code: 2322, underline: "past_key_values", messageIncludes: "DynamicCache" }],
      },
      {
        name: "past_key_values rejects number",
        code: src("text-generation", `"hi", { past_key_values: 42 }`),
        errors: [{ code: 2322, underline: "past_key_values", messageIncludes: "DynamicCache" }],
      },
      {
        name: "past_key_values rejects boolean",
        code: src("text-generation", `"hi", { past_key_values: true }`),
        errors: [{ code: 2322, underline: "past_key_values", messageIncludes: "DynamicCache" }],
      },
      {
        name: "past_key_values accepts DynamicCache",
        code: srcWithDynamicCache("text-generation", `"hi", { past_key_values: new DynamicCache() }`),
        errors: [],
      },
      {
        name: "past_key_values accepts null",
        code: src("text-generation", `"hi", { past_key_values: null }`),
        errors: [],
      },
    ],

    "text2text-generation": [
      {
        name: "past_key_values rejects string",
        code: src("text2text-generation", `"translate: hello", { past_key_values: "bad" }`),
        errors: [{ code: 2322, underline: "past_key_values", messageIncludes: "DynamicCache" }],
      },
      {
        name: "truncation rejects string",
        code: src("text2text-generation", `"translate: hello", { truncation: "bad" }`),
        errors: [{ code: 2322, underline: "truncation", messageIncludes: "boolean" }],
      },
      {
        name: "padding accepts 'max_length'",
        code: src("text2text-generation", `"translate: hello", { padding: "max_length", truncation: false }`),
        errors: [],
      },
    ],

    translation: [
      {
        name: "past_key_values rejects string",
        code: src("translation", `"Bonjour", { past_key_values: "bad" }`),
        errors: [{ code: 2322, underline: "past_key_values", messageIncludes: "DynamicCache" }],
      },
      {
        name: "truncation rejects string",
        code: src("translation", `"Bonjour", { truncation: "bad" }`),
        errors: [{ code: 2322, underline: "truncation", messageIncludes: "boolean" }],
      },
    ],

    summarization: [
      {
        name: "past_key_values rejects string",
        code: src("summarization", `"Long article text...", { past_key_values: "bad" }`),
        errors: [{ code: 2322, underline: "past_key_values", messageIncludes: "DynamicCache" }],
      },
      {
        name: "truncation rejects string",
        code: src("summarization", `"Long article text...", { truncation: "bad" }`),
        errors: [{ code: 2322, underline: "truncation", messageIncludes: "boolean" }],
      },
    ],

    "image-to-text": [
      {
        name: "past_key_values rejects string",
        code: src("image-to-text", `"http://img.png", { past_key_values: "bad" }`),
        errors: [{ code: 2322, underline: "past_key_values", messageIncludes: "DynamicCache" }],
      },
    ],

    "automatic-speech-recognition": [
      {
        name: "past_key_values rejects string",
        code: src("automatic-speech-recognition", `new Float32Array(16000), { past_key_values: "bad" }`),
        errors: [{ code: 2322, underline: "past_key_values", messageIncludes: "DynamicCache" }],
      },
    ],

    "document-question-answering": [
      {
        name: "past_key_values rejects string",
        code: src("document-question-answering", `"http://img.png", "What is this?", { past_key_values: "bad" }`),
        errors: [{ code: 2322, underline: "past_key_values", messageIncludes: "DynamicCache" }],
      },
    ],

    "audio-classification": [
      {
        name: "top_k rejects string",
        code: src("audio-classification", `new Float32Array(16000), { top_k: "bad" }`),
        errors: [{ code: 2322, underline: "top_k", messageIncludes: "number" }],
      },
    ],

    "fill-mask": [
      {
        name: "top_k rejects string",
        code: src("fill-mask", `"The [MASK] sat on the mat.", { top_k: "bad" }`),
        errors: [{ code: 2322, underline: "top_k", messageIncludes: "number" }],
      },
    ],

    "image-classification": [
      {
        name: "top_k rejects string",
        code: src("image-classification", `"http://img.png", { top_k: "bad" }`),
        errors: [{ code: 2322, underline: "top_k", messageIncludes: "number" }],
      },
    ],

    "object-detection": [
      {
        name: "threshold rejects string",
        code: src("object-detection", `"http://img.png", { threshold: "bad" }`),
        errors: [{ code: 2322, underline: "threshold", messageIncludes: "number" }],
      },
    ],

    "token-classification": [
      {
        name: "ignore_labels rejects string",
        code: src("token-classification", `"Hello world", { ignore_labels: "bad" }`),
        errors: [{ code: 2322, underline: "ignore_labels", messageIncludes: "string[]" }],
      },
      {
        name: "aggregation_strategy rejects unknown literal",
        code: src("token-classification", `"Hello world", { aggregation_strategy: "first" }`),
        errors: [{ code: 2322, underline: "aggregation_strategy", messageIncludes: "AggregationStrategy" }],
      },
    ],

    "text-classification": [
      {
        name: "top_k rejects string",
        code: src("text-classification", `"I love this!", { top_k: "bad" }`),
        errors: [{ code: 2322, underline: "top_k", messageIncludes: "number" }],
      },
    ],

    "question-answering": [
      {
        name: "top_k rejects string",
        code: src("question-answering", `"Who?", "Context.", { top_k: "bad" }`),
        errors: [{ code: 2322, underline: "top_k", messageIncludes: "number" }],
      },
    ],

    "feature-extraction": [
      {
        name: "pooling rejects number",
        code: src("feature-extraction", `"text", { pooling: 123 }`),
        errors: [{ code: 2322, underline: "pooling", messageIncludes: '"none" | "mean"' }],
      },
    ],

    "image-segmentation": [
      {
        name: "threshold rejects string",
        code: src("image-segmentation", `"http://img.png", { threshold: "bad" }`),
        errors: [{ code: 2322, underline: "threshold", messageIncludes: "number" }],
      },
    ],

    "image-feature-extraction": [
      {
        name: "pool rejects string",
        code: src("image-feature-extraction", `"http://img.png", { pool: "bad" }`),
        errors: [{ code: 2322, underline: "pool", messageIncludes: "boolean" }],
      },
    ],

    "text-to-audio": [
      {
        name: "speaker_embeddings rejects number",
        code: src("text-to-audio", `"Hello", { speaker_embeddings: 123 }`),
        errors: [{ code: 2322, underline: "speaker_embeddings", messageIncludes: "Tensor" }],
      },
    ],

    "zero-shot-classification": [
      {
        name: "multi_label rejects string",
        code: src("zero-shot-classification", `"text", ["a", "b"], { multi_label: "bad" }`),
        errors: [{ code: 2322, underline: "multi_label", messageIncludes: "boolean" }],
      },
    ],

    "zero-shot-audio-classification": [
      {
        name: "hypothesis_template rejects number",
        code: src("zero-shot-audio-classification", `new Float32Array(16000), ["a", "b"], { hypothesis_template: 123 }`),
        errors: [{ code: 2322, underline: "hypothesis_template", messageIncludes: "string" }],
      },
    ],

    "zero-shot-image-classification": [
      {
        name: "hypothesis_template rejects number",
        code: src("zero-shot-image-classification", `"http://img.png", ["a", "b"], { hypothesis_template: 123 }`),
        errors: [{ code: 2322, underline: "hypothesis_template", messageIncludes: "string" }],
      },
    ],

    "zero-shot-object-detection": [
      {
        name: "threshold rejects string",
        code: src("zero-shot-object-detection", `"http://img.png", ["a", "b"], { threshold: "bad" }`),
        errors: [{ code: 2322, underline: "threshold", messageIncludes: "number" }],
      },
    ],

    "depth-estimation": [
      {
        name: "rejects unexpected options argument",
        code: src("depth-estimation", `"http://img.png", { bad: true }`),
        errors: [{ code: 2554, underline: "{ bad: true }", messageIncludes: "Expected 1 arguments" }],
      },
    ],

    "image-to-image": [
      {
        name: "rejects unexpected options argument",
        code: src("image-to-image", `"http://img.png", { bad: true }`),
        errors: [{ code: 2554, underline: "{ bad: true }", messageIncludes: "Expected 1 arguments" }],
      },
    ],
  };

  /**
   * Processor error test cases, keyed by processor class. Same shape as `PIPELINE_CASES`.
   *
   * @type {Record<string, Array<{ name: string, code: string, errors: Array<{ code: number, underline: string, messageIncludes: string }> }>>}
   */
  const PROCESSOR_CASES = {
    MgpstrProcessor: [
      {
        name: "batch_decode accepts logits tuple",
        code: `
          import { MgpstrProcessor, Tensor } from "../../types/transformers.js";
          declare const processor: MgpstrProcessor;
          declare const logits: [Tensor, Tensor, Tensor];
          const text: string[] = processor.batch_decode(logits).generated_text;
        `,
        errors: [],
      },
      {
        name: "batch_decode types token ids as never (unsupported at runtime)",
        code: `
          import { MgpstrProcessor } from "../../types/transformers.js";
          declare const processor: MgpstrProcessor;
          const result = processor.batch_decode([[1, 2, 3]]);
          const is_never: [typeof result] extends [never] ? true : false = true;
        `,
        errors: [],
      },
    ],
  };

  const GROUPS = {
    "pipeline errors": PIPELINE_CASES,
    "processor errors": PROCESSOR_CASES,
  };

  for (const [group, group_cases] of Object.entries(GROUPS)) {
    describe(group, () => {
      for (const [task, cases] of Object.entries(group_cases)) {
        describe(task, () => {
          for (const { name, code, errors } of cases) {
            it(name, () => {
              const diagnostics = getDiagnosticsFromSource(code);

              expect(diagnostics).toHaveLength(errors.length);

              for (let i = 0; i < errors.length; i++) {
                const diag = diagnostics[i];
                const expected = errors[i];

                expect(diag.code).toBe(expected.code);

                const underlined = diag.file?.text?.slice(diag.start, diag.start + diag.length);
                expect(underlined).toBe(expected.underline);

                const message = ts.flattenDiagnosticMessageText(diag.messageText, "\n");
                expect(message).toContain(expected.messageIncludes);
              }
            });
          }
        });
      }
    });
  }
});
