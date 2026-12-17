import { parse_response, ResponseParser } from "../../src/utils/chat_parsing/index.js";
import { CONTENT_PARSERS } from "../../src/utils/chat_parsing/content_parsers.js";
import { compile_pattern, search } from "../../src/utils/chat_parsing/regex.js";
import { readFile } from "node:fs/promises";
import { spawnSync } from "node:child_process";

// Verbatim transformers fixture: tests/fixtures/chat_parsing/python_call_list.json at 59f21e46.
const pythonCallListFixtures = JSON.parse(await readFile(new URL("../fixtures/python_call_list.json", import.meta.url), "utf8"));
const jsCallListFixtures = JSON.parse(await readFile(new URL("../fixtures/python_call_list_js.json", import.meta.url), "utf8"));

const parse_content = (text, name, args) => CONTENT_PARSERS[name](text, args);

// Mirrors transformers/tests/utils/test_chat_parsing.py

const cohere_template = {
  defaults: { role: "assistant" },
  start_anchor: "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>",
  fields: {
    content: { open: "<|START_RESPONSE|>", close: "<|END_RESPONSE|>", content: "text" },
    reasoning_content: { open: "<|START_THINKING|>", close: "<|END_THINKING|>", content: "text" },
    tool_calls: {
      open: "<|START_ACTION|>",
      close: "<|END_ACTION|>",
      content: "json",
      transform_each: true,
      transform: { type: "function", function: { name: "{tool_name}", arguments: "{parameters}" } },
    },
  },
};

const ernie_template = {
  defaults: { role: "assistant" },
  start_anchor: "Assistant:",
  fields: {
    reasoning_content: { open_pattern: String.raw`(?:^|<think>\s*)`, close: "</think>", content: "text" },
    content: { open: "<response>\n", close_pattern: String.raw`\n?</response>`, content: "text" },
    tool_calls: {
      open: "<tool_call>",
      close: "</tool_call>",
      repeats: true,
      content: "json",
      transform: { type: "function", function: "{content}" },
    },
  },
};

const gpt_oss_template = {
  defaults: { role: "assistant" },
  start_anchor: "<|start|>assistant",
  fields: {
    reasoning_content: { open: "<|channel|>analysis<|message|>", close: "<|end|>", content: "text" },
    content: { open: "<|channel|>final<|message|>", close: ["<|end|>", "<|return|>"], content: "text" },
    tool_calls: {
      open_pattern: String.raw`<\|channel\|>commentary to=functions\.(?P<name>\w+).*?<\|message\|>`,
      close: "<|call|>",
      repeats: true,
      content: "json",
      transform: { type: "function", function: { name: "{name}", arguments: "{content}" } },
    },
  },
};

const smollm_template = {
  defaults: { role: "assistant" },
  start_anchor: "<|im_start|>assistant\n",
  fields: {
    reasoning_content: { open: "<think>", close: "</think>", content: "text" },
    tool_calls: {
      open: "<tool_call>",
      close: "</tool_call>",
      repeats: true,
      content: "json",
      transform: { type: "function", function: "{content}" },
    },
    content: { close: "<|im_end|>", content: "text" },
  },
};

const qwen3_template = {
  defaults: { role: "assistant" },
  start_anchor: "<|im_start|>assistant\n",
  fields: {
    reasoning_content: { open: "<think>", close: "</think>", content: "text" },
    tool_calls: {
      open_pattern: String.raw`<tool_call>\s*<function=(?P<name>\w+)>`,
      close: "</tool_call>",
      repeats: true,
      content: "xml-inline",
      content_args: {
        tag_pattern: String.raw`<parameter=(?P<key>\w+)>\s*(?P<value>.*?)\s*</parameter>`,
        value_parser: { name: "json", args: { allow_non_json: true } },
      },
      transform: { type: "function", function: { name: "{name}", arguments: "{content}" } },
    },
  },
};

const gemma4_template = {
  defaults: { role: "assistant" },
  // The chat template only emits `<|turn>model\n` when the previous message wasn't a tool_call/
  // tool_response. After a tool_response the prefix just ends with `<tool_response|>` and the
  // model continues from there, so we accept either anchor and truncate past the latest one.
  start_anchor: ["<|turn>model\n", "<tool_response|>"],
  fields: {
    reasoning_content: { open: "<|channel>thought\n", close: "<channel|>", content: "text" },
    tool_calls: {
      open_pattern: String.raw`<\|tool_call>call:(?P<name>\w+)`,
      close: "<tool_call|>",
      repeats: true,
      content: "json",
      content_args: { unquoted_keys: true, string_delims: [['<|"|>', '<|"|>']] },
      transform: { type: "function", function: { name: "{name}", arguments: "{content}" } },
    },
    content: { close: ["<turn|>", "<|tool_response>", "<eos>"], content: "text" },
  },
};

const granite30_template = {
  defaults: { role: "assistant" },
  start_anchor: "<|start_of_role|>assistant<|end_of_role|>",
  fields: {
    tool_calls: {
      open_pattern: String.raw`(?=\{\s*"tool"\s*:)`,
      close: "<|end_of_text|>",
      content: "json",
      transform: [{ type: "function", function: { name: "{content.tool}", arguments: "{content.parameters}" } }],
    },
    content: { close: "<|end_of_text|>", content: "text" },
  },
};

const granite33_template = {
  defaults: { role: "assistant" },
  start_anchor_pattern: String.raw`<\|start_of_role\|>assistant(?:\s+\[[^\n]*\])?<\|end_of_role\|>`,
  fields: {
    // Granite 3.3 wraps its answer in <response>...</response> only when thinking.
    reasoning_content: {
      open: "<think>",
      close_pattern: String.raw`</think>\s*<response>|</think>(?=\s*[^\s<]|\s*<\|)|</think>\s*\Z`,
      content: "text",
    },
    tool_calls: {
      open: "<|tool_call|>",
      close: "<|end_of_text|>",
      content: "json",
      transform_each: true,
      transform: { type: "function", function: { name: "{name}", arguments: "{arguments}" } },
    },
    content: { close_pattern: String.raw`(?:</response>)?\s*<\|end_of_text\|>`, content: "text" },
  },
};

const granite4_template = {
  defaults: { role: "assistant" },
  start_anchor: "<|start_of_role|>assistant<|end_of_role|>",
  fields: {
    reasoning_content: { open: "<think>", close: "</think>", content: "text" },
    tool_calls: {
      open: "<tool_call>",
      close: "</tool_call>",
      repeats: true,
      content: "json",
      transform: { type: "function", function: "{content}" },
    },
    content: { close: "<|end_of_text|>", content: "text" },
  },
};

const lfm_template = {
  defaults: { role: "assistant" },
  start_anchor: "<|im_start|>assistant\n",
  fields: {
    reasoning_content: { open: "<think>", close: "</think>", content: "text" },
    tool_calls: {
      open: "<|tool_call_start|>",
      close: "<|tool_call_end|>",
      content: "python-call-list",
      transform_each: true,
      transform: { type: "function", function: { name: "{name}", arguments: "{arguments}" } },
    },
    content: { close: "<|im_end|>", content: "text" },
  },
};

// Inkling (TMLv0) frames every block as <|message_model|>[author-name]<|content_KIND|>body<|end_message|>;
// the generation prompt pre-writes the first <|message_model|>, so each open treats the header as optional.
const inkling_template = {
  defaults: { role: "assistant" },
  start_anchor: "<|message_model|>",
  fields: {
    reasoning_content: {
      open_pattern: String.raw`(?:<\|message_model\|>)?[^<]*<\|content_thinking\|>`,
      close: "<|end_message|>",
      repeats: true,
      join: "",
      content_args: { strip: false },
    },
    content: {
      open_pattern: String.raw`(?:<\|message_model\|>)?[^<]*<\|content_text\|>`,
      close: "<|end_message|>",
      repeats: true,
      join: "",
      content_args: { strip: false },
    },
    tool_calls: {
      open_pattern: String.raw`(?:<\|message_model\|>)?[^<]*<\|content_invoke_tool_json\|>`,
      close: "<|end_message|>",
      repeats: true,
      content: "json",
      transform: { type: "function", function: { name: "{content.name}", arguments: "{content.args}" } },
    },
  },
};

// Fallback template used by `transformers serve` for Qwen models. Its `\s*`-prefixed patterns
// have no literal prefix, so streaming relies on true partial matching.
const qwen_serve_template = {
  defaults: { role: "assistant" },
  start_anchor: "<|im_start|>assistant\n",
  fields: {
    reasoning_content: { open: "<think>", close: "</think>", content: "text" },
    tool_calls: {
      open_pattern: String.raw`\s*<tool_call>`,
      close: "</tool_call>",
      repeats: true,
      content: "json",
      transform: { type: "function", function: "{content}" },
    },
    content: { close_pattern: String.raw`\s*(?:<\|im_end\|>|<\|endoftext\|>|<\|eot_id\|>)`, content: "text" },
  },
};

const COHERE_OUTPUT = "<|START_THINKING|>I should call a tool.<|END_THINKING|>" + '<|START_ACTION|>[\n    {"tool_call_id": "0", "tool_name": "simple_tool", ' + '"parameters": {"temperature_format": "Celsius"}}\n]<|END_ACTION|><|END_OF_TURN_TOKEN|>';

// Fixtures shared by the streaming tests: one representative input per template.
const STREAMING_FIXTURES = [
  ["cohere", cohere_template, "<|START_THINKING|>I should call a tool.<|END_THINKING|>" + '<|START_ACTION|>[{"tool_call_id": "0", "tool_name": "simple_tool", ' + '"parameters": {"a": 1}}]<|END_ACTION|>'],
  ["ernie", ernie_template, "<think>some deliberation here</think>\n\n" + '<tool_call>\n{"name": "get_current_temperature", "arguments": {"location": "Paris"}}\n</tool_call>\n</s>'],
  ["gpt_oss", gpt_oss_template, "<|channel|>analysis<|message|>thinking chunk<|end|><|channel|>final<|message|>done text"],
  [
    // The `tool_calls` open_pattern's full match spans far more than a small fixed hold window.
    "gpt_oss_tool",
    gpt_oss_template,
    "<|channel|>analysis<|message|>Let me check.<|end|>" + "<|start|>assistant<|channel|>commentary to=functions.get_current_weather " + '<|constrain|>json<|message|>{"location": "San Francisco, CA"}<|call|>',
  ],
  ["smollm", smollm_template, '<think>thinking</think>\n<tool_call>{"name": "fn", "arguments": {"x": 1}}</tool_call>'],
  ["qwen3", qwen3_template, "<think>short thought</think>\n" + "<tool_call>\n<function=get_weather>\n" + "<parameter=city>\nParis\n</parameter>\n" + "</function>\n</tool_call>"],
  ["gemma4", gemma4_template, '<|channel>thought\nhi<channel|><|tool_call>call:foo{a:1,b:<|"|>bar<|"|>}<tool_call|>'],
  ["granite30", granite30_template, '{"tool":"get_weather","parameters":{"city":"Paris"}}<|end_of_text|>'],
  ["granite33", granite33_template, "<think>check weather</think><response>It is sunny.</response><|end_of_text|>"],
  ["granite4", granite4_template, '<think>check weather</think><tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call><|end_of_text|>'],
  ["lfm", lfm_template, '<think>check weather</think><|tool_call_start|>[get_weather(city="Paris", options={"units": "C"})]<|tool_call_end|><|im_end|>'],
  [
    // Exercises `join` fields (two thinking blocks) and dotted transform paths.
    "inkling",
    inkling_template,
    "<|content_thinking|>Consider the weather.<|end_message|>" + "<|message_model|><|content_thinking|> Tokyo, probably.<|end_message|>" + "<|message_model|><|content_text|>Checking now.<|end_message|>" + "<|message_model|>get_weather<|content_invoke_tool_json|>" + '{"name":"get_weather","args":{"city":"Tokyo"}}<|end_message|>' + "<|content_model_end_sampling|>",
  ],
  ["qwen_serve", qwen_serve_template, "<think>\nhmm\n</think>\n\nSure.\n<tool_call>\n" + '{"name": "fn", "arguments": {"x": 1}}\n</tool_call>\n<|im_end|>\n<|endoftext|>'],
];

function* chunk_fixed(text, step) {
  for (let i = 0; i < text.length; i += step) yield text.slice(i, i + step);
}

/** Seeded PRNG (mulberry32), so failures reproduce. */
function make_rng(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Split `text` into a random number of non-empty chunks at random cut points. */
function* chunk_random(text, rng) {
  let previous = 0;
  for (let i = 1; i < text.length; ++i) {
    if (rng() < 0.5) {
      yield text.slice(previous, i);
      previous = i;
    }
  }
  yield text.slice(previous);
}

const f = (args) => [{ name: "f", arguments: args }];

function* split_pairs(text) {
  for (let split = 0; split <= text.length; ++split) yield [text.slice(0, split), text.slice(split)];
}

function stream_all(template, chunks, options = { prefix: "" }) {
  const parser = new ResponseParser(template, options);
  const events = [...parser.initial_events];
  for (const chunk of chunks) events.push(...parser.feed(chunk));
  const [message, final_events] = parser.finalize();
  return { message, events: [...events, ...final_events] };
}

describe("Response templates", () => {
  describe("Parsing", () => {
    it("cohere", () => {
      expect(parse_response(COHERE_OUTPUT, cohere_template, { prefix: "" })).toEqual({
        role: "assistant",
        reasoning_content: "I should call a tool.",
        tool_calls: [{ type: "function", function: { name: "simple_tool", arguments: { temperature_format: "Celsius" } } }],
      });
    });

    it("ernie with tools", () => {
      const model_out = "The user is asking about the weather in Paris today. Let me check the available tools.\n" + "</think>\n\n" + '<tool_call>\n{"name": "get_current_temperature", "arguments": {"location": "Paris"}}\n</tool_call>\n</s>';
      expect(parse_response(model_out, ernie_template, { prefix: "" })).toEqual({
        role: "assistant",
        reasoning_content: "The user is asking about the weather in Paris today. Let me check the available tools.",
        tool_calls: [{ type: "function", function: { name: "get_current_temperature", arguments: { location: "Paris" } } }],
      });
    });

    it("ernie without tools", () => {
      const model_out = 'The user just greeted me with "Hi! How are you?"\n\nKeep the tone warm.\n' + "</think>\n\n" + "<response>\nHello! I'm doing well, thank you for asking.\n</response>\n</s>";
      expect(parse_response(model_out, ernie_template, { prefix: "" })).toEqual({
        role: "assistant",
        content: "Hello! I'm doing well, thank you for asking.",
        reasoning_content: 'The user just greeted me with "Hi! How are you?"\n\nKeep the tone warm.',
      });
    });

    it("gpt-oss with tool call", () => {
      const model_out = "<|channel|>analysis<|message|>We need to call get_current_weather.<|end|>" + "<|start|>assistant<|channel|>commentary to=functions.get_current_weather <|constrain|>json<|message|>" + '{\n  "location": "San Francisco, CA"\n}';
      expect(parse_response(model_out, gpt_oss_template, { prefix: "" })).toEqual({
        role: "assistant",
        reasoning_content: "We need to call get_current_weather.",
        tool_calls: [{ type: "function", function: { name: "get_current_weather", arguments: { location: "San Francisco, CA" } } }],
      });
    });

    it("gpt-oss without tool call", () => {
      const model_out = "<|channel|>analysis<|message|>User asks a simple math question: 2+2 = 4. Provide answer." + "<|end|><|start|>assistant<|channel|>final<|message|>2";
      expect(parse_response(model_out, gpt_oss_template, { prefix: "" })).toEqual({
        role: "assistant",
        content: "2",
        reasoning_content: "User asks a simple math question: 2+2 = 4. Provide answer.",
      });
    });

    it("smollm thinking and tool call", () => {
      const model_out = '<think>\nOkay, the user said, "Hello! How are you?"\n</think>\n\n' + '<tool_call>{"name": "greet_user", "arguments": {"greeting": "Hello!"}}</tool_call>';
      expect(parse_response(model_out, smollm_template, { prefix: "" })).toEqual({
        role: "assistant",
        reasoning_content: 'Okay, the user said, "Hello! How are you?"',
        tool_calls: [{ type: "function", function: { name: "greet_user", arguments: { greeting: "Hello!" } } }],
      });
    });

    it("smollm tool call without thinking", () => {
      const model_out = '<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>';
      expect(parse_response(model_out, smollm_template, { prefix: "" })).toEqual({
        role: "assistant",
        tool_calls: [{ type: "function", function: { name: "get_weather", arguments: { city: "Paris" } } }],
      });
    });

    it("smollm thinking without tool call", () => {
      const model_out = "<think>\nLet me explain gravity.</think>\nSome content about gravity.";
      expect(parse_response(model_out, smollm_template, { prefix: "" })).toEqual({
        role: "assistant",
        content: "Some content about gravity.",
        reasoning_content: "Let me explain gravity.",
      });
    });

    it("qwen3 tool calls", () => {
      const model_out = "<tool_call>\n<function=get_weather>\n<parameter=locations>\n" + '[{"country": "France", "city": "Paris"}]\n</parameter>\n' + "<parameter=temp_units>\ncelsius\n</parameter>\n</function>\n</tool_call>";
      expect(parse_response(model_out, qwen3_template, { prefix: "" })).toEqual({
        role: "assistant",
        tool_calls: [
          {
            type: "function",
            function: {
              name: "get_weather",
              arguments: { locations: [{ country: "France", city: "Paris" }], temp_units: "celsius" },
            },
          },
        ],
      });
    });

    it("gemma4 tool call", () => {
      const model_out = "<|channel>thought\nI should check the available tools.<channel|>" + '<|tool_call>call:get_current_temperature{detail_level:0,location:<|"|>Paris, France<|"|>,' + 'unit:<|"|>celsius<|"|>}<tool_call|><|tool_response>';
      expect(parse_response(model_out, gemma4_template, { prefix: "" })).toEqual({
        role: "assistant",
        reasoning_content: "I should check the available tools.",
        tool_calls: [
          {
            type: "function",
            function: {
              name: "get_current_temperature",
              arguments: { detail_level: 0, location: "Paris, France", unit: "celsius" },
            },
          },
        ],
      });
    });

    it("gemma4 complex tool call", () => {
      const model_out = "<|channel>thought\nLet me call the tool.<channel|>" + '<|tool_call>call:foo{bool_value:true,list_value:[<|"|>foo<|"|>,<|"|>bar<|"|>],' + 'null_value:null,number_value:1,string_value:<|"|>foo<|"|>,' + 'struct_value:{foo:<|"|>bar<|"|>}}<tool_call|>';
      expect(parse_response(model_out, gemma4_template, { prefix: "" })).toEqual({
        role: "assistant",
        reasoning_content: "Let me call the tool.",
        tool_calls: [
          {
            type: "function",
            function: {
              name: "foo",
              arguments: {
                bool_value: true,
                list_value: ["foo", "bar"],
                null_value: null,
                number_value: 1,
                string_value: "foo",
                struct_value: { foo: "bar" },
              },
            },
          },
        ],
      });
    });

    it("granite 3.0 tool call", () => {
      const model_out = '{\n    "tool": "get_weather",\n    "parameters": {\n        "city": "Paris"\n    }\n}<|end_of_text|>';
      expect(parse_response(model_out, granite30_template, { prefix: "" })).toEqual({
        role: "assistant",
        tool_calls: [{ type: "function", function: { name: "get_weather", arguments: { city: "Paris" } } }],
      });
    });

    it("granite 3.3 tool calls", () => {
      const model_out = '<|tool_call|>[{"name":"get_weather","arguments":{"cities":["Paris","Tokyo"]}},{"name":"get_time","arguments":{"utc":true}}]<|end_of_text|>';
      expect(parse_response(model_out, granite33_template, { prefix: "" })).toEqual({
        role: "assistant",
        tool_calls: [
          { type: "function", function: { name: "get_weather", arguments: { cities: ["Paris", "Tokyo"] } } },
          { type: "function", function: { name: "get_time", arguments: { utc: true } } },
        ],
      });
    });

    it("granite 3 thinking response", () => {
      const model_out = "<think>I should answer briefly.</think><response>Paris.</response><|end_of_text|>";
      expect(parse_response(model_out, granite33_template, { prefix: "" })).toEqual({
        role: "assistant",
        reasoning_content: "I should answer briefly.",
        content: "Paris.",
      });
    });

    it("granite 4 tool calls", () => {
      const model_out = '<think>Use two tools.</think><tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>\n<tool_call>{"name":"get_time","arguments":{"utc":true}}</tool_call><|end_of_text|>';
      expect(parse_response(model_out, granite4_template, { prefix: "" })).toEqual({
        role: "assistant",
        reasoning_content: "Use two tools.",
        tool_calls: [
          { type: "function", function: { name: "get_weather", arguments: { city: "Paris" } } },
          { type: "function", function: { name: "get_time", arguments: { utc: true } } },
        ],
      });
    });

    it("lfm pythonic tool calls", () => {
      const model_out = '<think>Use two tools.</think><|tool_call_start|>[get_weather(city="Paris", options={"units": "C", "days": [1, 2]}), set_alarm(hour=7, enabled=True, note=None)]<|tool_call_end|>Checking now.<|im_end|>';
      expect(parse_response(model_out, lfm_template, { prefix: "" })).toEqual({
        role: "assistant",
        reasoning_content: "Use two tools.",
        tool_calls: [
          { type: "function", function: { name: "get_weather", arguments: { city: "Paris", options: { units: "C", days: [1, 2] } } } },
          { type: "function", function: { name: "set_alarm", arguments: { hour: 7, enabled: true, note: null } } },
        ],
        content: "Checking now.",
      });
    });

    it("rejects malformed lfm pythonic tool calls without evaluating them", () => {
      const model_out = "<|tool_call_start|>[get_weather(__proto__=process.exit())]<|tool_call_end|>";
      expect(() => parse_response(model_out, lfm_template, { prefix: "" })).toThrow("unsupported value");
    });

    it("parses strict string escapes in lfm tool calls", () => {
      const model_out = String.raw`<|tool_call_start|>[search(query="a\\q", quote="a\"b", path="a\\b", unicode="\u0041", options={"limit": 2})]<|tool_call_end|>`;
      expect(parse_response(model_out, lfm_template, { prefix: "" }).tool_calls).toEqual([
        {
          type: "function",
          function: {
            name: "search",
            arguments: {
              query: String.raw`a\q`,
              quote: 'a"b',
              path: String.raw`a\b`,
              unicode: "A",
              options: { limit: 2 },
            },
          },
        },
      ]);
    });

    it("rejects Python line continuations and named unicode escapes", () => {
      const continued = '<|tool_call_start|>[search(query="a\\\nb")]<|tool_call_end|>';
      expect(() => parse_response(continued, lfm_template, { prefix: "" })).toThrow("unknown escape");
      const named = String.raw`<|tool_call_start|>[search(query="\N{LATIN CAPITAL LETTER A}")]<|tool_call_end|>`;
      expect(() => parse_response(named, lfm_template, { prefix: "" })).toThrow("unknown escape");
    });

    it("granite 3.3 answers without the response wrapper when not thinking", () => {
      expect(parse_response("It is sunny.<|end_of_text|>", granite33_template, { prefix: "" })).toEqual({ role: "assistant", content: "It is sunny." });
    });

    it.each([...pythonCallListFixtures.accepted, ...jsCallListFixtures.accepted])("accepts strict python-call-list fixture: $input", ({ input, output }) => {
      // Compare numbers by value across languages, including JS's serialization of negative zero.
      const normalize = (value) => JSON.parse(JSON.stringify(value));
      expect(normalize(parse_content(input, "python-call-list", {}))).toEqual(normalize(output));
    });

    it.each([...pythonCallListFixtures.rejected, ...jsCallListFixtures.rejected])("rejects strict python-call-list fixture: $input", ({ input, reason }) => {
      expect(() => parse_content(input, "python-call-list", {})).toThrow(reason === "positional arguments" ? reason : "python-call-list");
    });

    it.each(["list", "dict", "mixed"])("limits %s values to 100 levels, excluding the call list and parentheses", (kind) => {
      const nest = (depth) => {
        let value = "0";
        for (let i = 0; i < depth; ++i) value = kind === "dict" || (kind === "mixed" && i % 2) ? `{"x":${value}}` : `[${value}]`;
        return value;
      };
      expect(parse_content(`[f(x=${nest(100)})]`, "python-call-list", {})).toEqual(f({ x: JSON.parse(nest(100)) }));
      expect(() => parse_content(`[f(x=${nest(101)})]`, "python-call-list", {})).toThrow("at most 100 levels");
      expect(() => parse_content(`[f(x=${"[".repeat(10000)}0${"]".repeat(10000)})]`, "python-call-list", {})).toThrow("at most 100 levels");
    });

    it("keeps argument names and dictionary keys as ordinary own properties", () => {
      const [call] = parse_content('[f(__proto__=1, constructor=2, d={"__proto__":3,"constructor":4})]', "python-call-list", {});
      for (const [object, proto, constructor] of [
        [call.arguments, 1, 2],
        [call.arguments.d, 3, 4],
      ]) {
        expect(Object.getPrototypeOf(object)).toBe(Object.prototype);
        expect(Object.hasOwn(object, "__proto__")).toBe(true);
        expect(object.__proto__).toBe(proto);
        expect(object.constructor).toBe(constructor);
      }
    });

    it("rejects positional arguments in python-call-list", () => {
      const model_out = '<|tool_call_start|>[get_weather(location="Paris"), add_numbers(2, 3.5)]<|tool_call_end|><|im_end|>';
      expect(() => parse_response(model_out, lfm_template, { prefix: "" })).toThrow("only keyword arguments are supported");
    });

    it("json accepts NaN and Infinity like Python's json.loads", () => {
      const parse = (text) => parse_content(text, "json", {});
      expect(parse('{"a": NaN, "b": Infinity, "c": [-Infinity], "d": "NaN Infinity"}')).toEqual({ a: NaN, b: Infinity, c: [-Infinity], d: "NaN Infinity" });
      expect(parse('{"s": "say \\"NaN\\"", "n": NaN}')).toEqual({ s: 'say "NaN"', n: NaN });
      expect(() => parse('{"a": nan}')).toThrow("could not parse region as JSON");
      expect(() => parse('{"a": -NaN}')).toThrow("could not parse region as JSON");
      expect(() => parse('{"a": NaNx}')).toThrow("could not parse region as JSON");
    });

    it("inkling multi-block message", () => {
      const model_out = "<|content_thinking|>Consider the weather.<|end_message|>" + "<|message_model|><|content_thinking|> Tokyo, probably.<|end_message|>" + "<|message_model|><|content_text|>Checking the weather now.<|end_message|>" + "<|message_model|>get_weather<|content_invoke_tool_json|>" + '{"name":"get_weather","args":{"city":"Tokyo","units":"C"}}<|end_message|>' + "<|content_model_end_sampling|>";
      const prefix = "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_model|>";
      expect(parse_response(model_out, inkling_template, { prefix })).toEqual({
        role: "assistant",
        reasoning_content: "Consider the weather. Tokyo, probably.",
        content: "Checking the weather now.",
        tool_calls: [{ type: "function", function: { name: "get_weather", arguments: { city: "Tokyo", units: "C" } } }],
      });
    });

    it("transform dotted paths", () => {
      const template = {
        defaults: { role: "assistant" },
        start_anchor: "<|assistant|>",
        fields: {
          tool_calls: {
            open: "<tool>",
            close: "</tool>",
            repeats: true,
            content: "json",
            transform: { type: "function", function: { name: "{content.name}", arguments: "{content.args}" } },
          },
        },
      };
      const model_out = '<tool>{"name": "get_weather", "args": {"city": {"id": 7}}}</tool>';
      expect(parse_response(model_out, template, { prefix: "" }).tool_calls).toEqual([{ type: "function", function: { name: "get_weather", arguments: { city: { id: 7 } } } }]);
    });

    it("transform dotted paths with transform_each", () => {
      const template = {
        defaults: { role: "assistant" },
        start_anchor: "<|assistant|>",
        fields: {
          tool_calls: {
            open: "<actions>",
            close: "</actions>",
            content: "json",
            transform_each: true,
            transform: { type: "function", function: { name: "{fn.name}", arguments: "{fn.args}" } },
          },
        },
      };
      const model_out = '<actions>[{"fn": {"name": "a", "args": {"x": 1}}}, {"fn": {"name": "b", "args": {}}}]</actions>';
      expect(parse_response(model_out, template, { prefix: "" }).tool_calls).toEqual([
        { type: "function", function: { name: "a", arguments: { x: 1 } } },
        { type: "function", function: { name: "b", arguments: {} } },
      ]);
    });

    it("transform dotted path errors", () => {
      const spec_with = (transform) => ({
        start_anchor: "<|assistant|>",
        fields: { x: { open: "<x>", close: "</x>", content: "json", transform } },
      });
      expect(() => parse_response('<x>{"name": "n"}</x>', spec_with({ a: "{content.args}" }), { prefix: "" })).toThrow("missing key 'args'");
      expect(() => parse_response('<x>{"name": "n"}</x>', spec_with({ a: "{content.name.x}" }), { prefix: "" })).toThrow("cannot index into string");
      expect(() => parse_response("<x>{}</x>", spec_with({ a: "{missing}" }), { prefix: "" })).toThrow("is not defined");
    });

    it("transform mixing a dotted placeholder with literal text is rejected", () => {
      const template = {
        start_anchor: "<|assistant|>",
        fields: { x: { open: "<x>", close: "</x>", transform: { v: "pre {content.args}" } } },
      };
      expect(() => parse_response("", template, { prefix: "" })).toThrow("mixes");
    });

    it("join concatenates repeated matches", () => {
      const template = {
        defaults: { role: "assistant" },
        start_anchor: "<|assistant|>",
        fields: {
          reasoning_content: { open: "<think>", close: "</think>", repeats: true, join: " " },
          content: { repeats: true, join: " " },
        },
      };
      expect(parse_response("<think>first</think>middle<think>second</think>done", template, { prefix: "" })).toEqual({
        role: "assistant",
        reasoning_content: "first second",
        content: "middle done",
      });
      expect(parse_response("<think>only</think>", template, { prefix: "" })).toEqual({ role: "assistant", reasoning_content: "only" });
    });

    it("join validation", () => {
      const no_repeats = { start_anchor: "a", fields: { x: { open: "<x>", close: "</x>", join: "" } } };
      expect(() => parse_response("", no_repeats, { prefix: "" })).toThrow("requires 'repeats'");
      const bad_type = { start_anchor: "a", fields: { x: { open: "<x>", close: "</x>", repeats: true, join: 7 } } };
      expect(() => parse_response("", bad_type, { prefix: "" })).toThrow("must be a string");
    });

    it("join requires string matches", () => {
      const template = {
        start_anchor: "a",
        fields: { x: { open: "<x>", close: "</x>", repeats: true, join: "", content: "json" } },
      };
      expect(() => parse_response("<x>{}</x>", template, { prefix: "" })).toThrow("parse to a string");
    });

    it("optional: false raises when missing", () => {
      const template = {
        defaults: { role: "assistant" },
        start_anchor: "<|assistant|>",
        fields: { content: { open: "<response>", close: "</response>", content: "text", optional: false } },
      };
      expect(() => parse_response("no response here", template, { prefix: "" })).toThrow('["content"]');
    });

    it("int content parser", () => {
      const template = {
        defaults: { role: "assistant" },
        start_anchor: "<|assistant|>",
        fields: { count: { open: "<n>", close: "</n>", content: "int" } },
      };
      expect(parse_response("<n>42</n>", template, { prefix: "" })).toEqual({ role: "assistant", count: 42 });
    });

    it("kv-lines parser", () => {
      const template = {
        defaults: { role: "assistant" },
        start_anchor: "<|assistant|>",
        fields: { metadata: { open: "<meta>", close: "</meta>", content: "kv-lines" } },
      };
      expect(parse_response("<meta>name: alice\nage: 30</meta>", template, { prefix: "" })).toEqual({
        role: "assistant",
        metadata: { name: "alice", age: "30" },
      });
    });

    it("xml-inline matches from the start after its shared pattern was used by search", () => {
      const tag_pattern = String.raw`<(?P<key>\w+)>(?P<value>.*?)</(?P=key)>`;
      search(compile_pattern(tag_pattern), "<x>1</x><y>2</y><z>3</z>", 0);
      expect(parse_content("<a>1</a><b>2</b>", "xml-inline", { tag_pattern })).toEqual({ a: "1", b: "2" });
    });

    it("rejects invalid templates", () => {
      const template = (fields, extra = {}) => ({ defaults: { role: "assistant" }, start_anchor: "<|assistant|>", fields, ...extra });
      expect(() => parse_response("", template({ content: {} }, { unexpected: true }), { prefix: "" })).toThrow('Unknown keys in response_template: ["unexpected"]');
      expect(() => parse_response("", template({ content: { unexpected: true } }), { prefix: "" })).toThrow('Field \'content\': unknown keys ["unexpected"]');
      expect(() => parse_response("[hi]", template({ x: { open: "[", close: "]", content: "not-a-real-parser" } }))).toThrow("unknown content parser");
      expect(() => parse_response("hello", template({ content: { content: "text" } }, { version: 2 }))).toThrow("version");
      expect(() => parse_response("hello", template({ a: { content: "text" }, b: { content: "text" } }))).toThrow("At most one field");
      expect(() => parse_response("<tool>foo</tool>", template({ tool: { open: "<tool>", close: "</tool>", content: "text", transform: { label: "name: {content}" } } }))).toThrow(/\{content\}.*interpolation/);
      expect(() => parse_response("<tool name=foo>body</tool>", template({ tool: { open_pattern: String.raw`<tool name=(?P<name>\w+)>`, close: "</tool>", content: "text" } }))).toThrow(/\["name"\].*'transform'/);
      for (const open_pattern of [null, 123, {}, true]) {
        expect(() => parse_response("<x>hi</x>", template({ x: { open_pattern, close: "</x>" } }))).toThrow("'open_pattern' must be a string");
      }
    });

    describe("Beam assistant channel headers", () => {
      const assistant = "<|start|>assistant";
      const analysis = "<|channel|>analysis<|message|>";
      const toolHeader = `${assistant} to=get_weather<|channel|>analysis <|constrain|>xml<|message|>`;
      const template = {
        defaults: { role: "assistant" },
        start_anchor_pattern: String.raw`<\|start\|>assistant`,
        fields: {
          thinking: { open: analysis, close: [`<|end|>${assistant}`, `<|constrain|>${assistant}`, assistant] },
          content: { open: "<|channel|>final<|message|>", close: ["<|return|>", "<|end|>", "<|call|>"] },
          tool_calls: {
            open_pattern: String.raw` to=(?P<name>[^\s<]+)<\|channel\|>analysis <\|constrain\|>xml<\|message\|>`,
            close: [`<|end|>${assistant}`, "<|call|>"],
            repeats: true,
            content: "xml-inline",
            content_args: { tag_pattern: String.raw`<rfl:parameter name="(?P<key>[^"]+)">\n(?P<value>.*?)\n(?:</rfl:parameter>|(?=<rfl:parameter name="))`, value_parser: { name: "text", args: { strip: false } } },
            transform: { type: "function", function: { name: "{name}", arguments: "{content}" } },
          },
        },
      };
      it("extracts repeated calls from reopened channels and ends an unclosed parameter at the next one", () => {
        const tools = [{ type: "function", function: { name: "get_weather", parameters: { type: "object", properties: { city: { type: "string" }, days: { type: "integer" } } } } }];
        const days = '<rfl:parameter name="days">\n3\n</rfl:parameter>';
        const text = `${analysis}Checking.<|end|>${toolHeader}<rfl:parameter name="city">\nParis\n</rfl:parameter>\n${days}<|end|>${toolHeader}<rfl:parameter name="city">\nNew York\n${days}<|call|>`;
        expect(parse_response(text, template, { prefix: `<|start|>user<|message|>Weather?<|end|>${assistant}`, tools })).toEqual({
          role: "assistant",
          thinking: "Checking.",
          tool_calls: ["Paris", "New York"].map((city) => ({ type: "function", function: { name: "get_weather", arguments: { city, days: 3 } } })),
        });
      });
      it("starts a new final answer after a tool result in the prompt", () => {
        const prefix = `${assistant}${analysis}Checking.<|end|>${toolHeader}<rfl:parameter name="city">\nParis\n</rfl:parameter><|call|><|start|>get_weather to=assistant${analysis}sunny<|end|>${assistant}`;
        const text = `${analysis}The tool says sunny.<|end|>${assistant}<|channel|>final<|message|>Sunny in Paris.<|return|>`;
        expect(parse_response(text, template, { prefix })).toEqual({ role: "assistant", thinking: "The tool says sunny.", content: "Sunny in Paris." });
      });
    });

    it("literal list open and close", () => {
      const template = {
        defaults: { role: "assistant" },
        start_anchor: "<|assistant|>",
        fields: { x: { open: ["<a>", "<bb>"], close: ["</a>", "</bb>"], content: "text" } },
      };
      for (const [opener, closer] of [
        ["<a>", "</a>"],
        ["<bb>", "</bb>"],
        ["<a>", "</bb>"],
      ]) {
        expect(parse_response(`${opener}hi${closer}`, template, { prefix: "" })).toEqual({ role: "assistant", x: "hi" });
      }
    });

    it("literal list streams without holding back unrelated text", () => {
      const template = {
        defaults: { role: "assistant" },
        start_anchor: "<|assistant|>",
        fields: { content: { close: ["<turn|>", "<|tool_response>", "<eos>"], content: "text" } },
      };
      const parser = new ResponseParser(template, { prefix: "" });
      const plain = "x".repeat(32);
      const flushed = parser
        .feed(plain)
        .filter((e) => e.type === "region_chunk")
        .map((e) => e.text);
      expect(flushed.join("")).toEqual(plain);
    });

    it("literal list defers a prefix-overlapping literal", () => {
      const template = {
        defaults: { role: "assistant" },
        start_anchor: "<|assistant|>",
        fields: { x: { open: "<x>", close: ["END", "ENDX"], content: "text" } },
      };
      const parser = new ResponseParser(template, { prefix: "" });
      // "<x>hiEND" mid-stream: don't commit the close yet — "ENDX" might be coming.
      const events = parser.feed("<x>hiEND");
      expect(events.filter((e) => e.type === "region_close")).toEqual([]);
      // Once a non-matching character arrives, the deferred close commits with the shorter literal.
      events.push(...parser.feed(" more"));
      const [message] = parser.finalize();
      const closes = events.filter((e) => e.type === "region_close" && e.field === "x");
      expect(closes).toEqual([{ type: "region_close", field: "x", value: "hi" }]);
      expect(message).toEqual({ role: "assistant", x: "hi" });
    });

    it("literal list rejects empty and non-string literals", () => {
      for (const bad_open of [[], [""], [1, 2], { foo: "bar" }]) {
        const template = {
          defaults: { role: "assistant" },
          start_anchor: "<|assistant|>",
          fields: { x: { open: bad_open, close: "</x>", content: "text" } },
        };
        expect(() => parse_response("<x>hi</x>", template, { prefix: "" })).toThrow();
      }
    });

    it("field without close runs to end of stream", () => {
      const template = {
        defaults: { role: "assistant" },
        start_anchor: "<|assistant|>",
        fields: { content: { open: "<resp>", content: "text" } },
      };
      expect(parse_response("<resp>hello world", template, { prefix: "" })).toEqual({ role: "assistant", content: "hello world" });
    });
  });

  describe("Streaming", () => {
    it("matches the whole-string parse for fixed chunk sizes", () => {
      for (const [, template, text] of STREAMING_FIXTURES) {
        const expected = parse_response(text, template, { prefix: "" });
        for (const step of [1, 2, 3, 5, 7, 13, 31]) {
          expect(stream_all(template, chunk_fixed(text, step)).message).toEqual(expected);
        }
      }
    });

    it("matches the whole-string parse for random chunkings", () => {
      const rng = make_rng(0xc0de5eed);
      for (const [, template, text] of STREAMING_FIXTURES) {
        const expected = parse_response(text, template, { prefix: "" });
        for (let trial = 0; trial < 30; ++trial) {
          expect(stream_all(template, chunk_random(text, rng)).message).toEqual(expected);
        }
      }
    });

    it("emits well-formed events for every chunking", () => {
      const rng = make_rng(0xbeef);
      for (const [, template, text] of STREAMING_FIXTURES) {
        for (let trial = 0; trial < 10; ++trial) {
          let open_field = null;
          for (const event of stream_all(template, chunk_random(text, rng)).events) {
            if (event.type === "region_open") {
              expect(open_field).toBeNull();
              open_field = event.field;
            } else if (event.type === "region_chunk") {
              expect(event.field).toBe(open_field);
              expect(typeof event.dirty).toBe("boolean");
            } else {
              expect(event.type).toBe("region_close");
              expect(event.field).toBe(open_field);
              open_field = null;
            }
          }
          expect(open_field).toBeNull();
        }
      }
    });

    it("streams text regions as they are generated", () => {
      const parser = new ResponseParser(cohere_template, { prefix: "" });
      expect(parser.feed("<|START_THINKING|>I should call a tool.")).toEqual([
        { type: "region_open", field: "reasoning_content" },
        { type: "region_chunk", field: "reasoning_content", text: "I should call a tool.", dirty: false },
      ]);
      expect(parser.feed("<|END_THINKING|><|START_ACTION|>")).toEqual([
        { type: "region_close", field: "reasoning_content", value: "I should call a tool." },
        { type: "region_open", field: "tool_calls" },
      ]);
      for (const text of ['[{"tool_name":"simple_tool",', '"parameters":{"a":1}}]']) {
        expect(parser.feed(text)).toEqual([{ type: "region_chunk", field: "tool_calls", text, dirty: true }]);
      }
      const calls = [{ type: "function", function: { name: "simple_tool", arguments: { a: 1 } } }];
      expect(parser.feed("<|END_ACTION|>")).toEqual([{ type: "region_close", field: "tool_calls", value: calls }]);
      expect(parser.finalize()).toEqual([{ role: "assistant", reasoning_content: "I should call a tool.", tool_calls: calls }, []]);
    });

    it("marks structured regions as dirty", () => {
      const template = {
        defaults: { role: "assistant" },
        start_anchor: "<|assistant|>",
        fields: {
          reasoning_content: { open: "<t>", close: "</t>", content: "text" },
          score: { open: "<n>", close: "</n>", content: "int" },
          json_call: { open: "<j>", close: "</j>", content: "json" },
          xml_call: {
            open: "<x>",
            close: "</x>",
            content: "xml-inline",
            content_args: { tag_pattern: String.raw`<(?P<key>\w+)=(?P<value>[^>]+)>` },
          },
          kv_call: { open: "<kv>", close: "</kv>", content: "kv-lines" },
        },
      };
      const text = '<t>hello world</t><n>42</n><j>{"a": 1, "b": 2}</j><x><name=foo><age=10></x><kv>k1: v1\nk2: v2</kv>';
      const { events } = stream_all(template, chunk_fixed(text, 1));
      const chunks = {};
      const dirty = {};
      for (const e of events.filter((e) => e.type === "region_chunk")) {
        chunks[e.field] = (chunks[e.field] ?? "") + e.text;
        (dirty[e.field] ??= new Set()).add(e.dirty);
      }
      for (const field of ["reasoning_content", "score"]) expect(dirty[field]).toEqual(new Set([false]));
      for (const field of ["json_call", "xml_call", "kv_call"]) expect(dirty[field]).toEqual(new Set([true]));
      expect(chunks).toEqual({
        reasoning_content: "hello world",
        score: "42",
        json_call: '{"a": 1, "b": 2}',
        xml_call: "<name=foo><age=10>",
        kv_call: "k1: v1\nk2: v2",
      });
    });

    it("streams the granite 3.3 response wrapper out of the content", () => {
      const { message, events } = stream_all(granite33_template, chunk_fixed("<think>reason</think><response>answer</response><|end_of_text|>", 1));
      expect(message).toEqual({ role: "assistant", reasoning_content: "reason", content: "answer" });
      const chunks = events.filter((e) => e.type === "region_chunk" && e.field === "content");
      expect(chunks.map((e) => e.text).join("")).toBe("answer");
      expect(new Set(chunks.map((e) => e.dirty))).toEqual(new Set([false]));
    });

    it("streams prefixless regex delimiters without waiting for the end of the stream", () => {
      const parser = new ResponseParser(qwen_serve_template, { prefix: "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n" });
      expect(parser.feed("<think>\nhmm\n</think>\n\n")).toEqual([
        { type: "region_open", field: "reasoning_content" },
        { type: "region_chunk", field: "reasoning_content", text: "\nhmm\n", dirty: false },
        { type: "region_close", field: "reasoning_content", value: "hmm" },
      ]);
      // Trailing whitespace may still start a delimiter, so it is held back
      expect(parser.feed("The capital ")).toEqual([
        { type: "region_open", field: "content" },
        { type: "region_chunk", field: "content", text: "\n\nThe capital", dirty: false },
      ]);
      // A regex delimiter that ends at the buffer edge could still grow, so it closes on the next input
      expect(parser.feed("is Paris.<|im_end|>")).toEqual([{ type: "region_chunk", field: "content", text: " is Paris.", dirty: false }]);
      expect(parser.finalize()).toEqual([{ role: "assistant", reasoning_content: "hmm", content: "The capital is Paris." }, [{ type: "region_close", field: "content", value: "The capital is Paris." }]]);
    });

    it("long regex open pattern streams character by character", () => {
      const [, template, text] = STREAMING_FIXTURES[3];
      const expected = parse_response(text, template, { prefix: "" });
      expect(expected.tool_calls[0].function.name).toEqual("get_current_weather");
      expect(stream_all(template, chunk_fixed(text, 1)).message).toEqual(expected);
    });

    it("feed after finalize raises", () => {
      const parser = new ResponseParser(smollm_template, { prefix: "" });
      parser.feed("<think>x</think>");
      parser.finalize();
      expect(() => parser.feed("more")).toThrow("already finalized");
      expect(() => parser.finalize()).toThrow("already finalized");
    });

    it("empty input streams cleanly", () => {
      const parser = new ResponseParser(smollm_template, { prefix: "" });
      expect(parser.feed("")).toEqual([]);
      expect(parser.finalize()).toEqual([{ role: "assistant" }, []]);
    });
  });

  describe("Prefix and truncation", () => {
    it("prefix lands inside an explicit region", () => {
      const prompt = "<|im_start|>system\nYou are helpful<|im_end|>\n" + "<|im_start|>user\nHi<|im_end|>\n" + "<|im_start|>assistant\n<think>\n";
      const parser = new ResponseParser(qwen3_template, { prefix: prompt });
      expect(parser.initial_events.map((e) => [e.type, e.field])).toEqual([
        ["region_open", "reasoning_content"],
        ["region_chunk", "reasoning_content"],
      ]);
      const events = parser.feed("Let me think...</think>");
      const [message] = parser.finalize();
      expect(message).toEqual({ role: "assistant", reasoning_content: "Let me think..." });
      expect(events.map((e) => e.type)).toEqual(["region_chunk", "region_close"]);
      expect(events[1].field).toEqual("reasoning_content");
    });

    it.each([
      [{ start_anchor: "<assistant>" }, "<assistant>", "<assistant>"],
      [{ start_anchor: ["<assistant>", "<model>"] }, "<model>", "<assistant>"],
      [{ start_anchor: ["<assistant>", "<model>"] }, "<assistant>", "<model>"],
      [{ start_anchor_pattern: "<assistant:[0-9]+>" }, "<assistant:1>", "<assistant:2>"],
    ])("only replays regions after the last prefix anchor: %j", (anchor, first, last) => {
      const template = { ...anchor, fields: { thought: { open: "<t>", close: "</t>" } } };
      const prefix = `${first}<t>discarded history</t><user>next question${last}<t>current`;
      const parser = new ResponseParser(template, { prefix });
      expect(parser.initial_events).toEqual([
        { type: "region_open", field: "thought" },
        { type: "region_chunk", field: "thought", text: "current", dirty: false },
      ]);
      expect(parser.feed(" thought</")).toEqual([{ type: "region_chunk", field: "thought", text: " thought", dirty: false }]);
      expect(parser.feed("t>")).toEqual([{ type: "region_close", field: "thought", value: "current thought" }]);
      expect(parser.finalize()[0].thought).toBe("current thought");
    });

    it("rejects templates without an anchor at load time", () => {
      const { start_anchor, ...anchorless } = qwen3_template;
      expect(() => new ResponseParser(anchorless)).toThrow("start_anchor");
    });

    it("requires a prefix", () => {
      expect(() => new ResponseParser(qwen3_template)).toThrow("requires `prefix`");
      expect(() => parse_response("hi", qwen3_template)).toThrow("requires `prefix`");
    });

    it("falls back to the whole prefix when the anchor is not found", () => {
      const parser = new ResponseParser(qwen3_template, { prefix: "<think>\n" });
      expect(parser.initial_events.filter((e) => e.type === "region_open").map((e) => e.field)).toEqual(["reasoning_content"]);
      parser.feed("hi</think>");
      expect(parser.finalize()[0]).toEqual({ role: "assistant", reasoning_content: "hi" });
    });

    it("finds the start anchor after a parse that ended on the same pattern", () => {
      // The anchor's regex is shared with the field's open; committing that open at EOS must not leave the regex mid-text
      const template = { start_anchor_pattern: "<A>", fields: { content: {}, x: { open_pattern: "<A>", close: "</x>" } } };
      const prefix = "user stuff<A>hello";
      expect(parse_response("", template, { prefix })).toEqual({ content: "hello" });
      parse_response("some text <A>", template, { prefix: "" });
      expect(parse_response("", template, { prefix })).toEqual({ content: "hello" });
    });

    it("streaming with a prefix matches the one-shot parse", () => {
      const prompt = "<|im_start|>system\nA<|im_end|>\n<|im_start|>user\nB<|im_end|>\n<|im_start|>assistant\n<think>\n";
      for (const [name, template, text] of STREAMING_FIXTURES) {
        if (name !== "qwen3" && name !== "smollm") continue;
        const via_prefix = parse_response(text, template, { prefix: prompt });
        for (const step of [1, 3, 7, 31]) {
          expect(stream_all(template, chunk_fixed(text, step), { prefix: prompt }).message).toEqual(via_prefix);
        }
      }
    });

    it("guards against history bleed through the prefix, not the response", () => {
      const template = {
        defaults: { role: "assistant" },
        start_anchor: "<|im_start|>assistant\n",
        fields: { content: { close_pattern: String.raw`\Z`, content: "text" } },
      };
      const clean = { role: "assistant", content: "Hello there!" };
      expect(parse_response("Hello there!", template, { prefix: "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n" })).toEqual(clean);
      expect(parse_response("Hello there!", template, { prefix: "" })).toEqual(clean);
      // An anchor inside the response is treated as content, never as a history boundary.
      const gpt_oss_gen = "<|channel|>analysis<|message|>thinking<|end|><|start|>assistant<|channel|>final<|message|>answer";
      expect(parse_response(gpt_oss_gen, gpt_oss_template, { prefix: "" })).toEqual({ role: "assistant", reasoning_content: "thinking", content: "answer" });
    });

    it("surfaces regions opened and closed inside the prefix", () => {
      const template = {
        defaults: { role: "assistant" },
        start_anchor: "[BEGIN]",
        fields: {
          tag: { open: "<tag>", close: "</tag>", content: "text" },
          body: { close_pattern: "$", content: "text" },
        },
      };
      const parser = new ResponseParser(template, { prefix: "noise[BEGIN]<tag>silently consumed</tag>" });
      expect(parser.initial_events.map((e) => e.type)).toEqual(["region_open", "region_chunk", "region_close"]);
      expect(parser.initial_events.every((e) => e.field === "tag")).toBe(true);
      expect(parser.initial_events.at(-1).value).toEqual("silently consumed");
      parser.feed("real generated body");
      const [message] = parser.finalize();
      expect(message.tag).toEqual("silently consumed");
      expect(message.body).toEqual("real generated body");
    });

    it("prefix lands inside the implicit region", () => {
      const parser = new ResponseParser(smollm_template, { prefix: "<|im_start|>assistant\nSure, here is " });
      expect(parser.initial_events.filter((e) => e.type === "region_open").map((e) => e.field)).toEqual(["content"]);
      expect(parser.feed("the answer<|im_end|>").map((e) => e.type)).not.toContain("region_open");
    });

    it("prefix ending mid-delimiter", () => {
      const parser = new ResponseParser(qwen3_template, { prefix: "<|im_start|>assistant\n<thi" });
      expect(parser.initial_events).toEqual([]);
      expect(parser.feed("nk>real body</think>").map((e) => e.type)).toContain("region_open");
      expect(parser.finalize()[0]).toEqual({ role: "assistant", reasoning_content: "real body" });
    });
  });

  describe("Tool argument coercion", () => {
    // xml-inline without a value_parser: parameter bodies stay raw strings until `tools` coerces them.
    const XML_STRING_ARGS_TEMPLATE = {
      defaults: { role: "assistant" },
      start_anchor: "<|im_start|>assistant\n",
      fields: {
        tool_calls: {
          open_pattern: String.raw`<tool_call>\s*<function=(?P<name>\w+)>`,
          close: "</tool_call>",
          repeats: true,
          content: "xml-inline",
          content_args: { tag_pattern: String.raw`<parameter=(?P<key>\w+)>\s*(?P<value>.*?)\s*</parameter>` },
          transform: { type: "function", function: { name: "{name}", arguments: "{content}" } },
        },
      },
    };
    // kv-lines without a value_parser: values likewise stay raw strings for `tools` to cast.
    const KV_LINES_TOOLS_TEMPLATE = {
      defaults: { role: "assistant" },
      start_anchor: "<|im_start|>assistant\n",
      fields: {
        tool_calls: {
          open_pattern: String.raw`<tool_call>\s*<function=(?P<name>\w+)>\n`,
          close: "</tool_call>",
          repeats: true,
          content: "kv-lines",
          transform: { type: "function", function: { name: "{name}", arguments: "{content}" } },
        },
      },
    };
    const SET_ALARM_CALL = "<tool_call>\n<function=set_alarm>\n" + "<parameter=hour>\n7\n</parameter>\n" + "<parameter=enabled>\ntrue\n</parameter>\n" + "<parameter=label>\nwake up\n</parameter>\n" + "</function>\n</tool_call>";
    const set_alarm_tools = (properties) => [{ type: "function", function: { name: "set_alarm", parameters: { type: "object", properties } } }];
    const SET_ALARM_TOOLS = set_alarm_tools({ hour: { type: "integer" }, enabled: { type: "boolean" }, label: { type: "string" } });
    const first_tool_args = (message) => message.tool_calls[0].function.arguments;
    const parser_with_tools = (tools) => new ResponseParser(XML_STRING_ARGS_TEMPLATE, { prefix: "", tools });
    /** Coerce `raw` through a `label` parameter with the given JSON schema. */
    const coerce = (raw, schema) => {
      const model_out = `<tool_call>\n<function=set_alarm>\n<parameter=label>\n${raw}\n</parameter>\n</tool_call>`;
      return first_tool_args(parse_response(model_out, XML_STRING_ARGS_TEMPLATE, { prefix: "", tools: set_alarm_tools({ label: schema }) })).label;
    };

    it.each([
      ["integer", "12345678901234567891"],
      ["number", Number("12345678901234567891")],
      [["integer", "number"], Number("12345678901234567891")],
    ])("applies the %j schema to bare and quoted JSON IDs", (type, expected) => {
      const template = { start_anchor: "<a>", fields: { tool_calls: { open: "<tool>", close: "</tool>", repeats: true, content: "json" } } };
      const tools = set_alarm_tools({ bare: { type }, quoted: { type } });
      const response = '<tool>{"type":"function","function":{"name":"set_alarm","arguments":{"bare":12345678901234567891,"quoted":"12345678901234567891"}}}</tool>';
      expect(first_tool_args(parse_response(response, template, { prefix: "", tools }))).toEqual({ bare: expected, quoted: expected });
    });

    it("casts declared types", () => {
      const tools = set_alarm_tools({
        count: { type: "integer" },
        ratio: { type: "number" },
        enabled: { type: "boolean" },
        tags: { type: "array" },
        note: { type: "string" },
      });
      const args = { count: "3", ratio: "1.5", enabled: "true", tags: '["a", "b"]', note: "hello", already_typed: 7, extra: "unscheduled" };
      const call = { type: "function", function: { name: "set_alarm", arguments: args } };
      expect(parser_with_tools(tools)._coerce_tool_calls(call)).toBe(call);
      expect(call.function.arguments).toEqual({ count: 3, ratio: 1.5, enabled: true, tags: ["a", "b"], note: "hello", already_typed: 7, extra: "unscheduled" });
    });

    it("follows Python's casting rules", () => {
      expect(coerce("3", { type: "integer" })).toBe(3);
      expect(coerce("3.0", { type: "integer" })).toBe(3);
      expect(coerce("-2.0", { type: "integer" })).toBe(-2);
      expect(coerce("3.5", { type: "integer" })).toBe("3.5");
      expect(coerce("9007199254740993", { type: "integer" })).toBe("9007199254740993");
      expect(coerce("3.5", { type: ["integer", "number"] })).toBe(3.5);
      expect(coerce("not-a-number", { type: "integer" })).toEqual("not-a-number");
      expect(coerce("1_000", { type: "integer" })).toEqual(1000);
      expect(coerce("5", { type: ["integer", "null"] })).toEqual(5);
      expect(coerce("null", { type: ["integer", "null"] })).toBeNull();
      for (const [raw, expected] of [
        ["true", true],
        ["True", true],
        ["1", true],
        ["false", false],
        ["0", false],
      ]) {
        expect(coerce(raw, { type: "boolean" })).toEqual(expected);
      }
      // Non-boolean text stays a string rather than silently becoming false.
      expect(coerce("maybe", { type: "boolean" })).toEqual("maybe");
      // A JSON object body is only accepted for an `object` param, a JSON array only for `array`.
      expect(coerce("[1, 2]", { type: "object" })).toEqual("[1, 2]");
      expect(coerce('{"a": 1}', { type: "array" })).toEqual('{"a": 1}');
      expect(coerce('{"a": 1}', { type: "object" })).toEqual({ a: 1 });
      // NaN / inf are not valid JSON numbers, so a `number` param keeps the raw text.
      expect(coerce("NaN", { type: "number" })).toEqual("NaN");
    });

    it("handles the JSON schema type dialects", () => {
      expect(coerce("7", { type: ["integer", "string"] })).toEqual(7);
      expect(coerce("true", { anyOf: [{ type: "boolean" }, { type: "string" }] })).toEqual(true);
      expect(coerce("null", { oneOf: [{ type: "number" }, { type: "null" }] })).toBeNull();
      expect(coerce("null", { type: "integer", nullable: true })).toBeNull();
      // Undescribed parameters resolve to no candidate types, making coercion a no-op.
      expect(coerce("7", { description: "no type" })).toEqual("7");
      // Malformed (non-array) unions are ignored, as in Python, instead of failing the whole parse.
      for (const anyOf of [{}, { type: "integer" }, false]) expect(coerce("7", { anyOf })).toEqual("7");
      expect(coerce("7", { oneOf: { type: "integer" }, type: "integer" })).toEqual(7);
    });

    it("decodes object and array arguments like Python's json.loads", () => {
      expect(coerce('{"a": NaN, "b": -Infinity}', { type: "object" })).toEqual({ a: NaN, b: -Infinity });
      expect(coerce("[Infinity]", { type: "array" })).toEqual([Infinity]);
    });

    it("casts Unicode decimal digits like Python's int() and float()", () => {
      expect(coerce("１２", { type: "integer" })).toBe(12);
      expect(coerce("٣.٥", { type: "number" })).toBe(3.5);
      expect(coerce("𝟗", { type: "integer" })).toBe(9);
    });

    it("handles single calls and lists of calls", () => {
      const parser = parser_with_tools(SET_ALARM_TOOLS);
      const call = { type: "function", function: { name: "set_alarm", arguments: { hour: "7" } } };
      expect(parser._coerce_tool_calls(call)).toBe(call);
      expect(call.function.arguments).toEqual({ hour: 7 });
      // A list of calls (as produced by `transform_each`) is coerced element-wise.
      const calls = [{ type: "function", function: { name: "set_alarm", arguments: { hour: "9" } } }];
      expect(parser._coerce_tool_calls(calls)[0].function.arguments).toEqual({ hour: 9 });
      // Non-tool-call values pass through untouched.
      expect(parser._coerce_tool_calls("hello")).toEqual("hello");
    });

    it("coerces xml-inline string arguments", () => {
      expect(first_tool_args(parse_response(SET_ALARM_CALL, XML_STRING_ARGS_TEMPLATE, { prefix: "" }))).toEqual({ hour: "7", enabled: "true", label: "wake up" });
      expect(first_tool_args(parse_response(SET_ALARM_CALL, XML_STRING_ARGS_TEMPLATE, { prefix: "", tools: SET_ALARM_TOOLS }))).toEqual({ hour: 7, enabled: true, label: "wake up" });
      const one_of = set_alarm_tools({ hour: { oneOf: [{ type: "integer" }, { type: "null" }] } });
      expect(first_tool_args(parse_response(SET_ALARM_CALL, XML_STRING_ARGS_TEMPLATE, { prefix: "", tools: one_of })).hour).toEqual(7);
    });

    it("coerces on region close while streaming", () => {
      const parser = new ResponseParser(XML_STRING_ARGS_TEMPLATE, { prefix: "", tools: SET_ALARM_TOOLS });
      const closes = [...chunk_fixed(SET_ALARM_CALL, 8)].flatMap((chunk) => parser.feed(chunk).filter((e) => e.type === "region_close" && e.field === "tool_calls"));
      expect(closes.length).toEqual(1);
      expect(closes[0].value.function.arguments).toEqual({ hour: 7, enabled: true, label: "wake up" });
    });

    it("coerces strings left by a value parser, but never reworks typed values", () => {
      const model_out = "<tool_call>\n<function=set_alarm>\n" + "<parameter=hour>\n007\n</parameter>\n" + "<parameter=enabled>\ntrue\n</parameter>\n" + "<parameter=label>\nwake up\n</parameter>\n" + "</function>\n</tool_call>";
      expect(first_tool_args(parse_response(model_out, qwen3_template, { prefix: "" }))).toEqual({ hour: "007", enabled: true, label: "wake up" });
      expect(first_tool_args(parse_response(model_out, qwen3_template, { prefix: "", tools: SET_ALARM_TOOLS }))).toEqual({ hour: 7, enabled: true, label: "wake up" });

      const label_out = "<tool_call>\n<function=set_alarm>\n<parameter=label>\n1.50\n</parameter>\n</tool_call>";
      expect(first_tool_args(parse_response(label_out, qwen3_template, { prefix: "", tools: SET_ALARM_TOOLS }))).toEqual({ label: 1.5 });
      expect(first_tool_args(parse_response(label_out, XML_STRING_ARGS_TEMPLATE, { prefix: "", tools: SET_ALARM_TOOLS }))).toEqual({ label: "1.50" });
    });

    it("coerces kv-lines string arguments", () => {
      const model_out = "<tool_call>\n<function=set_alarm>\nhour: 7\nenabled: true\n</tool_call>";
      expect(first_tool_args(parse_response(model_out, KV_LINES_TOOLS_TEMPLATE, { prefix: "" }))).toEqual({ hour: "7", enabled: "true" });
      expect(first_tool_args(parse_response(model_out, KV_LINES_TOOLS_TEMPLATE, { prefix: "", tools: SET_ALARM_TOOLS }))).toEqual({ hour: 7, enabled: true });
    });

    it("leaves non-tool-call regions untouched", () => {
      const template = {
        defaults: { role: "assistant" },
        start_anchor: "<|im_start|>assistant\n",
        fields: {
          citation: {
            open_pattern: String.raw`<cite source=(?P<name>\w+)>`,
            close: "</cite>",
            content: "xml-inline",
            content_args: {
              tag_pattern: String.raw`<(?P<key>\w+)>\s*(?P<value>.*?)\s*</\1>`,
              value_parser: { name: "json", args: { allow_non_json: true } },
            },
            transform: { source: "{name}", fields: "{content}" },
          },
        },
      };
      const model_out = "<cite source=set_alarm><label>1.50</label><hour>7</hour></cite>";
      const expected = { source: "set_alarm", fields: { label: 1.5, hour: 7 } };
      expect(parse_response(model_out, template, { prefix: "" }).citation).toEqual(expected);
      expect(parse_response(model_out, template, { prefix: "", tools: SET_ALARM_TOOLS }).citation).toEqual(expected);
    });

    it("casts merged duplicate arguments element-wise", () => {
      const template = structuredClone(XML_STRING_ARGS_TEMPLATE);
      template.fields.tool_calls.content_args.merge_duplicates = true;
      const model_out = "<tool_call>\n<function=set_alarm>\n" + "<parameter=hour>\n7\n</parameter>\n" + "<parameter=hour>\n9\n</parameter>\n" + "</function>\n</tool_call>";
      expect(first_tool_args(parse_response(model_out, template, { prefix: "" }))).toEqual({ hour: ["7", "9"] });
      expect(first_tool_args(parse_response(model_out, template, { prefix: "", tools: SET_ALARM_TOOLS }))).toEqual({ hour: [7, 9] });
      // Elements that don't cast, and non-string elements, are left as they are.
      const call = { type: "function", function: { name: "set_alarm", arguments: { hour: ["7", "x", 9] } } };
      parser_with_tools(SET_ALARM_TOOLS)._coerce_tool_calls(call);
      expect(call.function.arguments).toEqual({ hour: [7, "x", 9] });
    });

    it("does not cast an already-decoded array element-wise", () => {
      const tools = set_alarm_tools({ groups: { type: "array", items: { type: "string" } } });
      const call = { type: "function", function: { name: "set_alarm", arguments: { groups: ["[1,2]", "[]"] } } };
      parser_with_tools(tools)._coerce_tool_calls(call);
      expect(call.function.arguments).toEqual({ groups: ["[1,2]", "[]"] });
    });

    it("ignores an unusable function name", () => {
      const call = { type: "function", function: { name: ["set_alarm"], arguments: { hour: "7" } } };
      expect(parser_with_tools(SET_ALARM_TOOLS)._coerce_tool_calls(call)).toEqual(call);
      expect(call.function.arguments).toEqual({ hour: "7" });
    });

    it("keeps scalar text for unions with a container type", () => {
      const union = set_alarm_tools({ label: { anyOf: [{ type: "string" }, { type: "object" }] } });
      const model_out = "<tool_call>\n<function=set_alarm>\n<parameter=label>\n1.50\n</parameter>\n</tool_call>";
      expect(first_tool_args(parse_response(model_out, XML_STRING_ARGS_TEMPLATE, { prefix: "", tools: union }))).toEqual({ label: "1.50" });
      const object_body = '<tool_call>\n<function=set_alarm>\n<parameter=label>\n{"a": 1}\n</parameter>\n</tool_call>';
      expect(first_tool_args(parse_response(object_body, XML_STRING_ARGS_TEMPLATE, { prefix: "", tools: union }))).toEqual({ label: { a: 1 } });
    });

    it("is a no-op for typed JSON tool calls", () => {
      const model_out = "<|START_THINKING|>x<|END_THINKING|>" + '<|START_ACTION|>[{"tool_call_id": "0", "tool_name": "set_alarm", ' + '"parameters": {"hour": 7, "enabled": true}}]<|END_ACTION|><|END_OF_TURN_TOKEN|>';
      const without = parse_response(model_out, cohere_template, { prefix: "" });
      const with_tools = parse_response(model_out, cohere_template, { prefix: "", tools: SET_ALARM_TOOLS });
      expect(with_tools).toEqual(without);
      expect(first_tool_args(with_tools)).toEqual({ hour: 7, enabled: true });
    });
  });

  describe("JavaScript port", () => {
    const template_with = (fields) => ({ defaults: { role: "assistant" }, start_anchor: "<a>", fields });

    it.each(["one-shot", "incremental", "finalize"])("rejects a non-progress delimiter cycle during %s under an external deadline", (mode) => {
      const moduleURL = new URL("../../src/utils/chat_parsing/index.js", import.meta.url).href;
      const script = `
        import { parse_response, ResponseParser } from ${JSON.stringify(moduleURL)};
        const mode = ${JSON.stringify(mode)};
        const pattern = mode === "finalize" ? "(?=x$)" : "(?=x)";
        const template = { start_anchor: "<a>", fields: { item: { open_pattern: pattern, close_pattern: pattern } } };
        try {
          if (mode === "one-shot") parse_response("x", template, { prefix: "" });
          else {
            const parser = new ResponseParser(template, { prefix: "" });
            if (mode === "incremental") { parser.feed("prelude"); parser.feed("x"); }
            else { parser.feed("x"); parser.finalize(); }
          }
          console.log(JSON.stringify({ threw: false }));
        } catch (error) { console.log(JSON.stringify({ threw: true, message: error.message })); }
      `;
      const result = spawnSync(process.execPath, ["--input-type=module", "-e", script], { encoding: "utf8", timeout: 2000 });
      expect({ status: result.status, error: result.error, stderr: result.stderr }).toEqual({ status: 0, error: undefined, stderr: "" });
      const output = JSON.parse(result.stdout.trim());
      expect(output.threw).toBe(true);
      expect(output.message).toMatch(/non-progress.*position/i);
    });

    it("keeps finite zero-width transitions and consuming delimiters working", () => {
      const cases = [
        ["x", { item: { open_pattern: "(?=x)" } }, { role: "assistant", item: "x" }],
        ["xx", { item: { open_pattern: "(?=x)", close: "x", repeats: true } }, { role: "assistant", item: ["", ""] }],
        ["<x>hi</x>", { item: { open: "<x>", close: "</x>" } }, { role: "assistant", item: "hi" }],
      ];
      for (const [text, fields, expected] of cases) {
        const template = template_with(fields);
        expect(parse_response(text, template, { prefix: "" })).toEqual(expected);
        const parser = new ResponseParser(template, { prefix: "" });
        for (const character of text) parser.feed(character);
        expect(parser.finalize()[0]).toEqual(expected);
      }
    });

    it.each(["\n", "Done."])("preserves answer text around a tool call followed by %j", (suffix) => {
      const template = template_with({
        content: { close: "<|im_end|>" },
        tool_calls: { open: "<tool_call>", close: "</tool_call>", content: "json", repeats: true },
      });
      const text = `Sure.\n<tool_call>{"name":"weather"}</tool_call>${suffix}<|im_end|>`;
      const expected = { role: "assistant", content: suffix.trim() || "Sure.", tool_calls: [{ name: "weather" }] };
      expect(parse_response(text, template, { prefix: "" })).toEqual(expected);
      for (const chunks of split_pairs(text)) {
        const { message, events } = stream_all(template, chunks);
        expect(message).toEqual(expected);
        expect(events.filter((event) => event.type === "region_close" && event.field === "content").map((event) => event.value)).toEqual(["Sure.", suffix.trim()]);
      }
    });

    it("keeps join, repeats and non-string replacement semantics", () => {
      const text = "<x>1</x><x>2</x>";
      const field = { open: "<x>", close: "</x>" };
      expect(parse_response(text, template_with({ x: { ...field, repeats: true, join: "|" } }), { prefix: "" }).x).toBe("1|2");
      expect(parse_response(text, template_with({ x: { ...field, repeats: true } }), { prefix: "" }).x).toEqual(["1", "2"]);
      expect(parse_response(text, template_with({ x: { ...field, content: "int" } }), { prefix: "" }).x).toBe(2);
    });

    it.each([
      [{ role: "assistant", content: "DEFAULT" }, { content: {} }, "hello", { role: "assistant", content: "hello" }],
      [{ role: "assistant" }, { role: { open: "<role>", close: "</role>" } }, "<role>tool</role>", { role: "tool" }],
    ])("replaces template defaults rather than appending to them: %j", (defaults, fields, text, expected) => {
      const template = { ...template_with(fields), defaults };
      expect(parse_response(text, template, { prefix: "" })).toEqual(expected);
      const parser = new ResponseParser(template, { prefix: "" });
      for (const character of text) parser.feed(character);
      expect(parser.finalize()[0]).toEqual(expected);
    });

    it.each([
      ["overlapping closers", { x: { open: "<x>", close: ["END", "ENDXY"] }, content: {} }, "<x>hiENDXYtail", { role: "assistant", x: "hi", content: "tail" }],
      ["overlapping openers", { x: { open: ["```", "```json"], close: "```", content: "json" }, content: {} }, '```json{"n":1}```tail', { role: "assistant", x: { n: 1 }, content: "tail" }],
    ])("keeps %s independent of streaming splits", (_name, fields, text, expected) => {
      const template = template_with(fields);
      expect(parse_response(text, template, { prefix: "" })).toEqual(expected);
      for (const chunks of split_pairs(text)) expect(stream_all(template, chunks).message).toEqual(expected);
      const parser = new ResponseParser(template, { prefix: "" });
      for (const character of text) parser.feed(character);
      expect(parser.finalize()[0]).toEqual(expected);
    });

    it.each(["<x>hiEND", "<x>hiENDX", "<x>hiENDXQtail"])("commits a shorter delimiter once its longer alternative ends or fails: %j", (text) => {
      const template = template_with({ x: { open: "<x>", close: ["END", "ENDXY"] }, content: {} });
      const expected = parse_response(text, template, { prefix: "" });
      for (const chunks of split_pairs(text)) expect(stream_all(template, chunks).message).toEqual(expected);
    });

    it("merges closing captures with opening captures, with closing captures taking precedence", () => {
      const template = template_with({ item: { open_pattern: "<(?P<tag>item):(?P<id>\\w+)>", close_pattern: "</(?P<tag>\\w+)>", transform: { tag: "{tag}", id: "{id}", body: "{content}" } } });
      const text = "<item:first>body</done>";
      const expected = { role: "assistant", item: { tag: "done", id: "first", body: "body" } };
      expect(parse_response(text, template, { prefix: "" })).toEqual(expected);
      for (const chunks of split_pairs(text)) expect(stream_all(template, chunks).message).toEqual(expected);
    });

    it("uses closing captures for implicit regions without leaking them across repeated regions", () => {
      const implicit = template_with({ content: { close_pattern: "</(?P<tag>\\w+)>", transform: { tag: "{tag}", body: "{content}" } } });
      expect(parse_response("body</done>", implicit, { prefix: "" }).content).toEqual({ tag: "done", body: "body" });
      const repeated = template_with({ item: { open: "<item>", close_pattern: "</(?P<tag>\\w+)>", repeats: true, transform: { tag: "{tag}", body: "{content}" } } });
      expect(parse_response("<item>one</first><item>two</second>", repeated, { prefix: "" }).item).toEqual([
        { tag: "first", body: "one" },
        { tag: "second", body: "two" },
      ]);
    });

    it.each(["$", "(?=$)", "END$", "END(?=$)", "(?=\\n\\Z)"])("does not commit end-dependent closer %j before a trailing newline", (close_pattern) => {
      const template = template_with({ item: { open: "<item>", close_pattern, content_args: { strip: false } } });
      const marker = close_pattern.startsWith("END") ? "END" : "";
      const text = `<item>hello${marker}\nworld${marker}`;
      const expected = parse_response(text, template, { prefix: "" });
      for (const [first, second] of split_pairs(text)) {
        const parser = new ResponseParser(template, { prefix: "" });
        const events = parser.feed(first);
        expect(events.some((e) => e.type === "region_close")).toBe(false);
        expect(parser.feed(second).some((e) => e.type === "region_close")).toBe(false);
        expect(parser.finalize()[0]).toEqual(expected);
      }
    });

    it("does not commit a delimiter whose captures change once the stream continues", () => {
      // Before a trailing newline the first alternative matches without `tag`; once more text arrives, the second one sets it
      const template = template_with({ item: { open_pattern: "<i>(?=\\n$)|<i>(?P<tag>)", close: "</i>", transform: { tag: "{tag}", body: "{content}" } } });
      const text = "<i>\nhello</i>";
      const expected = parse_response(text, template, { prefix: "" });
      expect(expected.item).toEqual({ tag: "", body: "hello" });
      for (const chunks of split_pairs(text)) expect(stream_all(template, chunks).message).toEqual(expected);
    });

    it("does not delay a lookahead-only closer that already has its following text", () => {
      const template = template_with({ item: { open: "<item>", close_pattern: "(?=NEXT)" }, content: {} });
      const parser = new ResponseParser(template, { prefix: "" });
      expect(parser.feed("<item>helloNEXT")).toContainEqual({ type: "region_close", field: "item", value: "hello" });
      expect(parser.finalize()[0]).toEqual({ role: "assistant", item: "hello", content: "NEXT" });
    });

    it("quotes bare JSON keys without rewriting string values, escapes, or quoted keys", () => {
      const values = [{ text: "note,warning: hot", n: 1 }, { text: 'quote: ",warning: hot', nested: { text: "{key:value}" } }, { text: "backslash: \\", items: [{ text: "comma,key:value" }] }, { "quoted,key:here": "value" }];
      for (const value of values) {
        expect(parse_content(JSON.stringify(value), "json", { unquoted_keys: true })).toEqual(value);
      }
      expect(parse_content('{text:"note,warning: hot",nested:{n:1}}', "json", { unquoted_keys: true })).toEqual({ text: "note,warning: hot", nested: { n: 1 } });
      expect(parse_content('{text:<|"|>note,warning: hot<|"|>,n:1}', "json", { unquoted_keys: true, string_delims: [['<|"|>', '<|"|>']] })).toEqual({ text: "note,warning: hot", n: 1 });
    });

    it("does not share mutable defaults across parses", () => {
      const template = { ...template_with({ tool_calls: { open: "<tool>", close: "</tool>", repeats: true, content: "json" } }), defaults: { role: "assistant", tool_calls: [] } };
      const response = '<tool>{"name":"weather"}</tool>';
      expect(parse_response(response, template, { prefix: "" }).tool_calls).toEqual([{ name: "weather" }]);
      expect(parse_response(response, template, { prefix: "" }).tool_calls).toEqual([{ name: "weather" }]);
      expect(template.defaults.tool_calls).toEqual([]);
    });

    it("keeps model-generated keys away from object prototypes", () => {
      const parsed = parse_response("__proto__=safe", template_with({ content: { content: "kv-lines", content_args: { kv_sep: "=" } } }), { prefix: "" });
      expect(Object.getPrototypeOf(parsed.content)).toBe(Object.prototype);
      expect(Object.hasOwn(parsed.content, "__proto__")).toBe(true);
    });

    it("uses Python's content parser semantics", () => {
      const parse = (content, text) => parse_response(text, template_with({ content: { content } }), { prefix: "" }).content;
      expect(parse("bool", "yes")).toBe(false);
      expect(parse("int", " -1_000 ")).toBe(-1000);
      expect(parse("float", "1e3")).toBe(1000);
      expect(parse("float", "-inf")).toBe(-Infinity);
      // Python's int() and float() accept any Unicode decimal digits
      expect(parse("int", "１２")).toBe(12);
      expect(parse("float", "-٣.٥e١")).toBe(-35);
      expect(() => parse("int", "1.5")).toThrow("invalid literal for int()");
      // Only keys directly after `{` or `,` are quoted, so string contents are left alone
      const json = { t: { open: "<t>", close: "</t>", content: "json", content_args: { unquoted_keys: true } } };
      expect(parse_response('<t>{"text": "Note, warning: hot",n:1}</t>', template_with(json), { prefix: "" }).t).toEqual({ text: "Note, warning: hot", n: 1 });
    });

    it("translates Python regex syntax and semantics", () => {
      const tool = (open_pattern) => template_with({ t: { open_pattern, close: "</t>", transform: { name: "{name}", content: "{content}" } }, content: {} });
      // Python's `\w` is Unicode-aware
      expect(parse_response("<call:météo>x</t>", tool(String.raw`<call:(?P<name>\w+)>`), { prefix: "" }).t).toEqual({ name: "météo", content: "x" });
      // Escaped punctuation, lone braces and named backreferences
      expect(parse_response('{"x"}y</t>', tool(String.raw`(?P<name>\{\"x\"})(?P=name)?`), { prefix: "" }).t).toEqual({ name: '{"x"}', content: "y" });
      // Global inline flags
      expect(parse_response("<CALL:a>x</t>", tool(String.raw`(?i)<call:(?P<name>\w)>`), { prefix: "" }).t).toEqual({ name: "a", content: "x" });
      // Optional named groups that don't participate are not captured
      expect(() => parse_response("<t>x</t>", tool(String.raw`<t(?: (?P<name>\w+))?>`), { prefix: "" })).toThrow("'{name}' is not defined");
      // Without MULTILINE, `$` also matches before a trailing newline
      expect(parse_response("<c>body\n", template_with({ c: { open: "<c>", close_pattern: "$", content_args: { strip: false } } }), { prefix: "" })).toEqual({ role: "assistant", c: "body" });
    });

    it("does not match end and start anchors inside a surrogate pair", () => {
      for (const close_pattern of [String.raw`\Z`, "$"]) {
        const template = template_with({ c: { open: "<c>", close_pattern, content_args: { strip: false } } });
        expect(parse_response("<c>Hi 😀 there", template, { prefix: "" })).toEqual({ role: "assistant", c: "Hi 😀 there" });
      }
      expect(search(compile_pattern(String.raw`\Z`), "😀a", 0).start).toBe(3);
      expect(search(compile_pattern("$"), "😀\n", 0).start).toBe(2);
      expect(search(compile_pattern(String.raw`\A`), "a😀", 1)).toBeNull();
    });

    it("reports unsupported regex syntax", () => {
      for (const open_pattern of ["(?>atomic)", "a++", "(?x)verbose", String.raw`\q`, "(unclosed", "[[:alpha:]]", "[a[:^digit:]]"]) {
        expect(() => parse_response("", template_with({ t: { open_pattern, close: "</t>" } }), { prefix: "" })).toThrow("invalid open_pattern regex");
      }
    });
  });
});

describe("Content parsers", () => {
  const json = (text, args = {}) => CONTENT_PARSERS.json(text, args);

  it.each(["9007199254740991", "-9007199254740991", "9007199254740992", "-9007199254740992", "12345678901234567891", "9".repeat(310)])("preserves the integer %s in json and int regions", (text) => {
    const expected = Number.isSafeInteger(Number(text)) ? Number(text) : text;
    for (const content of ["int", "json"]) {
      const template = { start_anchor: "<a>", fields: { data: { open: "<v>", close: "</v>", content } } };
      expect(parse_response(`<v>${text}</v>`, template, { prefix: "" }).data).toBe(expected);
    }
  });

  it("normalizes signed Unicode digits and separators before returning an unsafe int", () => {
    expect(parse_content(" -９_007199254740993 ", "int", {})).toBe("-9007199254740993");
  });

  it("preserves nested IDs alongside floats, escaped strings and non-finite values", () => {
    const id = "12345678901234567891";
    const text = `quoted: "${id}", slash: \\`;
    expect(json(`{"ids":[${id},-${id}],"text":${JSON.stringify(text)},"numbers":[${id}.0,1e20,NaN]}`)).toEqual({ ids: [id, `-${id}`], text, numbers: [Number(id), 1e20, NaN] });
  });

  it.each(["{12345678901234567891:0}", "[012345678901234567891]", "[12345678901234567891e]"])("keeps invalid JSON invalid: %s", (text) => {
    expect(() => json(text)).toThrow();
    expect(json(text, { allow_non_json: true })).toBe(text);
  });

  it.each(["{NaN:1}", "{Infinity:1}", "{-Infinity:1}", "[NaNx]", "[Infinity0]", "[1NaN]", '{"x":NaNfoo}', '{"x":1,NaN:2}'])("rejects malformed bare tokens: %s", (text) => {
    expect(() => json(text)).toThrow();
    expect(json(text, { allow_non_json: true })).toBe(text);
  });

  it("rejects a truncated escaped string and preserves the original text in fallback mode", () => {
    const text = '[12345678901234567891,"' + '\\"'.repeat(8192) + "\\";
    expect(() => json(text)).toThrow("could not parse");
    expect(json(text, { allow_non_json: true })).toBe(text);
  });

  it("handles multi-megabyte quoted strings containing long digit runs without stack overflow", () => {
    const value = "9007199254740993" + "a".repeat(8 * 1024 * 1024);
    const text = JSON.stringify(value);
    expect(json(text)).toBe(value);
    expect(json(text, { allow_non_json: true })).toBe(value);
  });

  it("handles multi-megabyte bare digit tokens without stack overflow", () => {
    const digits = "9".repeat(8 * 1024 * 1024);
    expect(json(digits)).toBe(digits);
    expect(json(`${digits}.0`)).toBe(Infinity);
    expect(() => json(`-${digits}a`)).toThrow("could not parse");
  });

  it("preserves every original string while reviving non-finite values", () => {
    const strings = ["\u0001NaN\u0002", "n:NaN", "s:n:Infinity", "NaN", "\u0001Infinity\u0002"];
    const result = json(`{"NaN":NaN,"values":${JSON.stringify(strings)},"nested":[Infinity,{"-Infinity":-Infinity}]}`);
    expect(result.NaN).toBeNaN();
    expect(result.values).toEqual(strings);
    expect(result.nested).toEqual([Infinity, { "-Infinity": -Infinity }]);
  });

  it("preserves sentinel-looking strings with custom delimiters", () => {
    const result = json('{"text":<<\\u0001NaN\\u0002>>, "n":NaN}', { string_delims: [["<<", ">>"]] });
    expect(result.text).toBe("\\u0001NaN\\u0002");
    expect(result.n).toBeNaN();
    const escaped = json('{"value":"\\u0001NaN\\u0002","text":<<normal>>,"n":NaN}', { string_delims: [["<<", ">>"]] });
    expect(escaped).toEqual({ value: "\u0001NaN\u0002", text: "normal", n: NaN });
  });

  it.each(['{city: "Paris", days: 2}', '{ city : "Paris", days : 2 }', '{\ncity\t:\t"Paris",\n days:2}'])("supports whitespace around opted-in bare keys: %s", (text) => {
    expect(json(text, { unquoted_keys: true })).toEqual({ city: "Paris", days: 2 });
    expect(() => json(text)).toThrow();
  });

  it("does not rewrite key-like text inside strings", () => {
    const value = '{ key : "quoted" }';
    expect(json(`{ city: ${JSON.stringify(value)} }`, { unquoted_keys: true })).toEqual({ city: value });
  });

  it.each([
    [[[1, 2]], [1, 2]],
    [
      [[1, 2], [3]],
      [[1, 2], [3]],
    ],
    [
      [1, 2],
      [1, 2],
    ],
    [
      [1, [2], 3],
      [1, [2], 3],
    ],
    [
      [[1], 2, [3]],
      [[1], 2, [3]],
    ],
  ])("collects duplicate occurrences without flattening: %j", (values, expected) => {
    const text = values.map((value) => `<x>${JSON.stringify(value)}</x>`).join("");
    const args = { tag_pattern: "<(?P<key>[^>]+)>(?P<value>.*?)</[^>]+>", value_parser: { name: "json" } };
    expect(CONTENT_PARSERS["xml-inline"](text, { ...args, merge_duplicates: true })).toEqual({ x: expected });
    expect(CONTENT_PARSERS["xml-inline"](text, args)).toEqual({ x: values.at(-1) });
  });
});
