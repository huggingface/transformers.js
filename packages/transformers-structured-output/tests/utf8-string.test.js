import { StructuredOutputProcessor } from "../dist/index.js";

const EOS_TOKEN_ID = 256;
const tokenizer = {
  tokens: [...Array.from({ length: EOS_TOKEN_ID }, (_, tokenId) => [tokenId]), []],
  eos_token_id: EOS_TOKEN_ID,
  special_token_ids: [EOS_TOKEN_ID],
};

const QUOTE = 0x22;
const BACKSLASH = 0x5c;
const STRAY = 0x80;
const LETTER = "y".charCodeAt(0);

const lengthLimited = { type: "object", properties: { a: { type: "string", maxLength: 1 } }, required: ["a"] };
const openString = { type: "object", properties: { a: { type: "string" } }, required: ["a"] };

function scores() {
  // A minimal mask target: the processor only writes -Infinity into data.
  return { data: new Float32Array(EOS_TOKEN_ID + 1).fill(1), dims: [1, EOS_TOKEN_ID + 1] };
}

function isAllowed(mask, id) {
  return Number.isFinite(mask.data[id]);
}

// The processor masks the logits for the NEXT token and commits the ids the
// caller feeds, so prime it with a prompt stand-in before pushing text.
function drive(schema, chunks) {
  const processor = new StructuredOutputProcessor(tokenizer, { type: "json_schema", json_schema: schema });
  const ids = [0n]; // stands in for the prompt
  processor([ids], scores());
  const masks = [];
  for (const chunk of chunks) {
    ids.push(...chunk);
    masks.push(processor([ids], scores()));
  }
  return masks;
}

const bytes = (text) => Array.from(new TextEncoder().encode(text), BigInt);

describe("structured output refuses bytes that break UTF-8 inside strings", () => {
  test("a stray continuation byte is refused at the string's length limit", () => {
    const [atLimit] = drive(lengthLimited, [bytes('{"a":"x')]);
    // "x" filled the single-character string: it can close, but take no new character.
    expect(isAllowed(atLimit, QUOTE)).toBe(true);
    expect(isAllowed(atLimit, LETTER)).toBe(false);
    // A lone continuation byte (0x80) is not valid here: allowing it leaves a
    // string that can never close, so it must be refused outright.
    expect(isAllowed(atLimit, STRAY)).toBe(false);
  });

  test("a stray continuation byte never reaches the committed stream", () => {
    const processor = new StructuredOutputProcessor(tokenizer, { type: "json_schema", json_schema: lengthLimited });
    const ids = [0n];
    processor([ids], scores());
    ids.push(...bytes('{"a":"x'));
    processor([ids], scores());
    expect(() => processor([[...ids, BigInt(STRAY)]], scores())).toThrow(/does not satisfy the constraint/);
  });

  test("letters and backslash are refused after a half-written character", () => {
    const [halfChar] = drive(openString, [[...bytes('{"a":"'), 0xc3n]]);
    expect(isAllowed(halfChar, LETTER)).toBe(false);
    expect(isAllowed(halfChar, BACKSLASH)).toBe(false);
    // The correct continuation completes the character and keeps the string alive.
    expect(isAllowed(halfChar, 0xa9)).toBe(true);
  });
});
