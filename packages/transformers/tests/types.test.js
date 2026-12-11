import { checkTypeFixture } from "./types/compiler.js";

it.each(["pipelines.ts", "cache.ts", "tokenizers.ts"])("compiles %s against source without errors", (file) => {
  checkTypeFixture(file);
});
