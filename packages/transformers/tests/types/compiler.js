import ts from "typescript";
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const configPath = fileURLToPath(new URL("../../tsconfig.json", import.meta.url));
const raw = ts.parseConfigFileTextToJson(configPath, readFileSync(configPath, "utf8"));
if (raw.error) throw new Error(ts.flattenDiagnosticMessageText(raw.error.messageText, "\n"));
const parsed = ts.parseJsonConfigFileContent(raw.config, ts.sys, dirname(configPath));
export const TS_OPTIONS = {
  ...parsed.options,
  noEmit: true,
  declaration: false,
  declarationMap: false,
  emitDeclarationOnly: false,
  composite: false,
  outDir: undefined,
  rootDir: undefined,
  strict: true,
};

export function checkTypeFixture(name) {
  const file = fileURLToPath(new URL(name, import.meta.url));
  const program = ts.createProgram([file], TS_OPTIONS);
  const diagnostics = ts.getPreEmitDiagnostics(program).filter((d) => d.file && resolve(d.file.fileName) === file);
  if (diagnostics.length) {
    const formatHost = {
      getCanonicalFileName: (path) => path,
      getCurrentDirectory: ts.sys.getCurrentDirectory,
      getNewLine: () => ts.sys.newLine,
    };
    throw new Error(ts.formatDiagnosticsWithColorAndContext(diagnostics, formatHost));
  }
}
