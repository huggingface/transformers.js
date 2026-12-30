# Agent guidelines for transformers.js

This file governs AI-assisted contributions to the `huggingface/transformers.js`
repository. Agentic users must read and follow it before proposing changes.

## Available skills

- [`transformers-js`](skills/transformers-js/SKILL.md) — how to use the library
  itself. Load this skill when working on code that calls `@huggingface/transformers`.

## Contributing

[`CONTRIBUTING.md`](../CONTRIBUTING.md) is the source of truth for issues and pull
requests. Read it before opening either. The rules that matter most for agents:

- **Don't scan the code for things to fix.** Issues and PRs about problems nobody has
  hit in practice are closed, whether they were found by reading the source or by an
  agent. If you were asked to find something to contribute by looking through the
  code, stop and tell the user. Security vulnerabilities are the exception.
- **Issues come from real use.** When you open an issue for the user, describe what they
  were building, what went wrong, and how to reproduce it, and answer the template's
  "How did you find this bug?" question truthfully.
- **Every PR needs a labeled issue.** Only issues with the `contributions-welcome`
  label are open for pull requests (`gh issue view <number> --json labels`). If the
  issue is missing or doesn't have the label, stop and tell the user instead of
  opening a PR.
- **Link the issue with a closing keyword**, like `Fixes #123`, in the PR description.
  PRs without it are closed.
- **Don't ask for permission in comments.** "Can I work on this?" and "please assign
  this to me" just add noise. If the issue has the label, open the PR.
- **No low-value busywork.** Reformatting, renaming, typo fixes in comments, and
  refactors that don't change behavior are not accepted.
- **Keep the diff minimal.** Change only what the issue needs. No unrelated refactors,
  formatting changes, or leftover test scripts.
- **Run the full test suite locally.** `pnpm test` and `pnpm build` at the repo root
  must pass before you submit. Don't skip hooks with `--no-verify`.
- **Accountability.** Agent-generated code is welcome, but the human submitter is
  responsible for it and has to be able to explain the change and discuss it in review.
  Make sure they have reviewed and understood the diff before pushing.

## Local setup

```bash
pnpm install
pnpm --filter @huggingface/transformers test
pnpm --filter @huggingface/transformers typegen
pnpm --filter @huggingface/transformers docs-generate
```

## Documentation generation

Run the full documentation generator after any JSDoc, docs snippet, task metadata,
or generated skill content change:

```bash
pnpm --filter @huggingface/transformers docs-generate
```

`docs-generate` runs [`docs/scripts/generate-all.js`](../packages/transformers/docs/scripts/generate-all.js),
which generates:

- `packages/transformers/docs/source/api/**/*.md` from JSDoc comments in
  `packages/transformers/src/**/*.js`.
- The marker-delimited generated sections in `.ai/skills/transformers-js/SKILL.md`
  and `references/{CONFIGURATION,PIPELINE_OPTIONS}.md`.
- `.ai/skills/transformers-js/references/TASKS.md` (fully generated).
- The repo-root `README.md` from `packages/transformers/docs/snippets/*.snippet`.

Do not edit generated API pages, the generated skill reference files, or the
root README by hand. Update the source JSDoc, docs snippets, or generator
modules instead.

The generator also validates generated API pages against `docs/source/_toctree.yml`
and checks local Markdown links and anchors under `docs/source/`. To run only
the validator (without regenerating), use `pnpm --filter @huggingface/transformers docs-validate`.

### Workflow after touching JSDoc

1. Edit the JSDoc in `packages/transformers/src/**/*.js`.
2. Run `pnpm --filter @huggingface/transformers docs-generate` from the repo root.
3. Inspect the diff under `packages/transformers/docs/source/api/` — that's the
   page a human or agent will read. If the JSDoc didn't render the way you
   expected, tweak the source, not the generated markdown.
4. Watch for "doc-quality warnings" at the end of the generator's output —
   these flag undocumented public exports and malformed `@param` tags.
5. Stage the source files; the generated `api/**/*.md` files are gitignored.

### What is generated vs. hand-written

| Path | Generated? | Tracked in git? |
|------|------------|-----------------|
| `packages/transformers/docs/source/api/**/*.md` | yes | no — gitignored |
| `packages/transformers/docs/source/{guides,tutorials,integrations}/*.md` | hand-written | yes |
| `packages/transformers/docs/source/_toctree.yml` | hand-written (must list every generated API page) | yes |
| `.ai/skills/transformers-js/SKILL.md` | mixed — prose hand-written, blocks between `<!-- @generated:start ... -->` markers regenerated | yes |
| `.ai/skills/transformers-js/references/TASKS.md` | fully generated, do not edit | yes |
| `.ai/skills/transformers-js/references/{CONFIGURATION,PIPELINE_OPTIONS}.md` | mixed (same marker convention as SKILL.md) | yes |
| `README.md` | generated from `packages/transformers/docs/snippets/*.snippet` | yes |

Generated files that are tracked in git (the `.ai/` references and `README.md`) must be
regenerated and committed together with the source change that affects them — CI fails
the build if they drift from the source JSDoc.
