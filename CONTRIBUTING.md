<!---
Copyright 2020 The HuggingFace Team. All rights reserved.
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at
    http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# Contribute to 🤗 Transformers.js

This guide explains which contributions help us most and the rules for issues and pull requests. Please read the first three sections before you open either.

## What is a valuable contribution?

Writing code has become cheap. Understanding a problem has not. So the most valuable contribution is not a pull request: it is what you learned about a problem you ran into while using the library.

The most helpful thing you can do is dig into that problem and tell us:

- what you were building and what went wrong
- why it happened, as far as you could trace it
- whether you found a workaround, or why it has to be fixed in the library itself

A report like this is valuable even without a single line of code attached.

What does not help us:

- **Scanning the code for potential bugs.** We close issues and PRs about problems nobody has hit in practice, whether they were found by reading the source or by pointing an agent at the repository. Security vulnerabilities are the exception.
- **Cosmetic changes.** Reformatting, renaming, typo fixes in comments, and refactors that don't change behavior.
- **PRs without an issue behind them.** See [Pull requests](#pull-requests).

## Working with issues

Every contribution starts with an issue. Search the existing issues first, then open a new one with [one of the templates](https://github.com/huggingface/transformers.js/issues/new/choose).

We favor issues that happened in the real world. The templates ask how you found the problem, so please answer honestly. "This broke my app, and here is how to reproduce it" gets our attention. "I noticed this while reading the code" will most likely be closed.

A good bug report includes:

- a minimal reproduction we can run, using a published model
- what you were building and where it runs (browser, Node.js, bundler, device)
- what you already found out: the cause, a workaround, or the commit that introduced it

The same goes for feature, model, and pipeline requests: tell us what you want to build with it, not only that it is missing.

Once we have confirmed an issue and would welcome outside help, a maintainer adds the [`contributions-welcome`](https://github.com/huggingface/transformers.js/labels/contributions-welcome) label. Only issues with this label are open for pull requests.

Comments like "can I work on this?" or "please assign this to me" just add noise, so please skip them. If an issue has the label, you don't need to ask: open your PR.

## Pull requests

Target `main` for all regular contributions, including fixes for released versions. Maintainers [backport selected changes](#maintenance-branches-and-releases) after merge.

Check each of these before you open a pull request:

- [ ] **There is an issue, and it has the `contributions-welcome` label.**
- [ ] **The PR description links the issue with a closing keyword**, like `Fixes #123`. We close PRs that don't.
- [ ] **You understand what you are contributing.** Agent-generated code is welcome, but we review by discussing the solution with you. You need to be able to explain why the change is right and answer our questions yourself. You are responsible for everything you submit.
- [ ] **The diff contains only what the issue needs.** No unrelated refactors, formatting changes, or leftover test scripts.
- [ ] **New behavior has a test**, and `pnpm test` and `pnpm build` pass locally.
- [ ] **The code is formatted** (`pnpm format`).
- [ ] **Generated docs are up to date** if you changed JSDoc comments, README snippets, or task metadata. See [Documentation](#documentation).

## Maintenance branches and releases

`main` tracks the next minor or major release. Each supported release line has a branch named `MAJOR.MINOR.x` for patches. For example, `4.4.x` starts at the `4.4.0` tag and carries `4.4.1`, `4.4.2`, and subsequent patches.

### Start a maintenance branch

Create the branch from the published tag, even if `main` has already moved on:

```bash
git fetch origin --tags
git branch 4.4.x 4.4.0
git push -u origin 4.4.x
```

Apply the same branch protections as `main`. If the release predates the maintenance workflows, backport those changes first. CI runs tests and checks generated docs on both `main` and maintenance branches. The main documentation site continues to build from `main`.

### Backport a change

Mark eligible PRs with a label such as `backport: 4.4.x`. Candidates include bug fixes and self-contained model support that works with the released APIs. Keep breaking changes, new public APIs and broad refactors on `main`. Never merge `main` wholesale into a maintenance branch.

For a squash-merged PR, use the commit SHA from `main`:

```bash
git fetch origin
git switch -c backport/4.4.x-new-model origin/4.4.x
git cherry-pick -x <commit-sha>
git push -u origin HEAD
```

Open a PR against `4.4.x`, link the original PR and verify that CI passes on the maintenance branch.

### Ship a patch

1. Create `release-4.4.1` from the updated `4.4.x`. Update the package version, runtime version, dependent package metadata and versioned docs snippets. Run `pnpm --filter @huggingface/transformers docs-generate` and include the generated changes.
2. Merge the release PR into `4.4.x` after CI passes. Tag the merged commit `4.4.1` (no `v` prefix) and publish the GitHub release from that tag. For an older line, leave **Set as the latest release** unchecked.
3. Verify the npm dist-tags with `npm dist-tag ls @huggingface/transformers`. Stable releases advance `latest` unless `latest` currently points to a newer version. Older releases use a tag such as `maintenance-4.4`. Before setting that tag, the workflow stops for manual review if a newer stable patch has already been published on the same major/minor line, even if the tag does not yet exist.
4. Delete the temporary release branch. Keep `4.4.x` for subsequent patches and leave its version bump off `main`.

For a GitHub prerelease, use a SemVer prerelease version such as `4.4.1-rc.1` for both the package and Git tag. The workflow publishes it under `next`. A stable version under `next` could still satisfy ordinary npm ranges such as `~4.4.0`, so the workflow rejects it.

## Development

### Setup

You need [Node.js](https://nodejs.org/) v20 or above and [pnpm](https://pnpm.io/). Fork and clone the repository, then install the dependencies:

```bash
pnpm install
```

### Development workflow

The recommended way to develop and test changes is to use the watch mode build and install from the local package:

1. Start the build in watch mode:
   ```bash
   pnpm dev
   ```
   This will automatically rebuild the library whenever you make changes to the source code.

2. Create a separate test project and install transformers.js from your local development directory:
   ```bash
   mkdir my-test-project
   cd my-test-project
   npm init -y
   npm install file:/path/to/transformers.js/packages/transformers
   ```
   Replace `/path/to/transformers.js` with the actual path to your cloned repository.

3. Make your changes to the transformers.js source code in the main repository. The watch mode will automatically rebuild the library.

4. Test your changes in your test project. The changes will be automatically reflected since the package is linked via the `file:` protocol.

This workflow allows for rapid iteration and testing during development.

### Tests

We use [Jest](https://jestjs.io/). The tests live in `packages/transformers/tests`.

```bash
# Workspace unit tests
pnpm test

# Rebuild the Transformers.js package and check its Node and browser bundles and TypeScript declarations
pnpm test:artifacts

# A single test file
cd packages/transformers
pnpm test -- ./tests/models.test.js

# Tests matching a name
pnpm --filter @huggingface/transformers test -t "LlamaForCausalLM"
```

`pnpm test:artifacts` builds Transformers.js and generates its declarations before running the `*.smoke.js` suites. The Node bundle smoke test downloads a small model if it isn't cached. Ordinary Jest runs don't select these suites or rebuild Transformers.js, so you can run a focused test alongside `pnpm dev`.

### Formatting

We format the code with [Prettier](https://prettier.io/). Run `pnpm format` before you commit, or `pnpm format:check` to check without changing files.

### Documentation

Parts of the documentation are generated from the source code, and CI fails if they drift. After changing JSDoc comments in `packages/transformers/src/`, a README snippet in `packages/transformers/docs/snippets/`, or task metadata, regenerate the docs and commit the result together with your change:

```bash
pnpm --filter @huggingface/transformers docs-generate
```

Don't edit the repo-root `README.md` by hand, because it is generated from the snippets. See [`.ai/AGENTS.md`](.ai/AGENTS.md) for the full map of what is generated and what is hand-written.

## Adding a new model

Request the model with the [new model template](https://github.com/huggingface/transformers.js/issues/new?template=2_new_model.yml). As with any other contribution, wait for the `contributions-welcome` label before opening a PR.

### 1. Export the model to ONNX

Transformers.js runs models with ONNX Runtime, so you need an ONNX export first.

- For LLMs, we recommend [microsoft/onnxruntime-genai](https://github.com/microsoft/onnxruntime-genai).
- For other models, we recommend [huggingface/optimum-onnx](https://github.com/huggingface/optimum-onnx).

Upload the ONNX files to the Hugging Face Hub alongside the model's original config, tokenizer, and other preprocessing files, so they can be loaded with `from_pretrained`.

### 2. Add the model to the library

Model files live in `packages/transformers/src/models/<model_type>/`. Start from an existing model of the same kind, such as `llama` for a decoder-only LLM or `bert` for an encoder-only model. Most models are only a few lines, because `PreTrainedModel` handles inference, generation, and KV-cache management:

```js
// src/models/my_model/modeling_my_model.js
import { PreTrainedModel } from '../modeling_utils.js';
import { MaskedLMOutput } from '../modeling_outputs.js';

export class MyModelPreTrainedModel extends PreTrainedModel {}
export class MyModelModel extends MyModelPreTrainedModel {}

// Generative heads need no extra code.
export class MyModelForCausalLM extends MyModelPreTrainedModel {}

// Other heads wrap the output in the matching class from modeling_outputs.js.
export class MyModelForMaskedLM extends MyModelPreTrainedModel {
    async _call(model_inputs) {
        return new MaskedLMOutput(await super._call(model_inputs));
    }
}
```

Only add the task heads the model actually supports. Then wire the model up in three files, following a similar existing model in each:

1. **`src/models/models.js`**: add `export * from './<name>/modeling_<name>.js'`.
2. **`src/models/registry.js`**: map the `model_type` string from `config.json` to the class names, and set the loading category (`EncoderOnly`, `DecoderOnly`, `Seq2Seq`, etc.).
3. **`src/configs.js`**: for generative models, add a `case` in `getNormalizedConfig()` that maps the model's config field names to the normalized names the KV-cache runtime expects.

Most models reuse an existing tokenizer or processor. Only add a new one if the model needs custom logic:

| What | File | Barrel to update |
| --- | --- | --- |
| Tokenizer | `src/models/<name>/tokenization_<name>.js` | `src/models/tokenizers.js` |
| Image processor | `src/models/<name>/image_processing_<name>.js` | `src/models/image_processors.js` |
| Multimodal processor | `src/models/<name>/processing_<name>.js` | `src/models/processors.js` |
| Audio feature extractor | `src/models/<name>/feature_extraction_<name>.js` | `src/models/feature_extractors.js` |

The class name must match the `tokenizer_class` or `processor_class` field in the model's `tokenizer_config.json` or `preprocessor_config.json` on the Hub.

### 3. Write tests

Create `packages/transformers/tests/models/<model_type>/test_modeling_<model_type>.js`. The test runner discovers files by this naming convention, so no registration is needed. Use [`tests/models/llama/test_modeling_llama.js`](packages/transformers/tests/models/llama/test_modeling_llama.js) as a template, and cover both `batch_size=1` and `batch_size>1`.

Test against a small, fast model. The convention is a `tiny-random-*` model from `hf-internal-testing/` on the Hub. If none exists for your architecture, generate one with the `transformers` Python library:

```python
from transformers import AutoConfig, AutoModelForCausalLM
config = AutoConfig.for_model("my_model", num_hidden_layers=2, hidden_size=64, ...)
model = AutoModelForCausalLM.from_config(config)
model.push_to_hub("hf-internal-testing/tiny-random-MyModelForCausalLM")
```

Run only your model's tests with:

```bash
pnpm --filter @huggingface/transformers test -t "MyModelForCausalLM"
```
