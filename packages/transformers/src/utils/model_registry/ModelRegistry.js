/**
 * @file Model registry for cache and file operations
 *
 * Provides static methods for:
 * - Discovering which files a model needs
 * - Detecting available quantization levels (dtypes)
 * - Getting file metadata
 * - Checking cache status
 *
 * **Example:** Get all files needed for a model
 * ```javascript
 * const files = await ModelRegistry.get_files(
 *   "onnx-community/all-MiniLM-L6-v2-ONNX",
 *   { dtype: "fp16" },
 * );
 * console.log(files); // [ 'config.json', 'onnx/model_fp16.onnx', 'onnx/model_fp16.onnx_data', 'tokenizer.json', 'tokenizer_config.json' ]
 * ```
 *
 * **Example:** Get all files needed for a specific pipeline task
 * ```javascript
 * const files = await ModelRegistry.get_pipeline_files(
 *   "text-generation",
 *   "onnx-community/Qwen3-0.6B-ONNX",
 *   { dtype: "q4" },
 * );
 * console.log(files); // [ 'config.json', 'onnx/model_q4.onnx', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json' ]
 * ```
 *
 * **Example:** Get specific component files
 * ```javascript
 * const modelFiles = await ModelRegistry.get_model_files("onnx-community/all-MiniLM-L6-v2-ONNX", { dtype: "q4" });
 * const tokenizerFiles = await ModelRegistry.get_tokenizer_files("onnx-community/all-MiniLM-L6-v2-ONNX");
 * const processorFiles = await ModelRegistry.get_processor_files("onnx-community/all-MiniLM-L6-v2-ONNX");
 * console.log(modelFiles); // [ 'config.json', 'onnx/model_q4.onnx', 'onnx/model_q4.onnx_data' ]
 * console.log(tokenizerFiles); // [ 'tokenizer.json', 'tokenizer_config.json' ]
 * console.log(processorFiles); // [ ]
 * ```
 *
 * **Example:** Detect available quantization levels for a model
 * ```javascript
 * const dtypes = await ModelRegistry.get_available_dtypes("onnx-community/all-MiniLM-L6-v2-ONNX");
 * console.log(dtypes); // [ 'fp32', 'fp16', 'int8', 'uint8', 'q8', 'q4' ]
 *
 * // Use the result to pick the best available dtype
 * const preferredDtype = dtypes.includes("q4") ? "q4" : "fp32";
 * const files = await ModelRegistry.get_files("onnx-community/all-MiniLM-L6-v2-ONNX", { dtype: preferredDtype });
 * ```
 *
 * **Example:** Check file metadata without downloading
 * ```javascript
 * const metadata = await ModelRegistry.get_file_metadata(
 *   "onnx-community/Qwen3-0.6B-ONNX",
 *   "config.json"
 * );
 * console.log(metadata); // { exists: true, size: 912, contentType: 'application/json', fromCache: true }
 * ```
 *
 * **Example:** Model cache management
 * ```javascript
 * const modelId = "onnx-community/Qwen3-0.6B-ONNX";
 * const options = { dtype: "q4" };
 *
 * // Quickly check if the model is cached (probably false)
 * let cached = await ModelRegistry.is_cached(modelId, options);
 * console.log(cached); // false
 *
 * // Get per-file cache detail
 * let cacheStatus = await ModelRegistry.is_cached_files(modelId, options);
 * console.log(cacheStatus);
 * // {
 * //   allCached: false,
 * //   files: [ { file: 'config.json', cached: true }, { file: 'onnx/model_q4.onnx', cached: false }, { file: 'generation_config.json', cached: false }, { file: 'tokenizer.json', cached: false }, { file: 'tokenizer_config.json', cached: false } ]
 * // }
 *
 * // Download the model by instantiating a pipeline
 * const generator = await pipeline("text-generation", modelId, options);
 * const output = await generator(
 *   [{ role: "user", content: "What is the capital of France?" }],
 *   { max_new_tokens: 256, do_sample: false },
 * );
 * console.log(output[0].generated_text.at(-1).content); // <think>...</think>\n\nThe capital of France is **Paris**.
 *
 * // Check if the model is cached (should be true now)
 * cached = await ModelRegistry.is_cached(modelId, options);
 * console.log(cached); // true
 *
 * // Clear the cache
 * const clearResult = await ModelRegistry.clear_cache(modelId, options);
 * console.log(clearResult);
 * // {
 * //   filesDeleted: 5,
 * //   filesCached: 5,
 * //   files: [ { file: 'config.json', deleted: true, wasCached: true }, { file: 'onnx/model_q4.onnx', deleted: true, wasCached: true }, { file: 'generation_config.json', deleted: true, wasCached: true }, { file: 'tokenizer.json', deleted: true, wasCached: true }, { file: 'tokenizer_config.json', deleted: true, wasCached: true } ]
 * // }
 *
 * // Check if the model is cached (should be false again)
 * cached = await ModelRegistry.is_cached(modelId, options);
 * console.log(cached); // false
 * ```
 *
 * @module utils/model_registry
 */

import { get_files } from './get_files.js';
import { get_pipeline_files } from './get_pipeline_files.js';
import { get_model_files } from './get_model_files.js';
import { get_tokenizer_files } from './get_tokenizer_files.js';
import { get_processor_files } from './get_processor_files.js';
import { is_cached, is_cached_files, is_pipeline_cached, is_pipeline_cached_files } from './is_cached.js';
import { get_file_metadata } from './get_file_metadata.js';
import { clear_cache, clear_pipeline_cache } from './clear_cache.js';
import { get_available_dtypes } from './get_available_dtypes.js';

/**
 * @typedef {Omit<import('../hub.js').PretrainedOptions, 'progress_callback'>} RegistryLoadingOptions
 * Loading options for discovery/cache operations, which do not emit download progress events.
 * @typedef {RegistryLoadingOptions & Pick<import('../hub.js').ModelSpecificPretrainedOptions, 'dtype'|'device'|'model_file_name'> & {include_tokenizer?: boolean, include_processor?: boolean}} RegistryOptions
 * Loading and file-selection options consumed by the model registry. Discovery does not support progress callbacks.
 */

/**
 * Static class for cache and file management operations.
 * Discovery and cache-management methods do not dispatch `progress_callback` events. Use the
 * corresponding model/tokenizer/processor loading APIs for download progress reporting.
 * @hideconstructor
 */
export class ModelRegistry {
    /**
     * Get all files (model, tokenizer, processor) needed for a model.
     *
     * @param {string} modelId - The model id (e.g., "onnx-community/bert-base-uncased-ONNX")
     * @param {RegistryOptions} [options] Loading and file-selection options.
     * @returns {Promise<string[]>} Array of file paths
     *
     * **Example:**
     * ```javascript
     * const files = await ModelRegistry.get_files('onnx-community/gpt2-ONNX');
     * console.log(files); // ['config.json', 'tokenizer.json', 'onnx/model_q4.onnx', ...]
     * ```
     */
    static async get_files(modelId, options = {}) {
        return get_files(modelId, options);
    }

    /**
     * Get all files needed for a specific pipeline task.
     * Automatically determines which components are needed based on the task.
     *
     * @param {string} task - The pipeline task (e.g., "text-generation", "background-removal")
     * @param {string} modelId - The model id (e.g., "onnx-community/bert-base-uncased-ONNX")
     * @param {Omit<RegistryOptions, 'include_tokenizer'|'include_processor'>} [options] Loading and task-specific file-selection options.
     * @returns {Promise<string[]>} Array of file paths
     *
     * **Example:**
     * ```javascript
     * const files = await ModelRegistry.get_pipeline_files('text-generation', 'onnx-community/gpt2-ONNX');
     * console.log(files); // ['config.json', 'tokenizer.json', 'onnx/model_q4.onnx', ...]
     * ```
     */
    static async get_pipeline_files(task, modelId, options = {}) {
        return get_pipeline_files(task, modelId, options);
    }

    /**
     * Get model files needed for a specific model.
     *
     * @param {string} modelId - The model id
     * @param {Omit<RegistryOptions, 'include_tokenizer'|'include_processor'>} [options] Loading and model-file selection options.
     * @returns {Promise<string[]>} Array of model file paths
     *
     * **Example:**
     * ```javascript
     * const files = await ModelRegistry.get_model_files('onnx-community/bert-base-uncased-ONNX');
     * console.log(files); // ['config.json', 'onnx/model_q4.onnx', 'generation_config.json']
     * ```
     */
    static async get_model_files(modelId, options = {}) {
        return get_model_files(modelId, options);
    }

    /**
     * Get tokenizer files needed for a specific model.
     *
     * @param {string} modelId - The model id
     * @param {RegistryLoadingOptions} [options] Discovery options (no progress callbacks).
     * @returns {Promise<string[]>} Array of tokenizer file paths
     *
     * **Example:**
     * ```javascript
     * const files = await ModelRegistry.get_tokenizer_files('onnx-community/gpt2-ONNX');
     * console.log(files); // ['tokenizer.json', 'tokenizer_config.json']
     * ```
     */
    static async get_tokenizer_files(modelId, options = {}) {
        return get_tokenizer_files(modelId, options);
    }

    /**
     * Get processor files needed for a specific model.
     *
     * @param {string} modelId - The model id
     * @param {RegistryLoadingOptions} [options] Discovery options (no progress callbacks).
     * @returns {Promise<string[]>} Array of processor file paths
     *
     * **Example:**
     * ```javascript
     * const files = await ModelRegistry.get_processor_files('onnx-community/vit-base-patch16-224-ONNX');
     * console.log(files); // ['preprocessor_config.json']
     * ```
     */
    static async get_processor_files(modelId, options = {}) {
        return get_processor_files(modelId, options);
    }

    /**
     * Detects which quantization levels (dtypes) are available for a model
     * by checking which ONNX files exist on the hub or locally.
     *
     * A dtype is considered available if all required model session files
     * exist for that dtype.
     *
     * An empty array means the model is accessible but has no complete set of ONNX files for any dtype.
     *
     * @param {string} modelId - The model id (e.g., "onnx-community/all-MiniLM-L6-v2-ONNX")
     * @param {Omit<RegistryOptions, 'dtype'|'device'|'include_tokenizer'|'include_processor'>} [options] Loading and dtype-discovery options.
     * @returns {Promise<string[]>} Array of available dtype strings (e.g., ['fp32', 'fp16', 'q4', 'q8']). Empty if the model has no ONNX files.
     * @throws {import('../hub/utils.js').ModelFileNotFoundError} If the model is missing or inaccessible. The Hub returns 401 for nonexistent repositories.
     * @throws {Error} On network or server failures.
     *
     * **Example:**
     * ```javascript
     * const dtypes = await ModelRegistry.get_available_dtypes('onnx-community/all-MiniLM-L6-v2-ONNX');
     * console.log(dtypes); // ['fp32', 'fp16', 'int8', 'uint8', 'q8', 'q4']
     * ```
     */
    static async get_available_dtypes(modelId, options = {}) {
        return get_available_dtypes(modelId, options);
    }

    /**
     * Quickly checks if a model is fully cached by verifying `config.json` is present,
     * then confirming all required files are cached.
     * Returns a plain boolean — use `is_cached_files` if you need per-file detail.
     *
     * @param {string} modelId - The model id
     * @param {RegistryOptions} [options] Loading and file-selection options.
     * @returns {Promise<boolean>} Whether all required files are cached
     *
     * **Example:**
     * ```javascript
     * const cached = await ModelRegistry.is_cached('onnx-community/bert-base-uncased-ONNX');
     * console.log(cached); // true or false
     * ```
     */
    static async is_cached(modelId, options = {}) {
        return is_cached(modelId, options);
    }

    /**
     * Checks if all files for a given model are already cached, with per-file detail.
     * Automatically determines which files are needed using get_files().
     * Optional files are listed too, and can remain uncached when `allCached` is `true`: for example,
     * `chat_template.jinja`, unless the model's processor requires it.
     *
     * @param {string} modelId - The model id
     * @param {RegistryOptions} [options] Loading and file-selection options.
     * @returns {Promise<import('./is_cached.js').CacheCheckResult>} Object with allCached boolean and files array with cache status
     *
     * **Example:**
     * ```javascript
     * const status = await ModelRegistry.is_cached_files('onnx-community/bert-base-uncased-ONNX');
     * console.log(status.allCached); // true or false
     * console.log(status.files); // [{ file: 'config.json', cached: true }, ...]
     * ```
     */
    static async is_cached_files(modelId, options = {}) {
        return is_cached_files(modelId, options);
    }

    /**
     * Quickly checks if all files for a specific pipeline task are cached by verifying
     * `config.json` is present, then confirming all required files are cached.
     * Returns a plain boolean — use `is_pipeline_cached_files` if you need per-file detail.
     *
     * @param {string} task - The pipeline task (e.g., "text-generation", "background-removal")
     * @param {string} modelId - The model id
     * @param {Omit<RegistryOptions, 'include_tokenizer'|'include_processor'>} [options] Loading and task-specific file-selection options.
     * @returns {Promise<boolean>} Whether all required files are cached
     *
     * **Example:**
     * ```javascript
     * const cached = await ModelRegistry.is_pipeline_cached('text-generation', 'onnx-community/gpt2-ONNX');
     * console.log(cached); // true or false
     * ```
     */
    static async is_pipeline_cached(task, modelId, options = {}) {
        return is_pipeline_cached(task, modelId, options);
    }

    /**
     * Checks if all files for a specific pipeline task are already cached, with per-file detail.
     * Automatically determines which components are needed based on the task.
     * Optional files are listed too, and can remain uncached when `allCached` is `true`: for example,
     * `chat_template.jinja`, unless the model's processor requires it.
     *
     * @param {string} task - The pipeline task (e.g., "text-generation", "background-removal")
     * @param {string} modelId - The model id
     * @param {Omit<RegistryOptions, 'include_tokenizer'|'include_processor'>} [options] Loading and task-specific file-selection options.
     * @returns {Promise<import('./is_cached.js').CacheCheckResult>} Object with allCached boolean and files array with cache status
     *
     * **Example:**
     * ```javascript
     * const status = await ModelRegistry.is_pipeline_cached_files('text-generation', 'onnx-community/gpt2-ONNX');
     * console.log(status.allCached); // true or false
     * console.log(status.files); // [{ file: 'config.json', cached: true }, ...]
     * ```
     */
    static async is_pipeline_cached_files(task, modelId, options = {}) {
        return is_pipeline_cached_files(task, modelId, options);
    }

    /**
     * Get metadata for a specific file without downloading it.
     *
     * @param {string} path_or_repo_id - Model id or path
     * @param {string} filename - The file name
     * @param {RegistryLoadingOptions} [options] Discovery options (no progress callbacks).
     * @returns {Promise<{exists: boolean, size?: number, contentType?: string, fromCache?: boolean}>} File metadata. `exists: false` means the file was not found.
     * @throws {import('../hub/utils.js').ModelFileNotFoundError} If the file is missing or inaccessible. The Hub returns 401 for nonexistent repositories.
     * @throws {Error} On network or server failures.
     *
     * **Example:**
     * ```javascript
     * const metadata = await ModelRegistry.get_file_metadata('onnx-community/gpt2-ONNX', 'config.json');
     * console.log(metadata.exists, metadata.size); // true, 665
     * ```
     */
    static async get_file_metadata(path_or_repo_id, filename, options = {}) {
        return get_file_metadata(path_or_repo_id, filename, options);
    }

    /**
     * Clears all cached files for a given model.
     * Automatically determines which files are needed and removes them from the cache.
     *
     * @param {string} modelId - The model id (e.g., "onnx-community/gpt2-ONNX")
     * @param {RegistryOptions} [options] Loading and file-selection options.
     * @returns {Promise<import('./clear_cache.js').CacheClearResult>} Object with deletion statistics and file status
     *
     * **Example:**
     * ```javascript
     * const result = await ModelRegistry.clear_cache('onnx-community/bert-base-uncased-ONNX');
     * console.log(`Deleted ${result.filesDeleted} of ${result.filesCached} cached files`);
     * ```
     */
    static async clear_cache(modelId, options = {}) {
        return clear_cache(modelId, options);
    }

    /**
     * Clears all cached files for a specific pipeline task.
     * Automatically determines which components are needed based on the task.
     *
     * @param {string} task - The pipeline task (e.g., "text-generation", "image-classification")
     * @param {string} modelId - The model id (e.g., "onnx-community/gpt2-ONNX")
     * @param {Omit<RegistryOptions, 'include_tokenizer'|'include_processor'>} [options] Loading and task-specific file-selection options.
     * @returns {Promise<import('./clear_cache.js').CacheClearResult>} Object with deletion statistics and file status
     *
     * **Example:**
     * ```javascript
     * const result = await ModelRegistry.clear_pipeline_cache('text-generation', 'onnx-community/gpt2-ONNX');
     * console.log(`Deleted ${result.filesDeleted} of ${result.filesCached} cached files`);
     * ```
     */
    static async clear_pipeline_cache(task, modelId, options = {}) {
        return clear_pipeline_cache(task, modelId, options);
    }
}
