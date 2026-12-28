import * as AllProcessors from '../../models/processors.js';
import { CHAT_TEMPLATE_NAME, IMAGE_PROCESSOR_NAME } from '../constants.js';
import { getModelJSON } from '../hub.js';
import { AssetLoadingContext } from '../hub/AssetLoadingContext.js';
import { get_files } from './get_files.js';
import { get_pipeline_files } from './get_pipeline_files.js';

/**
 * @typedef {Object} FileCacheStatus
 * @property {string} file - The file path
 * @property {boolean} cached - Whether the file is cached
 */

/**
 * @typedef {Object} CacheCheckResult
 * @property {boolean} allCached - Whether all required files are cached. Optional files can remain uncached when this is `true`.
 * @property {FileCacheStatus[]} files - Array of files with their cache status, including optional files
 */

/**
 * Whether the processor that `AutoProcessor` selects can't load without `chat_template.jinja`.
 * Only call this when `preprocessor_config.json` is cached, so that reading it doesn't download it.
 * @private
 * @param {string} modelId - The model id
 * @param {Object} options - Options including cache_dir
 * @returns {Promise<boolean>}
 */
async function processor_requires_chat_template(modelId, options) {
    const { processor_class } = await getModelJSON(modelId, IMAGE_PROCESSOR_NAME, true, options);
    return AllProcessors[processor_class]?.uses_chat_template_file ?? false;
}

/**
 * Internal helper to check cache status for a list of files
 * @private
 * @param {string} modelId - The model id
 * @param {string[]} files - List of file paths to check
 * @param {Object} options - Options including cache_dir
 * @returns {Promise<CacheCheckResult>}
 */
async function check_files_cache(modelId, files, options = {}) {
    const context = new AssetLoadingContext(options);
    const cache = await context.getCache();

    if (!cache) {
        const fileStatuses = files.map((filename) => ({ file: filename, cached: false }));
        // No cache available, all files considered not cached
        return { allCached: false, files: fileStatuses };
    }

    const get_status = async (filename) => {
        const resource = context.resolve(modelId, filename, cache);
        const cached = await context.match(cache, resource.cacheKeys);
        return { file: filename, cached: !!cached };
    };
    const fileStatuses = await Promise.all(files.map(get_status));

    // `chat_template.jinja` is optional for a tokenizer, which falls back to the template in
    // `tokenizer_config.json`, but some processors can't load without it.
    const chatTemplateRequired =
        fileStatuses.some((f) => f.file === IMAGE_PROCESSOR_NAME && f.cached) &&
        (await processor_requires_chat_template(modelId, options));
    if (chatTemplateRequired && !files.includes(CHAT_TEMPLATE_NAME)) {
        // Discovery leaves the file out when its existence can't be checked (e.g., offline).
        fileStatuses.push(await get_status(CHAT_TEMPLATE_NAME));
    }

    const allCached = fileStatuses.every((f) => f.cached || (f.file === CHAT_TEMPLATE_NAME && !chatTemplateRequired));
    return { allCached, files: fileStatuses };
}

/**
 * Internal helper to check whether a single file is cached.
 * @private
 * @param {string} modelId - The model id
 * @param {string} filename - The file path to check
 * @param {Object} options - Options including cache_dir
 * @returns {Promise<boolean>}
 */
async function is_file_cached(modelId, filename, options = {}) {
    const context = new AssetLoadingContext(options);
    const cache = await context.getCache();
    if (!cache) return false;
    return !!(await context.match(cache, context.resolve(modelId, filename, cache).cacheKeys));
}

/**
 * Quickly checks if a model is cached by verifying that `config.json` is present,
 * then confirming all required files are cached.
 * Returns a plain boolean — use `is_cached_files` if you need per-file detail.
 *
 * @param {string} modelId The model id (e.g., "Xenova/gpt2")
 * @param {Object} [options] Optional parameters
 * @param {string} [options.cache_dir] Custom cache directory
 * @param {string} [options.revision] Model revision (default: 'main')
 * @param {import('../../configs.js').PretrainedConfig} [options.config] Pre-loaded config
 * @param {import('../dtypes.js').DataType|Record<string, import('../dtypes.js').DataType>} [options.dtype] Override dtype
 * @param {import('../devices.js').DeviceType|Record<string, import('../devices.js').DeviceType>} [options.device] Override device
 * @returns {Promise<boolean>} Whether all required files are cached
 */
export async function is_cached(modelId, options = {}) {
    if (!modelId) {
        throw new Error('modelId is required');
    }

    // Fast early-exit: if config.json is missing we can expect the rest not to be cached too.
    if (!(await is_file_cached(modelId, 'config.json', options))) {
        return false;
    }

    const files = await get_files(modelId, options);
    const result = await check_files_cache(modelId, files, options);
    return result.allCached;
}

/**
 * Checks if all files for a given model are already cached, with per-file detail.
 * Automatically determines which files are needed using get_files().
 * Optional files are listed too, and can remain uncached when `allCached` is `true`.
 *
 * @param {string} modelId The model id (e.g., "Xenova/gpt2")
 * @param {Object} [options] Optional parameters
 * @param {string} [options.cache_dir] Custom cache directory
 * @param {string} [options.revision] Model revision (default: 'main')
 * @param {import('../../configs.js').PretrainedConfig} [options.config] Pre-loaded config
 * @param {import('../dtypes.js').DataType|Record<string, import('../dtypes.js').DataType>} [options.dtype] Override dtype
 * @param {import('../devices.js').DeviceType|Record<string, import('../devices.js').DeviceType>} [options.device] Override device
 * @returns {Promise<CacheCheckResult>} Object with allCached boolean and files array with cache status
 */
export async function is_cached_files(modelId, options = {}) {
    if (!modelId) {
        throw new Error('modelId is required');
    }

    const files = await get_files(modelId, options);
    return await check_files_cache(modelId, files, options);
}

/**
 * Quickly checks if all files for a specific pipeline task are cached by verifying
 * that `config.json` is present, then confirming all required files are cached.
 * Returns a plain boolean — use `is_pipeline_cached_files` if you need per-file detail.
 *
 * @param {string} task - The pipeline task (e.g., "text-generation", "image-classification")
 * @param {string} modelId - The model id (e.g., "Xenova/gpt2")
 * @param {Object} [options] - Optional parameters
 * @param {string} [options.cache_dir] - Custom cache directory
 * @param {string} [options.revision] - Model revision (default: 'main')
 * @param {import('../../configs.js').PretrainedConfig} [options.config] - Pre-loaded config
 * @param {import('../dtypes.js').DataType|Record<string, import('../dtypes.js').DataType>} [options.dtype] - Override dtype
 * @param {import('../devices.js').DeviceType|Record<string, import('../devices.js').DeviceType>} [options.device] - Override device
 * @returns {Promise<boolean>} Whether all required files are cached
 */
export async function is_pipeline_cached(task, modelId, options = {}) {
    if (!task) {
        throw new Error('task is required');
    }
    if (!modelId) {
        throw new Error('modelId is required');
    }

    // Fast early-exit: if config.json is missing we can expect the rest not to be cached too.
    if (!(await is_file_cached(modelId, 'config.json', options))) {
        return false;
    }

    const files = await get_pipeline_files(task, modelId, options);
    const result = await check_files_cache(modelId, files, options);
    return result.allCached;
}

/**
 * Checks if all files for a specific pipeline task are already cached, with per-file detail.
 * Automatically determines which components are needed based on the task.
 * Optional files are listed too, and can remain uncached when `allCached` is `true`.
 *
 * @param {string} task - The pipeline task (e.g., "text-generation", "image-classification")
 * @param {string} modelId - The model id (e.g., "Xenova/gpt2")
 * @param {Object} [options] - Optional parameters
 * @param {string} [options.cache_dir] - Custom cache directory
 * @param {string} [options.revision] - Model revision (default: 'main')
 * @param {import('../../configs.js').PretrainedConfig} [options.config] - Pre-loaded config
 * @param {import('../dtypes.js').DataType|Record<string, import('../dtypes.js').DataType>} [options.dtype] - Override dtype
 * @param {import('../devices.js').DeviceType|Record<string, import('../devices.js').DeviceType>} [options.device] - Override device
 * @returns {Promise<CacheCheckResult>} Object with allCached boolean and files array with cache status
 */
export async function is_pipeline_cached_files(task, modelId, options = {}) {
    if (!task) {
        throw new Error('task is required');
    }
    if (!modelId) {
        throw new Error('modelId is required');
    }

    const files = await get_pipeline_files(task, modelId, options);
    return await check_files_cache(modelId, files, options);
}
