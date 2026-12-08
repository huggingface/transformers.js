import { get_tokenizer_files } from './get_tokenizer_files.js';
import { get_config, get_model_files } from './get_model_files.js';
import { get_processor_files } from './get_processor_files.js';

/**
 * Returns the list of files that will be loaded for a model based on its configuration.
 * Automatically detects which files are needed (tokenizer, processor, model files).
 *
 * @param {string} modelId The model id (e.g., "Xenova/llama-2-7b")
 * @param {import('./ModelRegistry.js').RegistryOptions} [options] Loading and file-selection options.
 * @param {typeof get_processor_files} [discoverProcessorFiles] Processor discovery used during pipeline startup.
 * @returns {Promise<string[]>} Array of file paths that will be loaded
 */
export async function get_files(modelId, options = {}, discoverProcessorFiles = get_processor_files) {
    const { include_tokenizer = true, include_processor = true } = options;
    const resolved = { ...options, config: await get_config(modelId, options) };
    const files = await get_model_files(modelId, resolved);

    if (include_tokenizer) {
        const tokenizerFiles = await get_tokenizer_files(modelId, resolved);
        files.push(...tokenizerFiles);
    }
    if (include_processor) {
        const processorFiles = await discoverProcessorFiles(modelId, resolved);
        files.push(...processorFiles);
    }

    return files;
}
