import { get_file_metadata } from './get_file_metadata.js';
import { readRegistryJSON } from '../hub.js';

/**
 * Returns the list of files that will be loaded for a tokenizer.
 * Automatically detects whether the model has tokenizer files.
 *
 * @param {string} modelId The model id to check for tokenizer files
 * @param {import('./ModelRegistry.js').RegistryLoadingOptions} [options] Discovery options (no progress callbacks).
 * @returns {Promise<string[]>} An array of file names that will be loaded
 */
export async function get_tokenizer_files(modelId, options = {}) {
    if (!modelId) {
        throw new Error('modelId is required for get_tokenizer_files');
    }

    // Cohere's decoder prompt requires the root tokenizer even when inspecting an incomplete cache.
    if (
        options.config?.model_type === 'cohere_asr_v2' ||
        (await get_file_metadata(modelId, 'tokenizer_config.json', options)).exists ||
        (!options.config &&
            (await readRegistryJSON(modelId, 'config.json', options, true))?.model_type === 'cohere_asr_v2')
    ) {
        return ['tokenizer.json', 'tokenizer_config.json'];
    }

    return [];
}
