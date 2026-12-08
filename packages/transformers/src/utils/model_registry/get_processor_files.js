import { IMAGE_PROCESSOR_NAME, PROCESSOR_NAME } from '../constants.js';
import { getModelJSON } from '../hub.js';
import * as processors from '../../models/processors.js';
import { get_file_metadata } from './get_file_metadata.js';

/**
 * Returns the list of processor files that will be loaded for a model.
 * Auto-detects if the model has a processor by checking if preprocessor_config.json exists.
 *
 * @param {string} modelId The model id (e.g., "Xenova/detr-resnet-50")
 * @param {import('./ModelRegistry.js').RegistryProcessorOptions} [options] Discovery options (no progress callbacks).
 * @returns {Promise<string[]>} Array of processor file names (empty if no processor)
 */
export async function get_processor_files(modelId, options = {}) {
    if (!modelId) {
        throw new Error('modelId is required');
    }

    // Check if preprocessor_config.json exists
    const metadata = await get_file_metadata(modelId, IMAGE_PROCESSOR_NAME, options);

    if (!metadata.exists) return [];

    const { processor_class } = await getModelJSON(modelId, IMAGE_PROCESSOR_NAME, true, options);
    const processor = processors[processor_class];
    const files = [IMAGE_PROCESSOR_NAME];
    if (processor?.uses_processor_config) files.push(PROCESSOR_NAME);
    if (options.include_optional_files !== false && processor?.optional_files) files.push(...processor.optional_files);
    return files;
}
