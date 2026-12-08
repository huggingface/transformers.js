import { IMAGE_PROCESSOR_NAME, PROCESSOR_NAME } from '../constants.js';
import { getModelJSON, readRegistryJSON } from '../hub.js';
import * as processors from '../../models/processors.js';
import { get_file_metadata } from './get_file_metadata.js';

function processorFiles(processorClass, includeOptional) {
    const processor = processors[processorClass];
    const files = [IMAGE_PROCESSOR_NAME];
    if (processor?.uses_processor_config) files.push(PROCESSOR_NAME);
    if (includeOptional && processor?.optional_files) files.push(...processor.optional_files);
    return files;
}

/** @internal Determine startup components and progress totals without a separate registry manifest download. */
export async function get_startup_processor_files(modelId, options, progress_callback) {
    if (options.config.model_type === 'cohere_asr_v2') return processorFiles('CohereAsrV2Processor', false);
    if (!(await get_file_metadata(modelId, IMAGE_PROCESSOR_NAME, options)).exists) return [];
    if (!progress_callback) return [IMAGE_PROCESSOR_NAME];
    // The same scoped loader supplies these bytes to AutoProcessor during construction.
    const manifest = await getModelJSON(modelId, IMAGE_PROCESSOR_NAME, true, { ...options, progress_callback });
    return processorFiles(manifest.processor_class, false);
}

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

    // Cohere requires its processor even if its manifest is missing locally.
    let processorClass = 'CohereAsrV2Processor';
    if (options.config?.model_type !== 'cohere_asr_v2') {
        const manifest = await readRegistryJSON(modelId, IMAGE_PROCESSOR_NAME, options, true);
        if (manifest !== null) {
            processorClass = manifest.processor_class;
        } else {
            // Standalone processor discovery may not have a model config yet.
            const config = options.config ?? (await readRegistryJSON(modelId, 'config.json', options, true));
            if (config?.model_type !== 'cohere_asr_v2') return [];
        }
    }
    return processorFiles(processorClass, options.include_optional_files !== false);
}
