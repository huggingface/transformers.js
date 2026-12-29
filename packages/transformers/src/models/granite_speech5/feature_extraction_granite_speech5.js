import { FeatureExtractor, validate_audio_inputs } from '../../feature_extraction_utils.js';
import { mel_filter_bank, spectrogram, window_function } from '../../utils/audio.js';
import { max } from '../../utils/maths.js';
import { Tensor } from '../../utils/tensor.js';

// Hardcoded in the model architecture: pairs of consecutive frames are stacked.
const FRAME_STACKING = 2;

export class GraniteSpeech5FeatureExtractor extends FeatureExtractor {
    constructor(config) {
        super(config);

        const { n_fft, win_length, num_mel_bins, sampling_rate } = this.config;

        // torchaudio uses the HTK mel scale with no norm by default
        this.mel_filters = mel_filter_bank(
            Math.floor(1 + n_fft / 2), // num_frequency_bins
            num_mel_bins, // num_mel_filters
            0, // min_frequency
            sampling_rate / 2, // max_frequency
            sampling_rate, // sampling_rate
            null, // norm
            'htk', // mel_scale
        );

        // torchaudio center-pads the window when win_length < n_fft
        this.window = new Float64Array(n_fft);
        this.window.set(window_function(win_length, 'hann'), Math.floor((n_fft - win_length) / 2));
    }

    /**
     * Computes the stacked log-mel and delta features of the provided audio waveform.
     * @param {Float32Array|Float64Array} audio The audio waveform.
     * @returns {Promise<{ input_features: Tensor; attention_mask: Tensor; }>} The extracted features and attention mask.
     */
    async _call(audio) {
        validate_audio_inputs(audio, 'GraniteSpeech5FeatureExtractor');

        const { n_fft, hop_length, num_mel_bins, delta_win_length, logmel_floor_db } = this.config;

        const encoder_frames = Math.ceil(Math.floor(audio.length / hop_length) / FRAME_STACKING);
        const num_frames = encoder_frames * FRAME_STACKING;

        // Right-pad the waveform so that the last pair of frames is filled rather than dropped
        const min_length = (num_frames - 1) * hop_length + 1;
        if (audio.length < min_length) {
            const padded = new Float32Array(min_length);
            padded.set(audio);
            audio = padded;
        }

        const mel = await spectrogram(audio, this.window, n_fft, hop_length, {
            power: 2.0,
            mel_filters: this.mel_filters,
            log_mel: 'log10',
            transpose: true, // [num_frames, num_mel_bins]
            max_num_frames: num_frames,
        });

        const logmel = /** @type {Float32Array} */ (mel.data);
        const floor = max(logmel)[0] - logmel_floor_db;
        for (let i = 0; i < logmel.length; ++i) {
            logmel[i] = Math.max(logmel[i], floor) / 4 + 1;
        }

        // Each frame is [logmel, delta], where delta is the regression slope over neighbouring frames,
        // replicating the first and last frames (equivalent to `torchaudio.functional.compute_deltas`).
        const n = Math.floor((delta_win_length - 1) / 2);
        const denominator = (n * (n + 1) * (2 * n + 1)) / 3;
        const data = new Float32Array(2 * logmel.length);
        for (let t = 0; t < num_frames; ++t) {
            const offset = t * num_mel_bins;
            data.set(logmel.subarray(offset, offset + num_mel_bins), 2 * offset);

            for (let j = 0; j < num_mel_bins; ++j) {
                let sum = 0;
                for (let k = 1; k <= n; ++k) {
                    const next = Math.min(t + k, num_frames - 1) * num_mel_bins + j;
                    const prev = Math.max(t - k, 0) * num_mel_bins + j;
                    sum += k * (logmel[next] - logmel[prev]);
                }
                data[2 * offset + num_mel_bins + j] = sum / denominator;
            }
        }

        return {
            input_features: new Tensor('float32', data, [1, encoder_frames, 2 * FRAME_STACKING * num_mel_bins]),
            attention_mask: new Tensor('int64', new BigInt64Array(encoder_frames).fill(1n), [1, encoder_frames]),
        };
    }
}
