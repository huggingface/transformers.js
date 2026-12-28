import { FeatureExtractor, validate_audio_inputs } from '../../feature_extraction_utils.js';
import { Tensor } from '../../utils/tensor.js';
import { mel_filter_bank, spectrogram, window_function } from '../../utils/audio.js';

/**
 * Feature extractor for SenseVoice, matching the FunASR `WavFrontend`:
 * a Kaldi-compatible log-Mel filter bank, followed by low frame rate (LFR) stacking
 * and global CMVN (`(x + cmvn_shift) * cmvn_scale`, from `am.mvn`).
 */
export class SenseVoiceFeatureExtractor extends FeatureExtractor {
    constructor(config) {
        super(config);

        const sampling_rate = this.config.sampling_rate;
        this.frame_length = Math.round((sampling_rate * this.config.frame_length) / 1000);
        this.hop_length = Math.round((sampling_rate * this.config.frame_shift) / 1000);

        // Kaldi rounds the FFT size up to the next power of two.
        this.fft_length = 2 ** Math.ceil(Math.log2(this.frame_length));

        this.mel_filters = mel_filter_bank(
            Math.floor(this.fft_length / 2) + 1, // num_frequency_bins
            this.config.num_mel_bins, // num_mel_filters
            20, // min_frequency
            Math.floor(sampling_rate / 2), // max_frequency
            sampling_rate, // sampling_rate
            null, // norm
            'kaldi', // mel_scale
            true, // triangularize_in_mel_space
        );

        this.window = window_function(this.frame_length, this.config.window_type ?? 'hamming', {
            periodic: false,
        });

        this.cmvn_shift = Float32Array.from(this.config.cmvn_shift);
        this.cmvn_scale = Float32Array.from(this.config.cmvn_scale);
    }

    /**
     * Computes the Kaldi-compatible log-Mel filter bank of the provided audio waveform.
     * @param {Float32Array|Float64Array} waveform The audio waveform to process.
     * @returns {Promise<Tensor>} The log-Mel filter bank, of shape `[num_frames, num_mel_bins]`.
     */
    async _extract_fbank_features(waveform) {
        // Kaldi compliance: 16-bit signed integers
        // 32768 == 2 ** 15
        waveform = waveform.map((/** @type {number} */ x) => x * 32768);

        return spectrogram(
            waveform,
            this.window, // window
            this.frame_length, // frame_length
            this.hop_length, // hop_length
            {
                fft_length: this.fft_length,
                power: 2.0,
                center: false,
                preemphasis: 0.97,
                mel_filters: this.mel_filters,
                log_mel: 'log',
                mel_floor: 1.192092955078125e-7,
                remove_dc_offset: true,
                transpose: true,
            },
        );
    }

    /**
     * Stacks `lfr_m` consecutive frames with a hop of `lfr_n` frames, then applies CMVN.
     * The sequence is padded on the left with `(lfr_m - 1) / 2` copies of the first frame,
     * and on the right with copies of the last frame.
     * @param {Tensor} fbank The filter bank features, of shape `[num_frames, num_mel_bins]`.
     * @returns {Tensor} The stacked and normalized features, of shape `[ceil(num_frames / lfr_n), num_mel_bins * lfr_m]`.
     */
    _apply_lfr_cmvn(fbank) {
        const { lfr_m, lfr_n } = this.config;
        const [num_frames, num_mel_bins] = fbank.dims;
        const data = /** @type {Float32Array} */ (fbank.data);

        const left_padding = Math.floor((lfr_m - 1) / 2);
        const num_lfr_frames = Math.ceil(num_frames / lfr_n);
        const feature_size = num_mel_bins * lfr_m;

        const output = new Float32Array(num_lfr_frames * feature_size);
        for (let i = 0; i < num_lfr_frames; ++i) {
            for (let j = 0; j < lfr_m; ++j) {
                // Index into the padded sequence, mapped back to the source frame.
                const src = Math.min(Math.max(i * lfr_n + j - left_padding, 0), num_frames - 1);
                const out_offset = i * feature_size + j * num_mel_bins;
                const src_offset = src * num_mel_bins;
                for (let k = 0; k < num_mel_bins; ++k) {
                    const c = j * num_mel_bins + k;
                    output[out_offset + k] = (data[src_offset + k] + this.cmvn_shift[c]) * this.cmvn_scale[c];
                }
            }
        }
        return new Tensor('float32', output, [num_lfr_frames, feature_size]);
    }

    /**
     * Asynchronously extracts features from a given audio using the provided configuration.
     * @param {Float32Array|Float64Array} audio The audio data as a Float32Array/Float64Array.
     * @returns {Promise<{ input_features: Tensor; attention_mask: Tensor; }>} A Promise resolving to an object containing the extracted input features and attention mask as Tensors.
     */
    async _call(audio) {
        validate_audio_inputs(audio, 'SenseVoiceFeatureExtractor');
        if (audio.length < this.frame_length) {
            // Kaldi fbank (`snip_edges`) yields no frames for audio shorter than one window.
            throw new Error(
                `Audio is too short: got ${audio.length} samples, but at least ${this.frame_length} ` +
                    `(${this.config.frame_length} ms at ${this.config.sampling_rate} Hz) are required.`,
            );
        }

        const fbank = await this._extract_fbank_features(audio);
        const features = this._apply_lfr_cmvn(fbank);

        const num_frames = features.dims[0];
        return {
            input_features: features.unsqueeze_(0),
            attention_mask: new Tensor('int64', new BigInt64Array(num_frames).fill(1n), [1, num_frames]),
        };
    }
}
