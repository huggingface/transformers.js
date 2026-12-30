import { jest } from "@jest/globals";

// `RawImage` chooses between the canvas API and sharp when the module is loaded, and
// `apis` is frozen, so the browser path has to be selected by mocking the module.
jest.unstable_mockModule("../../src/env.js", () => ({
  env: { logLevel: undefined },
  apis: { IS_WEB_ENV: true },
  LogLevel: { WARNING: 30 },
}));

// Not used by the canvas path. Mocked so that the test does not load the ONNX runtime.
jest.unstable_mockModule("../../src/utils/hub.js", () => ({ getFile: jest.fn() }));
jest.unstable_mockModule("../../src/utils/tensor.js", () => ({ Tensor: class {} }));

/**
 * Minimal stand-in for `OffscreenCanvas`. `drawImage` copies whole pixels without
 * resampling, so it only produces the right image for integer coordinates.
 */
const drawImage = jest.fn();
class Canvas {
  constructor(width, height) {
    this.width = width;
    this.height = height;
    this.data = new Uint8ClampedArray(4 * width * height);
  }
  getContext() {
    const canvas = this;
    return {
      putImageData: (image_data) => canvas.data.set(image_data.data),
      getImageData: (sx, sy, sw, sh) => ({ data: canvas.data.slice(), width: sw, height: sh }),
      drawImage(source, sx, sy, sw, sh, dx, dy, dw, dh) {
        drawImage(sx, sy, sw, sh, dx, dy, dw, dh);
        for (let y = 0; y < sh; ++y) {
          for (let x = 0; x < sw; ++x) {
            if (sx + x >= source.width || sy + y >= source.height || dx + x >= canvas.width || dy + y >= canvas.height) continue;
            const offset = 4 * ((sy + y) * source.width + sx + x);
            canvas.data.set(source.data.subarray(offset, offset + 4), 4 * ((dy + y) * canvas.width + dx + x));
          }
        }
      },
    };
  }
}
globalThis.self = globalThis;
globalThis.OffscreenCanvas = Canvas;
globalThis.ImageData = class {
  constructor(data, width, height) {
    Object.assign(this, { data, width, height });
  }
};

const { RawImage } = await import("../../src/utils/image.js");

describe("Image utilities (canvas)", () => {
  describe("center_crop", () => {
    // 5x3 grayscale image
    const PIXELS = [
      [0, 10, 20, 30, 40],
      [100, 110, 120, 130, 140],
      [200, 210, 220, 230, 240],
    ];
    const make_image = () => new RawImage(Uint8ClampedArray.from(PIXELS.flat()), 5, 3, 1);
    const to_rows = (image) => Array.from({ length: image.height }, (_, y) => Array.from(image.data.subarray(y * image.width, (y + 1) * image.width)));

    it("should crop whole pixels when the difference in size is odd", async () => {
      const cropped = await make_image().center_crop(4, 2);
      expect(drawImage).toHaveBeenCalledWith(0, 0, 4, 2, 0, 0, 4, 2);
      expect(cropped.size).toEqual([4, 2]);
      expect(to_rows(cropped)).toEqual([
        [0, 10, 20, 30],
        [100, 110, 120, 130],
      ]);
    });

    it("should pad by whole pixels when the difference in size is odd", async () => {
      const cropped = await make_image().center_crop(6, 4);
      expect(drawImage).toHaveBeenCalledWith(0, 0, 6, 4, 0, 0, 6, 4);
      expect(cropped.size).toEqual([6, 4]);
      expect(to_rows(cropped)).toEqual([
        [0, 10, 20, 30, 40, 0],
        [100, 110, 120, 130, 140, 0],
        [200, 210, 220, 230, 240, 0],
        [0, 0, 0, 0, 0, 0],
      ]);
    });

    it("should round a crop offset and a pad offset down in the same call", async () => {
      // Offsets of 1.5 on x (crop) and -1.5 on y (pad).
      const cropped = await make_image().center_crop(2, 6);
      expect(drawImage).toHaveBeenCalledWith(1, 0, 2, 6, 0, 1, 2, 6);
      expect(cropped.size).toEqual([2, 6]);
      expect(to_rows(cropped)).toEqual([
        [0, 0],
        [10, 20],
        [110, 120],
        [210, 220],
        [0, 0],
        [0, 0],
      ]);
    });

    it("should crop when the difference in size is even", async () => {
      const cropped = await make_image().center_crop(3, 1);
      expect(drawImage).toHaveBeenCalledWith(1, 1, 3, 1, 0, 0, 3, 1);
      expect(cropped.size).toEqual([3, 1]);
      expect(to_rows(cropped)).toEqual([[110, 120, 130]]);
    });
  });
});
