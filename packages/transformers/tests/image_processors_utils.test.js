import { ImageProcessor } from "../src/image_processors_utils.js";
import { RawImage } from "../src/utils/image.js";

describe("ImageProcessor resize", () => {
  it.each([
    ["landscape", 640, 480, [1066, 800]],
    ["portrait", 480, 640, [800, 1066]],
    ["square", 224, 224, [800, 800]],
    ["longest edge exceeds the cap", 1600, 400, [1333, 333]],
  ])("uses the shortest-edge target within the longest-edge limit (%s)", (_, width, height, expected) => {
    const size = { shortest_edge: 800, longest_edge: 1333 };
    const processor = new ImageProcessor({ size });
    const image = new RawImage(new Uint8ClampedArray(width * height), width, height, 1);

    expect(processor.get_resize_output_image_size(image, size)).toEqual(expected);
  });

  it.each([
    ["downscaling", 1280, 960],
    ["upscaling", 320, 240],
  ])("resizes to the longest edge when it is the only target (%s)", (_, width, height) => {
    const size = { longest_edge: 800 };
    const processor = new ImageProcessor({ size });
    const image = new RawImage(new Uint8ClampedArray(width * height), width, height, 1);

    expect(processor.get_resize_output_image_size(image, size)).toEqual([800, 600]);
  });
});
