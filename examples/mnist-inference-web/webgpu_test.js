// Build from examples/mnist-inference-web with wasm-pack for each backend:
//   wasm-pack build --target web --out-dir pkg/flex --no-default-features --features flex
//   wasm-pack build --target web --out-dir pkg/wgpu --no-default-features --features wgpu
//   deno test --unstable-webgpu --allow-read=pkg webgpu_test.js
import { ok as assert, strictEqual } from "node:assert/strict";
import initFlex, { Mnist as Flex } from "./pkg/flex/mnist_inference_web.js";
import initWgpu, { Mnist as Wgpu } from "./pkg/wgpu/mnist_inference_web.js";

Deno.test("WebGPU MNIST inference matches Flex across consecutive inputs", async () => {
  assert(await navigator.gpu?.requestAdapter(), "No WebGPU adapter available");
  await initFlex({
    module_or_path: await Deno.readFile("pkg/flex/mnist_inference_web_bg.wasm"),
  });
  await initWgpu({
    module_or_path: await Deno.readFile("pkg/wgpu/mnist_inference_web_bg.wasm"),
  });

  const reference = new Flex();
  const model = new Wgpu();
  try {
    // Reuse the model with distinct digits to catch stale GPU readbacks.
    const ring = new Float32Array(28 * 28);
    for (let row = 0; row < 28; row++) {
      for (let col = 0; col < 28; col++) {
        const radius = Math.hypot(row - 14, col - 14);
        if (Math.abs(radius - 8) < 1.5) ring[row * 28 + col] = 255;
      }
    }
    const stroke = new Float32Array(28 * 28);
    for (let row = 4; row < 24; row++) {
      stroke.fill(255, row * 28 + 13, row * 28 + 16);
    }
    for (const image of [ring, stroke]) {
      const expected = await reference.inference(image);
      const actual = await model.inference(image);
      strictEqual(actual.length, 10);
      for (const [digit, probability] of actual.entries()) {
        // Different reduction orders can introduce small floating-point differences.
        assert(
          Math.abs(probability - expected[digit]) < 1e-3,
          `Digit ${digit}: WebGPU ${probability}, Flex ${expected[digit]}`,
        );
      }
    }
  } finally {
    model.free();
    reference.free();
  }
});
