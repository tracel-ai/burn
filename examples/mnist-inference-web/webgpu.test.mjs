// Build pkg/flex and pkg/wgpu as in .github/workflows/test-webgpu.yml.
// Serve this directory on localhost:8000 and run node --test webgpu.test.mjs.
import { ok, strictEqual } from "node:assert/strict";
import { test } from "node:test";
import { chromium } from "playwright-core";

test("WebGPU MNIST inference matches Flex across consecutive inputs", {
  timeout: 120_000,
}, async (t) => {
  const browser = await chromium.launch({
    channel: "chrome",
    // Use the bundled software adapter on runners without a physical GPU.
    args: ["--enable-unsafe-webgpu", "--use-angle=swiftshader"],
  });
  t.after(() => browser.close());
  const page = await browser.newPage();
  page.on("pageerror", (error) => console.error(error));
  await page.goto("http://127.0.0.1:8000/pkg/");
  const predictions = await page.evaluate(async () => {
    const flex = await import("./flex/mnist_inference_web.js");
    const wgpu = await import("./wgpu/mnist_inference_web.js");
    await Promise.all([flex.default(), wgpu.default()]);
    const reference = new flex.Mnist();
    const model = new wgpu.Mnist();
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
    const results = [];
    for (const image of [ring, stroke]) {
      const expected = await reference.inference(image);
      const actual = await model.inference(image);
      results.push({ expected, actual });
    }
    return results;
  });

  for (const [image, { expected, actual }] of predictions.entries()) {
    strictEqual(actual.length, 10);
    for (const [digit, probability] of actual.entries()) {
      // Different reduction orders can introduce small floating-point differences.
      ok(
        Math.abs(probability - expected[digit]) < 1e-3,
        `Image ${image}, digit ${digit}: WebGPU ${probability}, Flex ${
          expected[digit]
        }`,
      );
    }
  }
});
