"""
Benchmarks inference latency, FPS, model size, and parameter count across:
  1. Custom lightweight CNN (Keras/.h5-equivalent .keras format)
  2. Custom lightweight CNN (TFLite, quantized)
  3. MobileNetV2 baseline (Keras)

All timings are measured on THIS machine's CPU (no GPU available in this
environment), single-image inference (batch size 1), averaged over many
runs after a warm-up period -- this is what matters for a real-time,
single-webcam-frame use case (batched throughput numbers would be
misleading for this application).

Usage: python src/benchmark.py
"""
import sys, os, time, json
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import tensorflow as tf

from configs import config

N_WARMUP = 10
N_RUNS = 100


def benchmark_keras_model(model_path, tag):
    model = tf.keras.models.load_model(model_path)
    dummy = np.random.rand(1, *config.IMG_SIZE, config.CHANNELS).astype(np.float32)

    for _ in range(N_WARMUP):
        model.predict(dummy, verbose=0)

    times = []
    for _ in range(N_RUNS):
        start = time.perf_counter()
        model.predict(dummy, verbose=0)
        times.append(time.perf_counter() - start)

    avg_ms = np.mean(times) * 1000
    size_kb = os.path.getsize(model_path) / 1024
    return {
        "tag": tag,
        "params": model.count_params(),
        "size_kb": round(size_kb, 1),
        "avg_inference_ms": round(avg_ms, 3),
        "fps": round(1000 / avg_ms, 1),
    }


def benchmark_tflite_model(tflite_path, tag):
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    dummy = np.random.rand(1, *config.IMG_SIZE, config.CHANNELS).astype(np.float32)

    for _ in range(N_WARMUP):
        interpreter.set_tensor(input_details[0]["index"], dummy)
        interpreter.invoke()

    times = []
    for _ in range(N_RUNS):
        start = time.perf_counter()
        interpreter.set_tensor(input_details[0]["index"], dummy)
        interpreter.invoke()
        _ = interpreter.get_tensor(output_details[0]["index"])
        times.append(time.perf_counter() - start)

    avg_ms = np.mean(times) * 1000
    size_kb = os.path.getsize(tflite_path) / 1024
    return {
        "tag": tag,
        "params": None,  # TFLite flatbuffer doesn't expose a simple param count
        "size_kb": round(size_kb, 1),
        "avg_inference_ms": round(avg_ms, 3),
        "fps": round(1000 / avg_ms, 1),
    }


def main():
    results = []
    results.append(benchmark_keras_model(config.CUSTOM_MODEL_PATH, "Custom CNN (Keras)"))
    results.append(benchmark_tflite_model(config.TFLITE_MODEL_PATH, "Custom CNN (TFLite quantized)"))
    if os.path.exists(config.MOBILENET_MODEL_PATH):
        results.append(benchmark_keras_model(config.MOBILENET_MODEL_PATH, "MobileNetV2 baseline (Keras)"))

    print(f"\n{'Model':<32} {'Params':>10} {'Size (KB)':>10} {'Latency (ms)':>13} {'FPS':>8}")
    print("-" * 78)
    for r in results:
        params_str = f"{r['params']:,}" if r["params"] is not None else "N/A"
        print(f"{r['tag']:<32} {params_str:>10} {r['size_kb']:>10} {r['avg_inference_ms']:>13} {r['fps']:>8}")

    out_path = os.path.join(config.RESULTS_DIR, "benchmark_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {out_path}")
    print(f"\nNOTE: benchmarked on this machine's CPU ({os.cpu_count()} logical cores), "
          f"single-image (batch=1) inference, {N_RUNS} runs after {N_WARMUP} warm-up calls. "
          f"Absolute numbers will differ on other hardware; report the ratio between models "
          f"as the more portable, meaningful comparison.")


if __name__ == "__main__":
    main()
