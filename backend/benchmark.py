import numpy as np
from backend.harness import harness

def run_latency_benchmark(num_runs: int = 100):
    latencies = []
    dummy_audio = b"RIFF_WAVE_MOCK_BYTES"

    print(f"Running latency profiling harness across {num_runs} test cycles...")
    for _ in range(num_runs):
        result = harness.execute_pipeline(dummy_audio)
        latencies.append(result["total_latency_ms"])

    p50 = np.percentile(latencies, 50)
    p70 = np.percentile(latencies, 70)
    p100 = np.percentile(latencies, 100)

    print("\n========================================")
    print("      HH GOA 2026 LATENCY ANALYTICS     ")
    print("========================================")
    print(f"Total Test Iterations : {num_runs}")
    print(f"P50 Latency           : {p50:.2f} ms")
    print(f"P70 Latency           : {p70:.2f} ms")
    print(f"P100 (Max Spike)      : {p100:.2f} ms")
    print("========================================")
    
    return {"p50": p50, "p70": p70, "p100": p100}

if __name__ == "__main__":
    run_latency_benchmark()