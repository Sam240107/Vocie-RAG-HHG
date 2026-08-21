import numpy as np
import json
from backend.harness import harness

def run_benchmark(num_runs: int = 100):
    latencies = []
    component_breakdowns = {
        "stt": [], "router": [], "retrieval": [], 
        "guardrails": [], "generation": [], "grounding": []
    }
    dummy_audio = b"RIFF_WAV_MOCK"

    print(f"Executing rigorous {num_runs}-query profiling harness...")
    for i in range(num_runs):
        # Alternate query inputs to test robustness
        override = "What is MSMARCO?" if i % 2 == 0 else "weather on mars"
        res = harness.execute(dummy_audio, text_override=override)
        
        latencies.append(res.latency_ms["total"])
        for k in component_breakdowns:
            if k in res.latency_ms:
                component_breakdowns[k].append(res.latency_ms[k])

    report = {
        "total_runs": num_runs,
        "p50_ms": float(np.percentile(latencies, 50)),
        "p70_ms": float(np.percentile(latencies, 70)),
        "p90_ms": float(np.percentile(latencies, 90)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "p99_ms": float(np.percentile(latencies, 99)),
        "p100_ms": float(np.percentile(latencies, 100)),
        "mean_ms": float(np.mean(latencies)),
        "min_ms": float(np.min(latencies)),
        "max_ms": float(np.max(latencies)),
        "components_mean": {k: float(np.mean(v)) if v else 0.0 for k, v in component_breakdowns.items()}
    }

    with open("benchmark_results.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\n==================================================")
    print("      HH GOA 2026 OFFICIAL BENCHMARK REPORT       ")
    print("==================================================")
    print(f"Sample Size : {num_runs} queries")
    print(f"P50 Latency : {report['p50_ms']:.2f} ms")
    print(f"P70 Latency : {report['p70_ms']:.2f} ms")
    print(f"P90 Latency : {report['p90_ms']:.2f} ms")
    print(f"P95 Latency : {report['p95_ms']:.2f} ms")
    print(f"P99 Latency : {report['p99_ms']:.2f} ms")
    print(f"P100 (Max)  : {report['p100_ms']:.2f} ms")
    print("==================================================")
    return report

if __name__ == "__main__":
    run_benchmark(100)