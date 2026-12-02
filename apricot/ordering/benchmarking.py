import time

from .solver import cost_sigma, solve


def benchmark_pipeline(
    vars: list[str], factor_scopes: list[list[str]], weights=None, runs=20
):
    print("Variables:", vars)
    print("Factors:", factor_scopes)

    def run_case(desc, **kwargs):
        best = float("inf")
        best_order = None
        total_time = 0.0
        for _ in range(runs):
            start_time = time.time()
            order = solve(vars, factor_scopes, weights, **kwargs)
            c = cost_sigma(order, factor_scopes, weights)
            elapsed = time.time() - start_time
            total_time += elapsed
            if c < best:
                best_order, best_cost = order, c
        avg_time = total_time / runs
        print(
            f"{desc:40s} best cost = {best_cost}  //  avg time = {avg_time:.4f}s  //  order = {best_order}"
        )

    print("\n=== Comparison (runs = {runs}) ===")

    run_case("Random only", use_spectral=False, use_greedy=False, use_local=False)

    run_case("Spectral only", use_spectral=True, use_greedy=False, use_local=False)

    run_case("Spectral + greedy", use_spectral=True, use_greedy=True, use_local=False)

    run_case(
        "Spectral + greedy + local", use_spectral=True, use_greedy=True, use_local=True
    )

    run_case(
        "Random + greedy + local", use_spectral=False, use_greedy=True, use_local=True
    )

    run_case("Spectral + local", use_spectral=True, use_greedy=False, use_local=True)
