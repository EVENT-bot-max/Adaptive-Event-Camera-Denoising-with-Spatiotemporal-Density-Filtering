import numpy as np
import cupy as cp
import pandas as pd
import argparse
import os
import time


def estimate_time_window(events, percentile=95):
    """Estimate an appropriate time window (dt) based on event timestamp differences."""
    if len(events) == 0:
        return 1000.0
    timestamps = cp.asnumpy(events[:, -1])
    sorted_ts = np.sort(timestamps)
    diffs = np.diff(sorted_ts)
    dt = np.percentile(diffs, percentile)
    return max(dt, 500.0)


def normalize_events(events, batch_size=1000000):
    """Normalize event timestamps to match spatial coordinate scale with batch processing."""
    if len(events) == 0:
        return events, 1.0
    print(f"Events shape: {events.shape}")
    events = events.astype(cp.float64)
    t_max = 0.0
    max_x, max_y = 0.0, 0.0

    for i in range(0, len(events), batch_size):
        batch = events[i:i + batch_size]
        t_max = max(t_max, cp.max(batch[:, -1]).get() if len(batch) > 0 else 0.0)
        max_x = max(max_x, cp.max(batch[:, 0]).get() if len(batch) > 0 else 0.0)
        max_y = max(max_y, cp.max(batch[:, 1]).get() if len(batch) > 0 else 0.0)

    if t_max > 0:
        t_scale = max(max_x, max_y) / t_max
        for i in range(0, len(events), batch_size):
            batch = events[i:i + batch_size]
            batch[:, -1] *= t_scale
            cp.copyto(events[i:i + batch_size], batch)
    else:
        t_scale = 1.0
    return events, t_scale


def compute_adaptive_threshold(neighbor_counts, base_threshold=5):
    """Compute adaptive threshold based on local density for a batch."""
    thresholds = cp.full(neighbor_counts.shape, base_threshold, dtype=cp.float32)
    density = neighbor_counts
    thresholds = cp.maximum(thresholds, cp.minimum(base_threshold + density // 100, 12))
    return thresholds


def event_density_filter(events, L=5, dt=1000, base_threshold=5, batch_size=60000, block_size=5000, iterations=2):
    """Filter event camera data with adaptive threshold and block-wise broadcasting, multiple iterations."""
    if len(events) == 0:
        return cp.zeros((0, events.shape[1]), dtype=cp.float32)
    if events.shape[1] not in [3, 4]:
        raise ValueError("Events array must have 3 columns [x, y, t] or 4 columns [x, y, p, t]")

    filtered_events = events.astype(cp.float32)
    for _ in range(iterations):
        filter_cols = [0, 1, -1]  # x, y, t
        events_for_filter = filtered_events[:, filter_cols]
        order = cp.asnumpy(cp.argsort(events_for_filter[:, 2]))
        filtered_events = filtered_events[order]
        events_for_filter = events_for_filter[order]

        half_L = L // 2
        t_max_spatial = cp.max(events_for_filter[:, 2]) / cp.max(events_for_filter[:, 0]) if cp.max(events_for_filter[:, 0]) > 0 else 1.0
        radius = max(half_L, dt * t_max_spatial)

        result_events = cp.zeros((0, filtered_events.shape[1]), dtype=cp.float32)
        for i in range(0, len(events_for_filter), batch_size):
            batch = events_for_filter[i:i + batch_size]
            batch_events = filtered_events[i:i + batch_size]
            mask = cp.zeros(len(batch), dtype=bool)

            for j in range(0, len(batch), block_size):
                j_end = min(j + block_size, len(batch))
                block = batch[j:j_end]
                x0s, y0s, t0s = block[:, 0], block[:, 1], block[:, 2]

                dx = batch[:, None, 0] - x0s[None, :]
                dy = batch[:, None, 1] - y0s[None, :]
                dt_diff = batch[:, None, 2] - t0s[None, :]

                spatial_dist_sq = dx ** 2 + dy ** 2
                temporal_dist_sq = dt_diff ** 2

                sigma_s = L / 2.0
                sigma_t = dt / 2.0

                weights = cp.exp(-spatial_dist_sq / (2 * sigma_s ** 2) - temporal_dist_sq / (2 * sigma_t ** 2))

                spatial_mask = spatial_dist_sq <= (L / 2) ** 2
                temporal_mask = (dt_diff < 0) & (cp.abs(dt_diff) <= dt)
                valid_mask = spatial_mask & temporal_mask

                weights *= valid_mask
                neighbor_counts = cp.sum(weights, axis=0)

                thresholds = compute_adaptive_threshold(neighbor_counts, base_threshold)

                for k in range(len(block)):
                    idx = j + k
                    if neighbor_counts[k] < thresholds[k]:
                        continue
                    x_min, x_max = cp.floor(x0s[k] - half_L).get(), cp.ceil(x0s[k] + half_L).get()
                    y_min, y_max = cp.floor(y0s[k] - half_L).get(), cp.ceil(y0s[k] + half_L).get()
                    neighbors = batch[valid_mask[:, k]]

                    hist, _, _ = cp.histogram2d(
                        neighbors[:, 0], neighbors[:, 1],
                        bins=(cp.arange(x_min, x_max + 1), cp.arange(y_min, y_max + 1))
                    )
                    if cp.sum(hist) < thresholds[k]:
                        continue
                    P = cp.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]])
                    center = hist[half_L-1:half_L+2, half_L-1:half_L+2] if hist.shape[0] >= 3 else cp.zeros((3, 3))
                    if center.shape == P.shape and cp.sum(P * center) == 0:
                        continue
                    mask[idx] = True

            filtered_batch = batch_events[mask]
            if len(filtered_batch) > 0:
                result_events = cp.concatenate((result_events, filtered_batch))
        filtered_events = result_events

    return filtered_events


def event_density_filter_with_polarity(events, L=5, dt=10000, base_threshold=5, batch_size=20000, block_size=5000, iterations=2):
    """Filter event camera data by polarity groups (p=0 and p=1) with multiple iterations."""
    if len(events) == 0:
        return cp.zeros((0, events.shape[1]), dtype=cp.float32)
    if events.shape[1] != 4:
        raise ValueError("Events array must have 4 columns [x, y, p, t] for polarity-based filtering")

    events_p0 = events[events[:, 2] == 0].astype(cp.float32)
    events_p1 = events[events[:, 2] == 1].astype(cp.float32)
    filtered_p0 = event_density_filter(events_p0, L, dt, base_threshold, batch_size, block_size, iterations)
    filtered_p1 = event_density_filter(events_p1, L, dt, base_threshold, batch_size, block_size, iterations)
    if len(filtered_p0) == 0 and len(filtered_p1) == 0:
        return cp.zeros((0, events.shape[1]), dtype=cp.float32)
    elif len(filtered_p0) == 0:
        return filtered_p1
    elif len(filtered_p1) == 0:
        return filtered_p0
    else:
        return cp.vstack((filtered_p0, filtered_p1))


def print_timing_report(stats):
    print("\n========== Timing Report ==========")
    print(f"Original event count        : {stats['original_count']}")
    print(f"Final filtered event count  : {stats['final_count']}")
    print("-----------------------------------")
    print(f"Load CSV time               : {stats['load_time']:.4f} s")
    print(f"Normalization time          : {stats['normalize_time']:.4f} s")
    print(f"Density filter time         : {stats['density_time']:.4f} s")
    print(f"Save CSV time               : {stats['save_time']:.4f} s")
    print("-----------------------------------")
    print(f"Total runtime               : {stats['total_time']:.4f} s")
    if stats['total_time'] > 0:
        print(f"Throughput                  : {stats['original_count'] / stats['total_time']:.2f} events/s")
    print("===================================\n")


def main():
    """Main function for event camera denoising and CSV output with GPU acceleration."""
    total_start = time.perf_counter()

    parser = argparse.ArgumentParser(description="Event Camera Denoising with GPU Acceleration")
    parser.add_argument("input_csv", type=str, help="Path to input CSV (x, y, p, t or x, y, t)")
    parser.add_argument("output_csv", type=str, help="Path to save filtered events CSV")
    parser.add_argument("--L", type=int, default=5, help="Spatial window size")
    parser.add_argument("--dt", type=float, default=None, help="Time window size (auto if None)")
    parser.add_argument("--base-threshold", type=int, default=5, help="Base density threshold")
    args = parser.parse_args()

    stats = {
        "original_count": 0,
        "final_count": 0,
        "load_time": 0.0,
        "normalize_time": 0.0,
        "density_time": 0.0,
        "save_time": 0.0,
        "total_time": 0.0,
    }

    if not os.path.exists(args.input_csv):
        raise FileNotFoundError(f"Input file {args.input_csv} does not exist")

    print("Loading event data...")
    t0 = time.perf_counter()
    df = pd.read_csv(args.input_csv, header=None)
    stats["load_time"] = time.perf_counter() - t0

    if df.shape[1] not in [3, 4]:
        raise ValueError("Input CSV must have 3 columns [x, y, t] or 4 columns [x, y, p, t]")
    if df.shape[0] == 0:
        raise ValueError("Input CSV is empty. No events to process.")
    if df.shape[1] == 4:
        df.columns = ["x", "y", "p", "t"]
        events = cp.array(df[["x", "y", "p", "t"]].to_numpy()).astype(cp.float32)
        has_polarity = True
    else:
        df.columns = ["x", "y", "t"]
        events = cp.array(df[["x", "y", "t"]].to_numpy()).astype(cp.float32)
        has_polarity = False

    stats["original_count"] = len(events)

    if not np.all(df.notna()):
        raise ValueError("Input CSV contains missing values")

    print("Normalizing event timestamps...")
    t0 = time.perf_counter()
    events, t_scale = normalize_events(events)

    if args.dt is None:
        args.dt = estimate_time_window(events)
        print(f"Estimated time window: dt={args.dt:.2f}")

    stats["normalize_time"] = time.perf_counter() - t0

    print("Filtering events on GPU...")
    t0 = time.perf_counter()
    if has_polarity:
        filtered_events = event_density_filter_with_polarity(events, L=args.L, dt=args.dt, base_threshold=args.base_threshold)
    else:
        filtered_events = event_density_filter(events, L=args.L, dt=args.dt, base_threshold=args.base_threshold)

    cp.cuda.Stream.null.synchronize()
    stats["density_time"] = time.perf_counter() - t0

    if len(filtered_events) == 0:
        print("Warning: No events remain after filtering. Try reducing threshold or dt.")
        stats["final_count"] = 0
        stats["total_time"] = time.perf_counter() - total_start
        print_timing_report(stats)
        return

    if t_scale != 1.0:
        filtered_events[:, -1] /= t_scale

    filtered_events = cp.asnumpy(filtered_events.astype(np.int64))
    stats["final_count"] = len(filtered_events)

    print(f"Saving filtered events to {args.output_csv}")
    t0 = time.perf_counter()
    if has_polarity:
        pd.DataFrame(filtered_events, columns=["x", "y", "p", "t"]).to_csv(args.output_csv, index=False, header=False)
    else:
        pd.DataFrame(filtered_events, columns=["x", "y", "t"]).to_csv(args.output_csv, index=False, header=False)
    stats["save_time"] = time.perf_counter() - t0

    stats["total_time"] = time.perf_counter() - total_start

    print_timing_report(stats)


if __name__ == "__main__":
    main()