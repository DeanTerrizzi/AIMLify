---
id: fault-tolerance
title: Fault Tolerance at Scale
summary: With thousands of GPUs, something breaks every few hours. Why failure rates add up; how often to checkpoint and what it costs; sharded, asynchronous and in-memory checkpoints; finding hangs and slow GPUs with robust statistics; silent data corruption; loss spikes; and training that shrinks and grows.
minutes: 26
xp: 120
tags: fault tolerance, checkpointing, reliability, stragglers, silent data corruption, distributed training
added: 0.5.0
---

A GPU in a well-run data centre might fail once every few years. A training run on 16,000 of them, with their hosts, network cards, switches and cables, fails every few hours. At that scale, recovering from failure is part of the training system, not an afterthought.

## Failures are routine

If parts fail independently and at random, their failure rates add. A job that needs all $n_i$ parts of each kind $i$, where a part of that kind has mean time between failures $\text{MTBF}_i$, fails this often:

$$\text{MTBF}_{\text{job}} = \frac{1}{\sum_i n_i / \text{MTBF}_i}$$

With $N$ identical parts that's simply $\text{MTBF}_{\text{part}}/N$. Meta's Llama 3 paper reports 466 interruptions during 54 days of pre-training on up to 16,384 GPUs:
- **47 were planned,** such as firmware upgrades.
- **419 were unexpected,** about one every three hours. Around 78% of these were confirmed or suspected hardware problems, and faulty GPUs and their memory were the largest group.
- **Automation handled almost all of them.** Significant manual intervention was needed only three times, and more than 90% of the time went on training.

One unexpected interruption every 3.1 hours across 16,384 GPUs means each GPU, with its share of the host and network, failed about once every 50,000 hours, nearly six years. Each part is reliable; there are just a great many of them.

Failures come in several kinds, and each needs different handling:
- **Crashes:** a process dies or a node disappears. These are easy to see.
- **Hangs:** one rank stops responding, and every collective waits for it.
- **Slowdowns:** one GPU runs slowly and holds back every synchronised step.
- **Silent data corruption:** the hardware returns wrong numbers and raises no error.
- **Loss spikes:** the model itself becomes unstable. This isn't hardware, but the response is similar.

## How often to checkpoint

The figure that matters is **goodput**: the share of wall-clock time spent on training progress that is kept. Three things eat into it. Writing a checkpoint stalls training for $\delta$ seconds. A failure throws away the work done since the last checkpoint, on average half an interval $\tau$. Restarting takes $R$ seconds. With a job MTBF of $M$, the wasted share is approximately:

$$\text{waste} \approx \frac{\delta}{\tau} + \frac{\tau/2 + R}{M}$$

Checkpointing often makes the first term large, and checkpointing rarely makes the second large. Setting the derivative to zero gives **Young's interval** (1974):

$$\tau^* = \sqrt{2\,\delta\,M}$$

At the optimum, checkpoints and lost work cost the same, $\sqrt{\delta/(2M)}$ each. Take a job interrupted every 3 hours whose checkpoints stall it for 30 seconds:
- **The interval:** $\sqrt{2 \times 30 \times 10{,}800} \approx 805$ seconds, about 13 minutes.
- **The cost:** checkpoints take 3.7% of the time and lost work another 3.7%. A 10-minute restart adds 5.6%, so 13% in all.
- **With faster checkpoints and restarts:** cut the stall to 2 seconds and the restart to 3 minutes. The interval drops to about 3.5 minutes and the waste falls below 4%.

The square root cuts both ways. Making checkpoints four times faster only halves the interval and halves the first two costs, and the restart cost doesn't change at all. The formula is a first-order approximation, and it slightly overstates the waste. The exercise checks it against a simulation.

## Making checkpoints cheap

To resume exactly, a checkpoint must hold the fp32 weights, the optimiser state, the step number, the learning rate schedule, the data loader's position and the random number generator states. The weights and Adam's two moments alone take 12 bytes per parameter, so about 4.9 TB for 405 billion parameters. Three techniques make that affordable:
- **Sharded checkpoints.** Every rank writes its own shard in parallel, instead of gathering everything to one process. Written by one process at 2 GB/s, 4.9 TB takes 40 minutes. Written by thousands of nodes at once, the limit is the storage system: Meta reported about 2 TB/s sustained for Llama 3's storage, which in principle means under 3 seconds. Metadata records which slice of which tensor each file holds, so the checkpoint can be loaded onto a different parallel layout.
- **Asynchronous checkpoints.** Copy the state from the GPUs into CPU memory, carry on training, and write to storage in the background. Training stalls only for the copy, so $\delta$ drops from minutes to seconds. The background write must finish before the next checkpoint starts.
- **In-memory checkpoints.** Keep the latest checkpoint in the CPU memory of this node *and* a partner node. When a node is lost, its replacement copies the state from the partner over the network, which is far faster than reading remote storage. Durable copies can then be written less often.

Cutting $R$ matters as much. Keeping spare nodes ready, so a failed node can be swapped without rescheduling the whole job, caching compiled kernels and setting up collectives quickly all shorten the restart.

## Hangs and slow GPUs

Synchronous training runs at the pace of its slowest GPU. A GPU that's 10% slow, perhaps because it's overheating or has a degraded link, slows all of the thousands of others by 10%. A hang is the extreme case: if one rank stops, every collective waits forever. Collective libraries have **watchdogs** that turn a hang into an error after a timeout. Recording the sequence of collectives each rank has entered (PyTorch calls this a *flight recorder*) shows which rank never arrived.

To find slow GPUs, compare step times across ranks. The obvious rule, flagging times more than three standard deviations above the mean, fails in exactly the case that matters. One GPU that takes ten times as long inflates the standard deviation so much that a second GPU running 10% slow goes unnoticed. The **median** and the **median absolute deviation** (MAD), the median of $|t_i - \tilde{t}|$, barely move when a few values are extreme. The *modified z-score* uses them:

$$z_i = \frac{0.6745\,(t_i - \tilde{t})}{\text{MAD}}$$

Here $\tilde{t}$ is the median step time. The constant makes $z_i$ match the usual standard score when the times are normally distributed, and ranks with $z_i > 3.5$ are flagged. Real systems also look at many steps, so that a single slow step, such as a pause for garbage collection, isn't mistaken for a bad GPU.

Even the building matters. Llama 3's throughput varied by 1–2% over the day as temperatures changed. And when tens of thousands of GPUs pause together, at a checkpoint or a collective, the data centre's power draw swings by tens of megawatts, which the power grid has to absorb.

## Silent data corruption

Sometimes hardware simply computes the wrong answer. Fleet studies published by Meta and Google in 2021 found that a few processors per several thousand machines occasionally do this, without any error being raised. In training, a corrupted value might cause a loss spike or a NaN, or, worse, a small error that's never noticed. Defences include:
- **Known-answer tests.** Run the same fixed computation on every GPU at start-up and from time to time. Identical hardware running identical deterministic code gives *bit-identical* results, so any GPU that disagrees with the rest is suspect, even by one bit.
- **Comparing replicas.** Data-parallel replicas should hold bit-identical weights after every step, so comparing checksums catches corruption that happens after the gradient all-reduce. Corruption before it is summed into every replica's gradient, so this check can't see it.
- **Recomputing.** Re-run a suspicious step on different hardware. If the answer changes, take the original machine out of service.
- **Monitoring.** Watch for NaNs, infinities and sudden jumps in the loss and gradient norm.

## Loss spikes

Large runs sometimes see the loss jump suddenly, and it doesn't always recover. Google's PaLM saw about 20 spikes despite gradient clipping. The fix was to restart from a checkpoint about 100 steps before each spike and skip a few hundred batches of data around it, after which the spike didn't return. That suggests the cause was a particular combination of data and model state, not bad data as such. Prevention is better: lower learning rates, an auxiliary loss that stops the output logits drifting to large values (PaLM's *z-loss*), and normalising the queries and keys inside attention all make spikes rarer. A fault-tolerant system treats a spike like a hardware failure: detect it, roll back and continue.

## Elastic training

When a node fails and no spare is ready, the job can **shrink** instead of waiting. A tensor- or pipeline-parallel group can't lose a member, so the whole data-parallel replica containing the failed node is dropped. The global batch size should stay the same, so the remaining replicas accumulate gradients over more micro-batches, keeping the optimisation unchanged. When replacement nodes arrive, the job grows back, and the new members load their shards from a checkpoint saved in a layout-independent form.

:::exercise
id: fault-budget
title: Budget for failure
--- prompt
Implement these in Python with NumPy. Times can use any unit, as long as all the arguments use the same one.

- `job_mtbf_hours(parts)`: `parts` is a list of `(mtbf_hours, count)` pairs, one per kind of part. Return the job's MTBF in hours.
- `optimal_interval(write, mtbf)`: Young's checkpoint interval.
- `waste_fraction(interval, write, restart, mtbf)`: the lesson's approximate share of time wasted.
- `simulate_waste(interval, write, restart, mtbf, horizon, seed=0)`: simulate a job until the clock passes `horizon`. It repeatedly computes for `interval` and then writes a checkpoint for `write`. Failures arrive at random: draw the time to the next one with `rng.exponential(mtbf)`, using `rng = np.random.default_rng(seed)`. A failure before a checkpoint has finished loses all the work since the previous one; the job then spends `restart` restarting, and you draw the next failure from the end of the restart. Return `1 − useful time / total time`.
- `checkpoint_seconds(params, bytes_per_param, writers, writer_bandwidth, storage_bandwidth)`: time to write a checkpoint when `writers` processes write in parallel, each at `writer_bandwidth` bytes per second, into storage that accepts at most `storage_bandwidth` bytes per second in total.
- `stragglers(times, threshold=3.5)`: the indices of ranks whose modified z-score is above `threshold`. If the MAD is 0, flag every time above the median.
- `odd_ones_out(results)`: each GPU ran the same deterministic computation. Return the indices of the GPUs whose result is not bit-identical to the most common result.
--- starter
from collections import Counter

import numpy as np


def job_mtbf_hours(parts):
    return min(mtbf for mtbf, count in parts)


def optimal_interval(write, mtbf):
    return np.sqrt(write * mtbf)


def waste_fraction(interval, write, restart, mtbf):
    return write / interval


def simulate_waste(interval, write, restart, mtbf, horizon, seed=0):
    rng = np.random.default_rng(seed)
    return 0.0


def checkpoint_seconds(params, bytes_per_param, writers, writer_bandwidth, storage_bandwidth):
    return params * bytes_per_param / storage_bandwidth


def stragglers(times, threshold=3.5):
    times = np.asarray(times, dtype=float)
    cutoff = times.mean() + 3 * times.std()
    return [int(i) for i in np.flatnonzero(times > cutoff)]


def odd_ones_out(results):
    return [i for i, r in enumerate(results) if not np.allclose(r, results[0])]
--- solution
from collections import Counter

import numpy as np


def job_mtbf_hours(parts):
    rate = sum(count / mtbf for mtbf, count in parts)
    return 1 / rate


def optimal_interval(write, mtbf):
    return np.sqrt(2 * write * mtbf)


def waste_fraction(interval, write, restart, mtbf):
    return write / interval + (interval / 2 + restart) / mtbf


def simulate_waste(interval, write, restart, mtbf, horizon, seed=0):
    rng = np.random.default_rng(seed)
    t, useful = 0.0, 0.0
    next_failure = rng.exponential(mtbf)
    while t < horizon:
        if t + interval + write <= next_failure:
            t += interval + write
            useful += interval
        else:
            t = next_failure + restart
            next_failure = t + rng.exponential(mtbf)
    return 1 - useful / t


def checkpoint_seconds(params, bytes_per_param, writers, writer_bandwidth, storage_bandwidth):
    size = params * bytes_per_param
    return size / min(writers * writer_bandwidth, storage_bandwidth)


def stragglers(times, threshold=3.5):
    times = np.asarray(times, dtype=float)
    median = np.median(times)
    mad = np.median(np.abs(times - median))
    if mad == 0:
        return [int(i) for i in np.flatnonzero(times > median)]
    z = 0.6745 * (times - median) / mad
    return [int(i) for i in np.flatnonzero(z > threshold)]


def odd_ones_out(results):
    keys = [np.ascontiguousarray(r).tobytes() for r in results]
    common, _ = Counter(keys).most_common(1)[0]
    return [i for i, k in enumerate(keys) if k != common]
--- tests
import numpy as np

assert abs(job_mtbf_hours([(50_000, 16_384)]) - 50_000 / 16_384) < 1e-9, f"16,384 parts at 50,000 hours: about 3 hours. Got {job_mtbf_hours([(50_000, 16_384)]):.4g}"
parts = [(50_000, 16_384), (200_000, 2_048), (1_000_000, 4_000)]
expected = 1 / (16_384 / 50_000 + 2_048 / 200_000 + 4_000 / 1_000_000)
assert abs(job_mtbf_hours(parts) - expected) < 1e-9, "Failure rates add: sum count / MTBF over every kind of part"

tau = optimal_interval(30, 10_800)
assert abs(tau - 804.98) < 0.01, f"sqrt(2 × 30 × 10,800) ≈ 805 seconds. Got {tau:.2f}"
w = waste_fraction(tau, 30, 600, 10_800)
assert abs(w - (30 / tau + (tau / 2 + 600) / 10_800)) < 1e-12, f"Got {w:.4f}"
assert waste_fraction(tau / 3, 30, 600, 10_800) > w, "Young's interval minimises the approximate waste"
assert waste_fraction(tau * 3, 30, 600, 10_800) > w, "Young's interval minimises the approximate waste"

M, d, R = 180.0, 0.5, 10.0
best = optimal_interval(d, M)
sim = simulate_waste(best, d, R, M, 500_000, seed=1)
assert abs(sim - waste_fraction(best, d, R, M)) < 0.02, f"The simulation should land close to the formula's {waste_fraction(best, d, R, M):.3f}. Got {sim:.3f}"
assert simulate_waste(best / 4, d, R, M, 500_000, seed=2) > sim + 0.04, "Checkpointing four times as often should waste clearly more"
assert simulate_waste(best * 4, d, R, M, 500_000, seed=3) > sim + 0.04, "Checkpointing four times as rarely should waste clearly more"
assert simulate_waste(best, d, R, M, 50_000, seed=4) != simulate_waste(best, d, R, M, 50_000, seed=5), "Different seeds should give slightly different results"

one = checkpoint_seconds(405e9, 12, 1, 2e9, 2e12)
assert abs(one - 2430) < 1e-6, f"One writer at 2 GB/s: 2,430 seconds. Got {one:.6g}"
many = checkpoint_seconds(405e9, 12, 2048, 2e9, 2e12)
assert abs(many - 2.43) < 1e-9, f"Thousands of writers are limited by the storage: 2.43 seconds. Got {many:.6g}"

times = 1 + 0.01 * np.linspace(-1, 1, 256)
times[3] = 10.0
times[7] = 1.1
assert stragglers(times) == [3, 7], f"The median and MAD catch the 10% slow rank that the mean and standard deviation miss. Got {stragglers(times)}"
assert stragglers([1.0, 1.0, 1.0, 1.0, 2.0]) == [4], "With a MAD of 0, flag every time above the median"
assert stragglers(1 + 0.01 * np.linspace(-1, 1, 64)) == [], "No rank is a straggler here"

base = np.linspace(0, 1, 64).reshape(8, 8) @ np.linspace(1, 2, 64).reshape(8, 8)
results = np.stack([base.copy() for _ in range(16)])
assert odd_ones_out(results) == []
results[11, 2, 5] = np.nextafter(results[11, 2, 5], np.inf)
results[4, 0, 0] += 1e-3
assert odd_ones_out(results) == [4, 11], f"One flipped bit is enough to be suspicious: compare exactly, not with a tolerance. Got {odd_ones_out(results)}"
exact = 1 - 10 / (20 * (np.exp((10 + 10) / 20) - 1))
sim = simulate_waste(10, 10, 0, 20, 500_000, seed=6)
assert abs(sim - exact) < 0.02, f"With writes as long as the work between them, a failure during a write is common, and it loses the work too: the exact answer is {exact:.3f}. Got {sim:.3f}"
assert stragglers([9, 9, 10, 10, 10, 11, 11, 15]) == [] and stragglers([9, 9, 10, 10, 10, 11, 11, 16]) == [7], "The median is 10 and the MAD 1, so 15 scores 0.6745 × 5 = 3.37 (just below 3.5) and 16 scores 4.05"
--- hint
Failure rates add, so the job's rate is the sum of `count / mtbf`, and its MTBF is one over that. In the simulation, keep the clock `t`, the useful time and the time of the next failure. Each round, either the whole `interval + write` finishes before the failure, or the clock jumps to `failure + restart` and a new failure time is drawn. For stragglers, compute the median, the MAD as `np.median(np.abs(times - median))`, then `0.6745 * (times - median) / mad`. For exact comparison, `r.tobytes()` turns an array into bytes, and `Counter(keys).most_common(1)` finds the majority.
:::

:::quiz
Q: A job runs on 16,384 GPUs, and each GPU (with its share of the host and network) has an MTBF of 50,000 hours. How many hours does the job run, on average, between failures?
= 3.05 ~ 0.05
E: Failure rates add: 50,000 / 16,384 ≈ 3.05 hours.

Q: Writing a checkpoint stalls training for 30 seconds, and the job's MTBF is 3 hours. What is Young's checkpoint interval, in minutes?
= 13.4 ~ 0.2
E: √(2 × 30 × 10,800) ≈ 805 seconds, about 13.4 minutes.

Q: Checkpoints become four times faster to write. By what factor does the optimal interval shrink?
= 2 ~ 0
E: The interval is √(2δM), so dividing δ by 4 divides the interval by √4 = 2.

Q: Why use the median and MAD, not the mean and standard deviation, to find slow GPUs?
+ One very slow GPU would hide the others
- The median is faster to compute on a GPU than the mean
- The standard deviation is undefined for step times
- The mean ignores the fastest GPUs
E: It inflates the standard deviation, while the median and MAD barely move. Robust statistics are barely affected by a few extreme values, which is exactly the situation when looking for outliers.

Q: With asynchronous checkpointing, what does training have to wait for?
+ The copy from the GPUs to CPU memory
- The whole write to the remote storage
- Every other rank to finish its own write
- Nothing at all, not even a copy of the state
E: Once the state is in CPU memory, training continues while a background process writes it to storage.

Q: How can you find a GPU that silently computes wrong answers?
+ Run the same calculation on every GPU and compare the bits
- Wait for it to raise an error, because every GPU checks its own results before sending them
- Compare its temperature with the others
- Check that its loss is lower than the others'
E: Silent corruption raises no error. Identical hardware running identical deterministic code should agree exactly.

Q: When the loss spikes and doesn't recover, what did PaLM's training do?
+ Went back about 100 steps and skipped some batches
- Deleted the batches and carried on training from the spike
- Doubled the learning rate for a while to escape from the spike
- Restarted the whole training run from scratch
E: It restarted from a checkpoint before the spike, and skipped a few hundred batches of data. The spikes didn't recur after rolling back and skipping data, which pointed to a particular combination of data and model state.
:::
