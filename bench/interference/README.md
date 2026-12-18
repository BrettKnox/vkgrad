# CPU memory copies and Vulkan training latency on a Radeon 780M

[Download the one-page research brief (PDF)](Brett-Knox-vkgrad.pdf)

A single CPU worker repeatedly copying 64 MiB raised the 95th percentile
of training step time in all six process launches. The median paired
increase was **72.38% versus idle** and **71.83% versus hashing**.
The corresponding median step increases were 22.78% and 21.61%.
For someone waiting on a batch, the slow end of the distribution changed
more than the typical step.

## What changed between runs?

Each launch started a new Python process and trained one multilayer
perceptron on a repeated synthetic batch of 256 examples. It had 1,024
inputs, 256 hidden units and ten classes. AdamW used a learning rate of
0.00001. The recorded Vulkan graph stayed fixed. Weights continued to
update within each launch. Each process ran 400 initial steps and skipped
another 100 steps after each worker transition before timing 1,000 steps.

The worker waited (I), repeatedly hashed a 16 KiB buffer with SHA-256 (C),
or copied between two 64 MiB buffers (M). Hashing tests whether keeping
a CPU core busy produces a similar delay. The worker acknowledged its
first active pass before warmup. Pass counts include warmup and startup.
A pass is one copy or 64 hashes. Idle allows normal desktop activity.

## All six launches

Each cell gives median / p95 in milliseconds. The timer covers host
submission through completion and loss readback. Order reads left to right.

| Order | Idle | Hash | Copy | Copy p95 vs idle | Copy p95 vs hash |
|---|---|---|---|---:|---:|
| ICM | 0.562 / 0.638 | 0.574 / 0.653 | 0.688 / 1.117 | +75.18% | +71.03% |
| MCI | 0.641 / 0.729 | 0.604 / 0.683 | 0.707 / 1.143 | +56.79% | +67.34% |
| CMI | 0.636 / 0.716 | 0.580 / 0.644 | 0.702 / 1.161 | +62.16% | +80.28% |
| IMC | 0.574 / 0.666 | 0.576 / 0.633 | 0.706 / 1.142 | +71.41% | +80.37% |
| MIC | 0.579 / 0.675 | 0.599 / 0.686 | 0.731 / 1.171 | +73.36% | +70.65% |
| CIM | 0.585 / 0.646 | 0.594 / 0.684 | 0.771 / 1.180 | +82.66% | +72.63% |

For each launch, divide the copy percentile by the matching control
percentile and subtract one. Take the median of those six changes using
unrounded times. NumPy uses linear interpolation. All 18,000 timed losses
were finite and nonnegative. Loss fell from 0.430063 to 0.005440 in each
launch. Memorizing one batch checks that updates work and says little
about generalization.

An earlier exploratory session used 100 timed steps per window. Its
first copy median was faster than idle (0.850 versus 0.885 ms). That
reversal motivated more warmup. The pilot stays separate from this table.
Here the hash and idle rankings still reverse across launches.

## Interpretation and prior work

[Ali and Yun](https://arxiv.org/abs/1712.08738) measured GPU kernel
slowdowns under memory-intensive CPU work on Tegra K1.
[BandWatch](https://ittc.ku.edu/~heechul/papers/bandwatch-rtcsa2023-camera.pdf)
studied bandwidth regulation on Jetson Nano. Earlier [vkgrad experiments](../RESULTS.md)
inserted GPU reads or split training between processors. This experiment
keeps the training batch on the GPU and measures the distribution of
complete training calls while an unrelated CPU worker runs.

The results fit shared memory contention. Power sharing, clock changes
and host scheduling remain plausible contributors. Hashing and copying
may draw different power. No counters measured DRAM traffic or clocks.
The two slowest idle medians occurred when idle ran last.
All six orders balance position, though carryover can still affect the
estimate. These are adjacent launches on one machine with subsecond
measurement windows. Sustained thermal behavior remains open. A useful
follow-up would repeat across days with longer windows and clock telemetry.

## Reproduction

Windows, AMD Radeon 780M driver 32.0.21030.2001, Vulkan 1.4, Python
3.14.3 and NumPy 2.5.5. Training code at revision
062ddc31e65e64d3a45511295c600b62a040017c plus the [benchmark](../cpu_load.py).
From the repository root, audit the [raw samples](raw/) with only NumPy
and Python. Each ms_loss pair records elapsed milliseconds and loss.

    python bench/interference/analyze.py

For a fresh run with the project's Vulkan prerequisites, use PowerShell.
Each launch writes a new timestamped file beside the [analysis](analyze.py).
The archived inputs remain separate.

    $env:PYTHONHASHSEED='0'
    $start = [DateTime]::UtcNow
    foreach ($order in 'icm','mci','cmi','imc','mic','cim') {
        python bench/cpu_load.py $order
        if ($LASTEXITCODE) { throw "Benchmark failed" }
        Start-Sleep -Seconds 2
    }
    $files = @(Get-ChildItem bench/interference/*.json | Where-Object { $_.LastWriteTimeUtc -ge $start } | ForEach-Object { $_.FullName })
    if ($files.Count -ne 6) { throw "Expected six new files" }
    python bench/interference/analyze.py @files

## AI assistance

OpenAI Codex designed and implemented this pilot, executed the local
measurements and drafted the analysis and report. The raw observations
come from the physical GPU. Independent human replication is pending.
