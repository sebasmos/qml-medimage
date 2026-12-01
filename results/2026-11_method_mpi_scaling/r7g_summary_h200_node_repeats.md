# R7g: was the R7f H200 q = 128 1-GPU baseline slow? (1-GPU q = 128, N = 200 repeats, synthetic data)

| node | rep | total s | operand s | contraction s | GPU |
|---|---|---|---|---|---|
| node4500 | 1 | 306.4 | 102.2 | 201.6 | NVIDIA H200 |
| node4500 | 2 | 305.0 | 103.4 | 200.0 | NVIDIA H200 |
| node4500 | 3 | 305.7 | 104.3 | 199.8 | NVIDIA H200 |
| node4300 | 1 | 248.1 | 76.8 | 170.1 | NVIDIA H200 |
| node4300 | 2 | 247.3 | 76.4 | 169.6 | NVIDIA H200 |
| node4300 | 3 | 244.7 | 76.8 | 166.6 | NVIDIA H200 |

node4500 repeats: median 305.7 s (n = 3, largest/smallest 1.005), R7f baseline 301.6 s (0.99 times the median).
node4300 repeats: median 247.3 s (n = 3, largest/smallest 1.014).
Speed-ups against the node4500 median: R7f 2-GPU (node2434) 2.43, R7f 4-GPU (node4300) 4.61; against the node4300 median: 4-GPU 3.73 (same node).
Reading, part 1 (the suspicion is rejected if the node4500 median is within 15 percent of 301.6 s): rejected.
Reading, part 2 (confirmed if the medians of node4500 and node4801 at q = 128 are below 256 s; the node4801 series is not run, so only node4500 is available): node4500 median below 256 s: False.
