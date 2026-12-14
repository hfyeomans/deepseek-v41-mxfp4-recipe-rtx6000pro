# E49: keep the original pair for TP2

2026-12-14, 9955WX, Linux 7.2.6-070206-generic, driver 620.70.10, CUDA runtime 12.4. Three RTX PRO 6000 Blackwell Max-Q cards reported 97,887 MiB and a 300 W limit each. All pairs were NODE, NUMA 0, with read and write P2P enabled. All three negotiated Gen5 x16 under copy load. The historical slot pair still maps to host indices 0,1. Recheck PCI locations locally after hardware changes; the stored runs omit bus IDs.

| CUDA peer copies | 8 KiB completion, µs | Large payload, GB/s |
|---|---:|---:|
| Any one sender, six directions | 4.53–4.80 | 54.09–54.61 |
| Both senders → 0 | 6.89–6.97 | 54.61–54.69 |
| Both senders → 1 | 5.89–6.05 | 54.62–54.66 |
| Both senders → 2 | 6.62–6.91 | 54.46–54.60 |

These are ranges of medians across three fresh processes ([1](peer-1.txt), [2](peer-2.txt), [3](peer-3.txt)). Build and run [peer.cpp](peer.cpp) as indicated in its header. Discard five warmups per cell. Small copies measure host enqueue through stream synchronization (501 samples), not bare link latency. Large copies measure combined payload over elapsed wall time (seven samples of 32 × 64 MiB per sender). Each sender uses its own stream and destination buffer. The probe verifies the final contents of each buffer.

**Budget one incoming link for the expert worker**, even with independent senders. A second sender did not double bandwidth. E62 still needs to measure dispatch, compute, reductions and actual overlap. This is not a tokens/s measurement or a power qualification. At 100 ms sampling the highest observed draw was 96.27 W on any card and the maximum temperature was 45.58 °C. Confirm the installed PSU and cabling before sustained three-card work.

Docker exposed only the selected devices in a nonadjacent 0,2 check. Host power and VRAM samples contained only 0,2. A 0,99 query returned just card 0 with success from `nvidia-smi`; the launcher rejected it before starting a container.
