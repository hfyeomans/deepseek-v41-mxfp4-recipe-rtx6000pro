# Test workstation

Both recipes ran at **300 W per card**. TP2 uses host indices 0 and 1. TP3 adds 2. Run these checks on your host before comparing [performance](BENCHMARKS.md):

```bash
scripts/hardware-inventory.sh --json
nvidia-smi --query-gpu=index,memory.free,power.limit,power.max_limit --format=csv
nvidia-smi topo -p2p r
nvidia-smi topo -p2p w
```

| Component | [December 22 inventory](../evidence/e67/hardware.json) |
|---|---|
| GPUs | 3 × RTX PRO 6000 Blackwell Max-Q, SM120, 97,887 MiB each |
| Board | ASUS Pro WS WRX90E-SAGE SE, BIOS 1405 |
| CPU | Threadripper PRO 9955WX, 16 cores / 32 threads, one NUMA node, AVX-512 BF16, no AMX |
| RAM | 246.8 GiB usable. Transparent huge pages on request (`madvise`), no static huge pages. |
| Local storage | 2 × Samsung 9100 PRO 4 TB, 1 × Crucial T705 4 TB, PCIe 5.0 x4 |
| Software | Ubuntu 26.04.1 LTS, Linux 7.2.6-070206-generic, NVIDIA 620.70.10 |

The [original inventory](../evidence/hardware-inventory.json) predates the third GPU, the extra drive and the BIOS update. Earlier bandwidth tests below describe the hardware at the time of each test. They are not minimum requirements.

## GPUs

All three links negotiated PCIe 5.0 x16 under load. Every pair supports direct reads and writes. [Peer copies](../evidence/e49/README.md) reached 54.09–54.61 GB/s with one sender. **A second sender did not double throughput** into the same card. The inbound link still carried about 55 GB/s total.

The [original pair](../evidence/e2-e4-gpu-pcie-bandwidth.json) sustained 53.1 / 52.9 GiB/s from pinned host memory and 106.1 GiB/s together. This matters during [TP2 prefill](FEASIBILITY.md#why-tp2-uses-cpu-experts). TP3 keeps the experts on the cards, but still reads Engram rows from the host.

## CPU and system memory

Eight 32 GB Kingston KF564R32-32 ECC RDIMMs filled the eight channels at DDR5-6400 in the [firmware trials](BIOS-OPTIMIZATION-GUIDE.md). Theoretical bandwidth is 409.6 GB/s. The two CPU chiplets share much less than that.

| Access path | Measured bandwidth |
|---|---:|
| [One chiplet](../evidence/e25-dram-revalidation/), 2,000 MHz fabric | 62–63 GB/s |
| Both chiplets, same clock | 125 GB/s |
| [Both at 2,100 MHz](../evidence/bios-trials/2026-09-23-boot12-slot3-2nd-cold-boot/) | 131–132 GB/s |
| [CPU and two GPU DMA engines](../evidence/e4b-dram-contention-cpu-vs-dma.json), concurrent reads | 234 GB/s |

Adding threads on one chiplet stopped helping after two. Spreading workers across chiplets helped. These measurements explain why memory speed alone cannot predict CPU expert latency. They do not measure another processor’s serving speed.

## Storage

Budget separately for the [475.24 GiB checkpoint](FEASIBILITY.md), optional [195.32 GiB packed lookup cache](CONFIG.md#packed-engram-on-flash-1214), and [TP3 export and staging](../evidence/e66/README.md#tp3-rotation-preserved-the-checkpoint-slices). Check free space on the volumes that will hold them. Device numbers can change after a reboot.

In the 16-thread random-read test the [9100 PRO](../evidence/e3-engram-gather-nvme0.json) sustained 403K and the [T705](../evidence/e3-engram-gather-nvme1.json) 347K direct 4 KiB reads/s. Real Engram accesses can share pages and hit Linux’s cache. Both TP2 ranks already share [about 136 GiB of CPU expert mappings](../plan/RESEARCH.md#which-memory-controls-reach-tp2), leaving too little RAM to pin both lookup tables.

## Power and cooling

At 300 W per card the [TP2 full run](../evidence/e72/README.md#tp2-freeze) peaked at 89.67 °C and the [six TP3 starts](../evidence/e71/README.md#four-slots-served-the-full-load) peaked at 87.62 °C. Neither recorded thermal slowdown. These are GPU readings, not whole-system power measurements.

The driver reports a 300 W maximum on one card and 325 W on the others. The [old 325 W unit](../systemd/gpu-power-limit.service) came from a different two-card deployment. Leave it disabled for these recipes. The [earlier power sweep](../evidence/e8b-power-sweep/summary.json) used V4-Flash, a different model.
