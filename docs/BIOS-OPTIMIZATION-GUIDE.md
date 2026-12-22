# Firmware trials on the 9955WX and ASUS WRX90E-SAGE SE

**Historical tests, September 22–23, 2026.** These screens and settings describe BIOS 1317. The [current workstation](HARDWARE.md) runs 1405. Neither recipe requires you to copy these voltages. Preserve your settings and follow §5 before any separately approved firmware change.

[E25](../evidence/e25-dram-revalidation/) measured 62–63 GB/s per CPU chiplet and 125 GB/s together, well below the eight memory channels’ theoretical 409.6 GB/s. Slot 3 raised the fabric clock to 2,100 MHz and reached 131–132 GB/s. Slot 2 kept the original clock as a fallback. At 2,200 MHz the kernel would not boot. See §§6–7 for the tests and recovery log.

[Settings](#3-setting-matrix) · [Owner checklist](#8-owner-checklist-before-the-first-trial) · [Protocol and recovery](#5-conservative-experimental-protocol) · [Stop criteria](#stop-criteria-abort-the-trial-roll-back-record-the-reason) · [Trial log](#7-trial-log)

## 0. Sources

- [ASUS E22761, *AMD TR5 Series BIOS Manual*](https://dlcdnets.asus.com/pub/ASUS/mb/SocketsTR5/Pro_WS_WRX90E-SAGE_SE/E22761_AMD_TR5_Series_BIOS_manual_EM_WEB.pdf): menu names and options. [Board release notes](https://www.asus.com/uk/supportonly/pro%20ws%20wrx90e-sage%20se/helpdesk_bios): firmware versions. The owner's photos establish which items appeared on 1317.
- [Level1Techs 1317 errata report](https://forum.level1techs.com/t/psa-asus-pro-ws-wrx90e-sage-se-bios-1317-errata/246753): `Refresh Interval` (tREFI) reportedly resets to 12643 at POST. **Unverified here**; that field wasn't photographed.
- [Read-only inventory](../scripts/bios-inventory.sh) → [E25 sysfs/procfs snapshot](../evidence/e25-dram-revalidation/bios-inventory.txt); [CPU and system memory](HARDWARE.md#cpu-and-system-memory) for DIMM population.
- [Live clocks](../scripts/hsmp-clocks.py) → `evidence/bios-trials/<boot>/hsmp-*`. From Boot 3, `hsmp_acpi` exposed FCLK, MCLK, controller bandwidth and socket power through `/dev/hsmp` without root. HSMP protocol 7 has **no UCLK reading**.

## 1. Inventory (read-only, 2026-09-22)

| Boot 0 | What Linux saw |
|---|---|
| Board / BIOS | ASUSTeK Pro WS WRX90E-SAGE SE `Rev 1.xx`; AMI, version **1317**, 2026-02-03 (13.17). EC unreadable via DMI. |
| CPU | AMD Ryzen Threadripper PRO 9955WX, 16 cores / 32 threads, microcode `0xb008121`, max 5,452 MHz. Two L3 instances: CCD0 cores 0–7, CCD1 8–15, SMT siblings 16–31. One NUMA node (NPS1 in effect). |
| Frequency / idle | `amd-pstate-epp` active; governor and EPP `performance`; boost and `prefcore` on. `acpi_idle`: POLL/C1/C2. |
| Memory | 8 × Kingston KF564R32-32 32 GB DDR5 2R ECC RDIMMs, one per channel A–H. SPD 4800, configured **6400 MT/s**. SMBIOS nominal 1.1 V, not live voltage. 258,790,840 kB (246.8 GiB) usable. |
| Pages / counters | `HugePages_Total=0`, THP and defrag `madvise`; `perf_event_paranoid=4` blocked unprivileged uncore/DF counters. |
| ECC | EDAC `mc0` `F1Ah_M08h` 256 GiB, **ce=0 ue=0**; `amd64_edac`, `edac_mce_amd` loaded. |
| PCIe | IOMMU on, 59 groups (`ivhd0–3`). Two Gen5 x16 GPUs, 2.5 GT/s idle, 128 GiB BAR1 each. Two Gen5 x4 NVMe drives. |
| Power | `amd_hsmp` socket cap 350 W, E25 observed 73–144 W. GPUs then: 300 W default, 325 W max and T2.9 target (§8). |

For tunable settings and their Boot 0 values, see the [matrix (§3)](#3-setting-matrix). The three photo sets below cover the remaining fields. `Auto` is a policy, not a clock measurement. The OS didn't expose effective timings, rail voltages, interleave/hash, prefetch, scrub or most SMU/PBO settings. The owner saved the EXPO baseline in **Tool → ASUS User Profile → slot 1**. No manual overclock or undervolt needed undoing.

Keep `bios-pictures/`, `bios-pictures-2nd-pass/` and `bios-pictures-3rd-pass/` outside Git. They include identifying labels. Don't record serials, UUIDs, asset tags or MAC addresses.

### 1.1 Boot 0 first pass: Main, Ai Tweaker and Tool

17 photos. For EXPO and clocks see §3.1; boost, Curve Shaper and the unapplied AI prediction are in §3.5. Advanced showed the menu only (USB4 highlighted).

| Page | Additional readings |
|---|---|
| Main | Build 02/03/2026, ComboSP6PI 1.0.0.1e, EC MBEC-X690-0135. CPU 5450 MHz, 256 GB DDR5, Memory Frequency displayed as 6400 MHz. |
| Ai Tweaker | Target CPU / DRAM 4500 / 6400 MHz; BCLK1 100.0000; PCIE Frequency Auto. |
| Ai Tweaker | CPU Core Ratio, Per-CCX, Core VID 0–1, CCX0 Ratio (Rail0/Rail1), Dynamic OC Switcher, Performance Bias, AI Features, DIGI+VRM, CPU Core0/Core1 and VSOC voltage all Auto. |
| Tweaker's Paradise | Spread spectrum, skews, RComp Auto. |
| Tool / Server Mgmt | BIOS Image Rollback Disabled; ASUS User Profile present. BMC firmware 2.01.30; OS Watchdog Timer Disabled. |

### 1.2 Boot 0 second pass: AMD CBS and Monitor

47 evening photos. Under **Advanced → AMD CBS**, CPU, DF, UMC, NBIO and SMU abbreviate `CPU Common Options`, `DF Common Options`, `UMC Common Options`, `NBIO Common Options` and `SMU Common Options`. The manual groups UMC memory pages under `DDR Options`. Use one path per setting: where Ai Tweaker, AMD Overclocking and CBS overlap, AGESA reads CBS last.

| Page | Additional fields (Auto unless noted) |
|---|---|
| CPU → Performance | OC Mode = Normal Operation; no custom P-states. |
| CPU | Power Supply Idle Control, Local APIC Mode, ACPI `_CST` C1 Declaration, MONITOR/MWAIT disable, REP-MOV/STOS Streaming, SVM Enable/Lock, SMEE, PPIN, Core Watchdog Timer. Enhanced REP MOVSB/STOSB Enabled. |
| CPU error handling | Log Transparent Errors, Platform First Error Handling, MCA FruText, SMU/PSP Debug. MCA error thresh enable True. |
| DF → Memory Addressing / ACPI | CXL Memory/Sublink interleaving, DRAM map inversion, Location of private memory regions; ACPI SLIT Distance Control. |
| DF | DF Watchdog Timer Interval, Disable DF to external IP, SyncFloodPropagation, Sync Flood to DF Components, Freeze DF queues on error. |
| UMC → Refresh Management (RFM) / DDR MBIST Options | Refresh Management, RAA thresholds/multiplier; MBIST Enable / Test Mode / Aggressors. Repair Type Soft Repair. |
| UMC → DDR Bus Configuration | P-State 0/1 DRAM ODT (`RTT_NOM_WR/RD`, `RTT_WR`, `RTT_PARK`, `DQS_RTT_PARK`), Processor ODT pull-up/down, DQ drive strengths. |
| UMC → DDR Timing Configuration (after Accept) / DDR Training Options | Active Memory Timing Settings Enabled; Memory Target Speed, SPD and Non-SPD timing Ctrl Auto; DRAM PDA Enumerate ID Programming Mode Auto. |
| UMC → DDR PMIC Configuration | PMIC Error Reporting, SWA/SWB VDD Core Ctrl, SWC VDDIO Ctrl. Fault Recovery Always, Stagger Delay 5, Max PMIC Power On FF. |
| NBIO / IOMMU/Security | PCIe loopback Mode, NBIO NBIF A2; SEV-SNP Support, DRTM Memory Reservation, DRTM Virtual Device Support. |
| NBIO → NBIO RAS Common Options | NBIO RAS Control, SyncFlood Generation/Reporting, PCIe AER Reporting Mechanism, Edpc Control, ACS RAS Request Value, Poison Consumption, Sync Flood on PCIe Fatal Error. |
| NBIO → PCIE | RTM Margining, Multi Auto Speed Change (Last Rate / Upstream), Allow Compliance, Data Link Feature Cap, SRIS, Presence Detect, Hot Plug Handling, Early Link Speed, Non-PCIe Compliant Support. |
| SMU / CXL Common Options | SVI3 SVC Speed Control, 3D V-Cache; CXL Control, Memory Attribute, DVSEC Lock, Temp Gen5 Advertisement, Sync Header Bypass. CXL Encryption Disabled; CXL RAS Protocol SameAsPcieAer, Component FW-First. No CXL devices. |

**Monitor, idle in setup:** 12/5/3.3 V rails read 12.000/5.040/3.296 V; CPU Core0/Core1 1.225/0.746 V, VSOC 0.924 V, VDDIO 1.092 V, VDD_11_S3/MC 1.312 V. MB 30 °C, VRM_W/E 40/36, chipset 61, USB4 48, DIMMs A1–H1 51/55/57/54/47/49/49/46 °C. No live fabric clock or loaded DIMM temperatures here.

### 1.3 Boot 0 third pass: DDR power, slots and AMD Overclocking

19 night photos. See §3.1 for Power Down Enable and refresh, §3.7 for slot settings. Under **Advanced → AMD Overclocking**, the owner reported FCLK Auto (800–3000 MHz selectable). That dropdown and the NPS Mode, LCLK Frequency Control, Gaming Mode and Onboard Voltage Control submenus weren't photographed.

| Page | Additional readings |
|---|---|
| UMC → DDR Controller Configuration → DDR Power Options | Sub Urgent Refresh Lower Bound 1, Urgent Refresh Limit 4, Self-Refresh Exit Staggering n = 9. |
| DDR Controller Configuration → Additional Memory Tweaks | RX/TX DFE Taps, RX/TX Data, Control Line, DIMM Operating Speed (RCD RW05/RW06) Ctrl Auto. Leave PHY tuning alone. |
| Advanced → Onboard Devices Configuration | HD Audio, USB power in S5, Wi-Fi and Bluetooth Enabled; Q-Code LED Auto. |
| AMD Overclocking → Manual CPU Overclocking | CPU Frequency and OCR_CPU0 / OCR_CPU1 Voltage 0 (unset); CPU Core Count Control and Prochot VRM Throttling Auto. |
| AMD Overclocking → DDR and Infinity Fabric Frequency/Timings → DDR Options → DDR Timing Configuration | EXPO and Active Memory Timing Settings Auto on the AMD side; SPD / Non-SPD submenus. Ai Tweaker supplied the active EXPO profile. |
| AMD Overclocking → DDR Bus Configuration | Processor CA / DQ drive strengths, ODT pull-up/down, DRAM DQ drive and the RTT fields in §1.2 Auto. |
| AMD Overclocking → VDDG Voltage Control | Auto. CCD00 / CCD01 High 903.12 mV, Low 863.28 mV; IOD00 / IOD01 High 903.12 mV, Low 830.07 mV. |
| Other AMD Overclocking pages | VDDP Voltage Control, VDD Misc Control, LN2 Mode Auto; SoC Voltage 0 (unset). For SoC/Uncore OC Mode see §3.6. |

## 2. What E25 says a BIOS change can and cannot buy

| Bandwidth at EXPO 6400 | GB/s | Evidence |
|---|---:|---|
| Eight channels, theoretical | 409.6 | 8 × 8 B × 6,400 MT/s. |
| Socket, all requesters | ≥ 235 | CPU 121 + GPU DMA 57 + 57 simultaneously (E25/E4b). True maximum unknown. |
| CPU cores | 125 read | 62–63 per CCD. Write ≈ 78, write-nt ≈ 97, copy-nt ≈ 136. |
| kt-kernel CPU experts | ≈ 120–127 | E17 T=1: 127. E25 with per-layer sync: 120–125. |

The DIMMs delivered at least 110 GB/s more than the cores could read. Two threads saturated one CCD; four split across both reached the socket's CPU limit. E25 cores ran at 2.8–5.2 GHz without power or thermal limiting.

**Measured:** at EXPO 6400, Boot 3 held FCLK 2000 MHz. Boot 6 raised the memory clock (MCLK) with FCLK fixed and gained nothing on reads. Boot 7 raised FCLK with owner-selected SoC voltages and gained 6% per CCD.

**Inference (H-GMI):** each CCD reads through a narrow link to the I/O die. At an inferred 32 B/clock, two links × 2.0 GHz predict 128 GB/s, close to 125–126. AMD doesn't publish that width for this part. Auto may couple FCLK to memory speed: Boot 2 lost 11% per CCD at JEDEC 4800 despite 307 GB/s theoretical. Neither its FCLK nor UCLK was measured.

## 3. Setting matrix

Paths use the **Advanced → AMD CBS** shortcuts in §1.2 and **Advanced → AMD Overclocking** in §1.3. **Boot 0** means the photographed 1317 setting unless marked as inferred, owner-reported or unknown. Defaults were Auto unless noted. The manual alone doesn't prove availability. Roll back via §5.

- **T1**: topology, reliability or power policy; no voltage or frequency change.
- **T2**: rated DIMM profiles only (JEDEC 4800 or EXPO 6400).
- **T3**: overclocking, including manual voltages, timings, dividers and out-of-profile clocks. Separate, explicit owner approval for **each exact set**. DRAM ECC doesn't protect fabric transfers.

### 3.1 Memory frequency, timings, voltage, training

| Path / setting | Boot 0 | Effect and limits |
|---|---|---|
| Ai Tweaker → Ai Overclock Tuner | `[EXPO]` `DDR5-6400 32-39-39-80 1.40 V / 1.40 V` | Selects speed, timings and VDD/VDDQ. Options include Auto (JEDEC SPD 4800, nominal 1.1 V), EXPO I, EXPO II, Manual. T2-a lost bandwidth at 4800 (§7). Allow a long retrain. |
| Ai Tweaker → Memory Frequency | DDR5-6400 via EXPO | 5600 was an untested midpoint between 4800 and 6400. Unrated speeds are T3 even at profile timings. |
| Ai Tweaker → UCLK DIV1 MODE | Not photographed; availability unknown | Auto, UCLK=MEMCLK (1:1, 3200 MHz at 6400) or UCLK=MEMCLK/2 (1:2). Forcing 1:1 may reduce latency but fail training. T3. |
| Ai Tweaker → FCLK Frequency / AMD Overclocking → DDR and Infinity Fabric Frequency/Timings → Infinity Fabric Frequency and Dividers | Auto; 800–3000 MHz selectable | T3. Only this clock raised the CCD read limit. A bad link can corrupt data before a crash. See Boots 4–5 and 10–11. |
| Ai Tweaker → DRAM Timing Control | 32-39-39-39-80: tCL 32, tRCD 39/39, tRP 39, tRAS 80. Secondary/tertiary Auto. | Leave Trfc1/Trfc2/Trfcsb and Refresh Interval (tREFI, §0) alone. Tighter timings risk corrected then uncorrectable errors for little benefit on sequential GEMV. T3. |
| Ai Tweaker → DRAM VDD / VDDQ / VPP, VDDIO, SoC/Uncore voltage | Profile VDD/VDDQ 1.40 V; VSOC Auto (§1.2) | Leave profile/Auto. Manual voltage affects stability, heat and DIMM life, not bandwidth at a fixed clean clock. T3. |
| UMC → DDR Controller Configuration → DDR Power Options → DRAM Refresh Rate | 3.9 usec (1×) | Reliability only (T1). 1.95 µs doubles refresh at a bandwidth cost. Consider only above vendor temperature limits; check SPD-hub sensors under load (owner, `i2c`). Setup readings were below the 85 °C double-refresh point. |
| DDR Power Options → Power Down Enable | Auto (normally on) | T1-b disabled power-down to avoid exit latency between bursts. May increase idle power. |
| UMC → DDR Controller Configuration → Memory Context Restore (also Ai Tweaker) | Auto | T1 convenience only. Enabled skips warm training; disable if boot loops occur, especially with high-capacity or 4-DPC kits. |
| DDR Training Runtime Reduction, DDR5 Nitro Mode, `M_ORDERING` | Not verified | Training, stability and ordering controls. Leave Auto; no demonstrated sequential-read gain. T3. |
| UMC → DDR MBIST Options → DDR Healing BIST (Memory Healing BIST) / DDR RAS → ECC Configuration → Memory Clear | Disabled / Auto | Boot-time repair/clear only. Enabling can lengthen POST. |

### 3.2 Channel population and interleaving

All eight channels were populated (§1). Keep interleaving.

| Path (Boot 0: Auto) | Why |
|---|---|
| DF → Memory Addressing → Memory interleaving | NPS1 spreads traffic over eight channels. **Never disable**: a contiguous stream could hit one channel and lose up to 8×. |
| UMC → DDR Addressing Options → Chipselect Interleaving | Uses both ranks for bank parallelism. |
| UMC → DDR Addressing Options → Address Hash Bank / CS / Rm / Subchannel, BankSwapMode | Avoid pathological strides. E25 already read contiguous 21.8 MiB experts at 124 GB/s. |
| DF → ACPI → ACPI SRAT L3 Cache As NUMA Domain | Effectively disabled (default). Enabled exposes each CCD to `numactl`/OpenMP without changing interleaving. Schedulers may infer false locality. T1-a. |

### 3.3 NUMA / NPS

**DF → Memory Addressing → NUMA nodes** (manual: NUMA nodes per socket, Auto/NPS0/NPS1/NPS2/NPS4) was Auto, effectively NPS1. **AMD Overclocking → NPS Mode** also lists Auto/NPS1/NPS2/NPS4 in the manual. Use one path.

T1-a proposed NPS2, two four-channel groups. Local placement might shorten I/O-die paths (estimated 0–5% gain). NPS4 would leave nodes without cores. Under NPS2, roughly half the 136 GiB kt expert arena could be remote per thread; `numactl --interleave=all` approximates NPS1. Engram pages follow first touch. Check SGLang staging buffers and repeat E4b DMA with each GPU's local and remote memory. Revert to Auto if placement hurts. **Not trialled here.**

### 3.4 CCD / CCX / core topology and SMT

| Control | Boot 0 and decision |
|---|---|
| CPU → Thread Enablement → SMT Control / AMD Overclocking → SMT Control | Auto, 32 threads. Keep on: 16 kt workers use the cores; SGLang, NCCL polling and Engram WILLNEED use siblings (E21: 18–21 runnable). A T1 off-test needs `KT_CPUINFER=14` and fewer Engram threads. |
| AMD Overclocking → CCD Bit Map Down Core | All cores available. Removing cores costs compute without adding a CCD link. |
| CPU → Core Performance Boost / AVX512 | Auto, on. Boost matters to export; MXFP4 CPU kernels use AVX-512. |
| CPU → Prefetcher settings → L1 Stream / L1 Stride / L1 Region / L2 Stream / L2 Up-Down | Auto. Keep on for sequential reads (E25: 62 GB/s with two threads). |
| CPU → Streaming Stores Control | Auto. Don't disable: non-temporal write/copy reached 97/136 vs 78/115 GB/s. |

SMT availability isn't a reason to run 32 kt workers. E25 SMT-all read 118.6 vs 125 GB/s; expert-rows 91.8 vs 124. In E26 A1, 14 vs 16 workers gave 33.3 vs 33.8 wall tok/s; 24 lost 12%, 30 fell to 4.9 tok/s.

### 3.5 Determinism, power and boost limits (PBO / PPT / TDC / EDC / TjMax)

| Control | Boot 0 and decision |
|---|---|
| SMU → Determinism Control | Auto (normally Power: boost up to PPT). Performance trades peak speed for repeatability. T1 variance test only. |
| SMU → TDP Control, PPT Control / PBO Manual → PPT/TDC/EDC Limit | SMU controls Auto; socket cap measured 350 W, individual limits unread. Lower PPT (e.g. 280 W) only for a thermal/PSU budget (then 1,500 W with two 325 W GPUs); slower sustained export. Raising stock limits is T3. |
| Ai Tweaker / AMD Overclocking → Precision Boost Overdrive | Auto, CPU Fused Boost Clock Limit 5450 MHz. Disabled retains stock limits. Enabled/Manual/Enhancement can exceed warranty limits. No need for T3 boost. |
| Precision Boost Overdrive options | Per Core Power Offset Disabled; Medium Load Boostit, Peak Current Control, Disable Current Limiter, PBO Scalar, Boost Clock Override and Per-Core Boost Clock Limit Auto. |
| PBO → Curve Optimizer / Curve Shaper | Shaper Min Frequency – Low Temperature Enabled, sign +, magnitude 0; other 14 regions Auto. No offset. Undervolting is T3 and can fail silently. |
| PBO → Platform Thermal Throttle Limit / SMU → TjMax Control | Auto (95 °C class). Keep stock; §5 stops earlier. |

#### What "AI" means on this board, and whether to use it

Leave **Ai Tweaker → AI Features** and CPU Core Ratio on Auto. ASUS AI Overclocking (`AI Optimized`) scores silicon per CCD and the cooler, not the workload. Its **prediction**, PBO Enable / Fmax +100 MHz / OCVID 1.306 V, **wasn't applied**. That's T3 core tuning, not FCLK. Even a 100 MHz increase is under 2% at 5450 MHz. E25 peaked at 144 W and Tctl 57 °C; liquid cooling gave headroom, not a reason to raise limits.

### 3.6 CPPC, P-states, C-states, fabric and SoC power management

| Path / setting | Boot 0 | Effect and limits |
|---|---|---|
| SMU → CPPC / CPPC Preferred Cores | Auto, on | Keep `amd-pstate-epp` and `prefcore`; disabling can force `acpi-cpufreq`. |
| CPU → Global C-state Control | Auto, C1/C2 visible | T1: test `cpuidle.off=1` or `idle=poll` in the OS first. Disabling can add 20–40 W idle. kt spins; E21 run-queue wait ≤ 0.22 ms/step. |
| SMU → APBDIS | Auto (normally 0, Algorithmic Performance Boost on) | 1 holds the fabric at its top P-state between ≈ 40 CPU bursts per step. Expected risk: +10–20 W idle. T1-b. |
| AMD Overclocking → SoC/Uncore OC Mode | Auto | Help describes forcing maximum specified fabric/memory clocks. Alternative to APBDIS=1; **never set both**. Prefer CBS. |
| SMU → Power Profile Selection | High Performance Mode (default) | T1-b used Maximum IO Performance Mode, owner-confirmed. Expected PCIe gain ≤ 2%. Efficiency was not confirmed in the dropdown. |
| SMU → DF Cstates / DF PState Frequency Optimizer | Auto / Auto | Disabling DF sleep trades idle power for lower wake latency. Leave the frequency table Auto with APBDIS=1. **No DF PState Latency Optimizer on 1317.** |
| SMU → BoostFmaxEn / HSMP Support | Auto / Auto | Keep boost cap and Linux power/clock telemetry. PCIe idle policy is in §3.7. |

### 3.7 PCIe Gen5, bifurcation, IOMMU, ACS, Above-4G, Resizable BAR, SR-IOV

The first two rows are under **Advanced → Onboard Devices Configuration**; the next two under **Advanced → PCI Subsystem Settings**. E4/E25 reached 57 GB/s H2D per card, 114 together. A Gen4 fallback would halve export speed.

| Control | Boot 0 and decision |
|---|---|
| PCIE Speed Control → `PCIEX16(G5)_1 … _7`, `M.2_1 … _4`, Chipset, `SLIMSAS_1/_2` Link Mode | PCIE Speed Control Disabled (performance), all Link Mode fields Auto. Options Auto/GEN1–GEN5. Gen5 x16 negotiated under load. GEN5 on the two GPU slots only was an optional control; GEN4 only to diagnose errors. |
| `PCIEX16(G5)_n Bandwidth Bifurcation` | Slots 1–4 and 6 PCIE X16 Mode (default), 5 PCIE X8 Mode, 7 not shown. Neither x16 GPU was in 5; actual slots unrecorded. Check physical slots before expansion. x8x8 / x4x4x4x4 (RAID) split lanes for risers or NVMe, not GPUs. |
| Above 4G Decoding / Re-Size BAR Support | Inferred enabled from 128 GiB BAR1 per card (defaults Enabled / Auto). Keep both: 96 GB VRAM mapping, pinned staging and NCCL P2P depend on it. Otherwise mapping can fail or shrink to 256 MiB windows. |
| SR-IOV Support | Not observed; default Disabled. Virtual functions consume BAR space without helping bare-metal containers. |
| NBIO → IOMMU/Security → IOMMU | Auto, on. Disabling removes DMA isolation and can break `nvidia-peermem` checks. T1 OS test: `iommu=pt` in GRUB for identity-mapped host DMA with VFIO retained; compare small NCCL transfers, then remove to revert. |
| NBIO → PCIE → ACS Enable | Auto. ACS can redirect peer traffic via the root complex. P2P worked, but the NCCL path wasn't recorded. Capture `nvidia-smi topo -p2p r` and `NCCL_DEBUG=INFO` before testing ACS. Disabling weakens VFIO isolation. |
| NBIO → PCIE → ARI Enumeration/Support (PCIe ARI Support), Ten Bit Tag, Enable AER Cap | Auto. Keep endpoint negotiation, outstanding-request tags and PCIe error reporting. |

**No PCIe Speed PWM Control** under NBIO → PCIE on 1317. The idle downshift is consistent with driver/ASPM policy. T1-c targeted the tens to hundreds of µs a retrain might add to first DMA, not steady throughput.

### 3.8 Thermal and fan control

**Monitor → Q-Fan Configuration** has per-header curves and Optimise All. Monitor also lists temperature sources and Chassis Intrusion. Keep the CPU curve (Standard default). T1 case options: Standard, Turbo or a custom curve keyed to motherboard/PCH temperature; more noise for cooler intake. The owner added three case fans. The cards controlled their own fans (T2.9: 34–73%; GPU 42 °C idle, sustained GLM 89 °C at 325 W).

### 3.9 ECC, RAS, scrubbing

Under **UMC → DDR RAS** unless noted. DDR5 in-DIMM Error Check and Scrub (ECS) handles background scrubbing. **No host Patrol Scrubber Control on 1317.**

| Control | Boot 0 | Effect and limits |
|---|---|---|
| ECC Configuration → DRAM ECC Enable, DRAM ECC Symbol Size, Address XOR after ECC | Auto; EDAC `mc0` active | **Never disable ECC.** Watch both corrected (CE) and uncorrectable (UE) counts. Memory Clear: §3.1. |
| Data Poisoning / ECC Configuration → DRAM UECC Retry | Auto / Disabled; Max UECC Error Replay 8 | Poisoning marks bad lines for the consuming process. Leave defaults. |
| DRAM Scrubbers → DRAM ECS Mode, DRAM Redirect Scrubber Enable, DRAM Scrub Redirection Limit | All Auto | Keep ECS Auto on supported DIMMs. T1-d enabled redirect to rewrite a line on correction. |
| DRAM Corrected Error Counter Enable | Disable (default); Interrupt Enable True, Leak Rate 7, Start Count FFF5 | T1-d used NoLeakMode, cumulative interrupt after ≈ 11 CEs on one rank. LeakMode decays and catches bursts. No plain `Enable` option. EDAC `ce_count` works independently; **don't wait for the interrupt**. |
| Write CRC / Read CRC / RCD Parity | Disabled / Disabled / Enabled; Max RCD Parity Error Replay 8 | Leave profile defaults. CRC can cost bandwidth; diagnostic only after stopping for CEs. |
| DRAM Boot Time Post Package Repair / Memory Error Injection | Disable / Auto | Leave unchanged. |
| UMC → DDR Security → TSME | Auto; AES-256, Data Scramble Enabled | Effective encryption unknown (Auto usually off). If active, it adds latency. T1-d explicitly disabled TSME; cold boot for the memory map. Don't assume another host permits disabling encryption. |

### 3.10 Workstation and recovery controls

For HPC policy see §§3.2–3.3 (topology), §§3.5–3.7 (power and I/O). Single socket: no xGMI, cross-socket interleave or IBS/preferred-I/O socket selection. **Tool** includes ASUS User Profile 1–8, EzFlash and BIOS Image Rollback. Use §5 for profile recovery or CrashFree BIOS 3.

## 4. What is *not* a BIOS problem (so it is not in the matrix)

- Only a CPU change adds CCD links (H1: 4, 8 or 12 CCDs). Placement or another GPU can reduce CPU expert work (T3.6g/T3.6g2).
- D=4 deferral hides the ≈ 0.45 ms E21 per-layer wait. Boot 1 points to kt GEMV and submit/sync overhead, not fabric wake-up. E22 export at 51.8 GB/s was core-bound (16 × ≈ 3.2 GB/s).
- Huge pages are OS policy (T1.6). E25 streaming reads differed ≤ 1% between 4 KiB and 2 MiB; random Engram accesses and large page tables are a different workload.

## 5. Conservative experimental protocol

**Every change needs owner approval, including T1. Only the owner enters setup, changes firmware or reboots.** The agent may prepare measurement commands. Use a quiet maintenance window (§8). Old trials that stopped early are not permission to skip a gate.

1. **Preserve the baseline.** Tool → ASUS User Profile → save the known-good settings with date and BIOS version (then slot 1, `baseline-1317`). Never overwrite a fallback. Photograph every Ai Tweaker, Advanced → AMD CBS (CPU, DF, UMC, NBIO, SMU) and AMD Overclocking screen privately. Run `bash scripts/bios-inventory.sh > evidence/bios-trials/<date>-baseline.txt` with the date substituted. Owner: `sudo dmidecode -t memory` for speed and voltage fields.
2. **Measure before changing anything.** Run `python3 scripts/bench-dram-suite.py --only scaling,patterns,expert` and separately `--only gpu-dma --gpu-dma 0,1`; `scripts/test-kt-one-layer.py --bench-cold` T=1; hybrid C1/C3/C4 (`bench-decode.py --distinct-prompts`), E22 32K prefill, `nll-score.py --compare evidence/e21-kt-fixed-floor/nll-d0.json`, `verify.py --context 16384 --needles 3`. Record EDAC `ce_count`/`ue_count`, `sudo journalctl -k | grep -icE 'mce|edac|ecc|xid'` and `nvidia-smi topo -p2p r`.
3. **One logical group per boot.** Save the exact approved changes to a separate free slot (2–8) before Save & Exit. Cold boot (power off, wait 10 s, on) for memory frequency, timings, voltages, FCLK/UCLK, NPS, interleaving or TSME. Warm reboot suffices for SMT, C-states, APBDIS, Power Profile, PCIe policy, scrubbers or fans alone.
4. **Check immediately after POST.** Require clean training, intended `dmidecode` speed and `numactl -H` node count, only intended inventory differences, unchanged EDAC and no new MCE/EDAC/ECC errors in `journalctl -k -b`. Confirm live clocks after every POST with `python3 scripts/hsmp-clocks.py`; add `--watch 1 --n 30` at idle and under load. Don't infer success from Auto.
5. **Stress T2/T3 before applications.** `memtester` on ≥ 200 GiB or `stressapptest -M 200000 -s 1800` (30 min). Recheck EDAC and the kernel log. Stop on any new CE, UE, MCE or stress error.
6. **Run application checks in order.** E25 `--only scaling,expert --iters 3` → cold kt T=1 → serve C1/C3/C4 and 32K prefill → absolute ΔNLL < 0.002 vs `nll-d0.json` → 16K three-needle verification → ≥ 20K-token mixed C1–C4 distinct-prompt soak (E24), zero NaN/assert/Xid. Log socket power (`amd_hsmp` hwmon), Tctl, per-core clocks and GPU power/temperature (`bench-power-sweep.sh` sampler) throughout.
7. **Record success or failure** in `evidence/bios-trials/<date>-<group>/`: suite, kt, decode and NLL JSON, clocks, inventory diff and redacted journal excerpt. Add the settings, slot, decision and evidence to §7. Change the E25 table only outside its min–max spread.
8. **Roll back.** Tool → ASUS User Profile → load the saved baseline (slot 1) or last known-good fallback → Save & Exit → cold boot → repeat step 4. Check `journalctl -k -b -1` for the failed boot; redact hostname and PPIN.

**If POST fails:** allow automatic retraining/safe-mode POST or use Safe Boot to recover setup, then restore the baseline. If necessary, follow the [Clear CMOS procedure](research/BIOS-TIER3-OVERCLOCK-RESEARCH.md#42-rollback-on-this-board): turn off, unplug, press rear **CLR_CMOS**, reconnect, start and hold Delete. **Never clear CMOS during BIOS FlashBack.** Reload the saved baseline or re-enter settings from photos if the profile didn't survive. Cold boot and repeat step 4.

**Corrupted image:** use **CrashFree BIOS 3** with the correctly renamed BIOS file on USB per the manual, or **Tool → BIOS Image Rollback** to the previous version if available (§1.1).

### Stop criteria (abort the trial, roll back, record the reason)

| Signal | Stop when | Check |
|---|---|---|
| Corrected ECC | Any `ce_count` increase in T2/T3 or during the soak. Record and investigate even an isolated T1 CE. | `/sys/devices/system/edac/mc/mc0/ce_count`, `journalctl -k` |
| Uncorrectable ECC or machine check | **Any UE or MCE, even a corrected MCE with clean EDAC. No further trials until the cause is understood.** | `ue_count`, `mcelog`/`rasdaemon`, `journalctl -k -p err`, `Hardware Error` lines |
| Training / boot | One failure, retry, missing or safe-mode POST, or wrong speed/clock. | POST, `dmidecode`, HSMP |
| Thermal | CPU Tctl ≥ 90 °C, sustained package clock below base under load, or GPU thermal flag samples > 0. | Suite clocks, `bench-power-sweep.sh`, `nvidia-smi -q -d PERFORMANCE` |
| Power | PSU input approaching 1,400 W. | `corsairpsu` hwmon |
| Runtime | Any NaN, assertion or Xid at any stage. | Server log, `journalctl -k \| grep -i xid` |
| Quality | Absolute ΔNLL ≥ 0.002 or any missed needle. | `nll-score.py --compare`, `verify.py` |
| Performance | Split ×16 read median < 121 GB/s (E25 min 121.4) or C1 wall tok/s down > 3% vs same-day baseline. | E25 suite, bench-decode JSON |

## 6. Staged trials and decisions

The September plan (T1.11) is closed. These are hypotheses and decisions, **not a sequence to run**. [§7](#7-trial-log) gives the measurements. T1-a and T1-c were proposals; the owner combined T1-d and T1-b in Boot 1, so their individual effects weren't isolated.

| Trial | Settings (paths in §3) | Original test and decision |
|---|---|---|
| T1-a, topology | NUMA nodes per socket = NPS2; ACPI SRAT L3 Cache As NUMA Domain = Enabled; cold boot | Expect two nodes × eight cores, 63–66 GB/s local, 125–131 combined. Compare default against `numactl --cpunodebind=0 --membind=0` for CCD0 and `--interleave=all` for split rows. Screen with kt and C1/C4 before any soak; reject if placement hurts. Not run. |
| T1-b, fabric latency | SMU: APBDIS = 1, DF Cstates = Disabled, Power Profile Selection = Maximum IO Performance Mode. DDR Power Options: Power Down Enable = Disabled. DF PState Frequency Optimizer and SoC/Uncore OC Mode stayed Auto. | Forecast 125 ± 2 GB/s, kt T=1 1.08 → 1.0–1.08 ms, wait 470 → 420–470 µs, C1 wall 36 → 36–39, idle +10–30 W. Planned checks: `step-profile.py`/`gap-context.py`, NLL and needles. Kept as neutral; no measured idle penalty. |
| T1-c, idle PCIe | OS first: `pcie_aspm=off` via GRUB, restore previous policy to revert. No BIOS power toggle needed (§3.7). | Check idle `lspci` for 32 GT/s, E22 32K TTFT/export, C1/C4 and NCCL trace or `nccl-tests`. Expected 0–2% off ≈ 4.6 s fixed chunk cost. Not run. |
| T1-d, RAS | DRAM Redirect Scrubber Enable = Enabled; DRAM Corrected Error Counter Enable = NoLeakMode, other counter fields unchanged; TSME = Disabled. Cold boot. | Expect ≤ 1% cost, split ×16 ≥ 121 GB/s, EDAC 0/0. Kept. |
| T2-a, JEDEC (H2) | Slot 2 with Ai Overclock Tuner = Auto. Cold boot, full §5 planned. | Forecast cooler DIMMs, more ECC margin, 125 ± 2 GB/s, ≈ 63 per CCD, ≈ 235 with DMA and flat kt. Boot 2 lost CPU bandwidth; Boot 3 restored EXPO. |

### Tier 3: which clock limited CPU reads?

The owner's 2026-09-23 approval in principle did **not** authorize arbitrary settings. One exact owner-approved set per cold boot. Clock-only trials kept voltages Auto. **Any CE, UE, MCE or training failure ends the tier: roll back, don't add voltage.** Manual voltage was a separate last tier requiring fresh approval for each value set. Never combine fabric trials with manual DRAM voltages or timings. No daily-safe Threadripper voltage ceiling was established.

[E27](../plan/EXPERIMENTS.md) required clean training, two clean cold boots, ≥ 4% per-CCD read gain, ≥ 2% C1 wall gain, zero CE/UE/MCE/Xid and §5 stress, quality and soak checks. See the [research notes](research/BIOS-TIER3-OVERCLOCK-RESEARCH.md) for source limits and [additional Tier 3 stops](research/BIOS-TIER3-OVERCLOCK-RESEARCH.md#43-non-negotiable-stop-criteria), including AER, unexplained heating or > 5% regressions. The stricter §5 thresholds still apply.

| Test | What it separated | Outcome |
|---|---|---|
| T3-0 (Boot 3) | Live HSMP baseline without another reboot: FCLK 2000 / MCLK 3200 MHz at EXPO 6400. | Controller peaked at 174 of 410 GB/s. UCLK remained unknown. |
| T3-a: T3-F1 | At EXPO 6400, UCLK Auto, change only FCLK. Model: +5% per 100 MHz, ≈ 131/137 GB/s at 2100/2200. | 2100 failed twice on Auto voltage (Boots 4–5). No bandwidth measurement. **T3-F2 (2200) cancelled.** |
| T3-b: T3-M1 | Raise memory speed above EXPO, retaining profile timings/voltage and verifying fixed FCLK. | DDR5-6600 gained 0% per CCD (Boot 6). **T3-M2 (6800) cancelled.** No case for manual memory voltage/timing tests. |
| Tier 3c: T3-F1v / T3-F2v | Separately approved SoC-side trials after both Auto-voltage tests closed. | 2100 worked (Boots 7–9); 2200 failed twice (10–11). Boot 12 qualified slot 3 at 2100. Slot 2 remained the fallback. |

At ≈ 17 ms of CPU work per 35 ms step, even +10% bandwidth projected only ≈ +5% C1. Slot 3 changed the projection from `--dram-gbps 125` to `--dram-gbps 131` (modeled CPU bound 50–55 → ≈ 53–58 tok/s), not a measured serving rate.

## 7. Trial log

Boots 0–1 were on **2026-09-22**; Boots 2–12 on **2026-09-23**. Bandwidth is GB/s; decode pairs are **summed / wall tok/s**. Clocks are **FCLK / MCLK in MHz**. Sample counts and peaks refer to the reported test windows; some raw logs run longer.

Boot links open the evidence directories. Compare `suite-cpu*.{json,txt}`, `hsmp-idle.*`, `hsmp-under-suite.txt` and `layer5-gpu208-cpuslots*.json` where available. Boot 1 also has `suite-gpu-dma.*` and `serve-c134-d4-specoff.*`; Boot 7 has `decode-c{1,3,4}.json`, `hsmp-during-c1.*`, `gpu-during-*.csv`, `verify-c4.json`, `nll.json`, `prefill-32k.json` and `launch.txt`.

### Boots 0–1: slot 2 improved some host reads, not C1

[Boot 0](../evidence/e25-dram-revalidation/) was slot 1 (§§1–3), EDAC 0/0, live FCLK unknown. [Boot 1](../evidence/bios-trials/2026-09-22-boot1-t1bd/) cold-booted **T1-d + T1-b** exactly as in §6, leaving Ai Tweaker and FCLK unchanged. The owner saved slot 2.

- One node, POLL/C1/C2, GPU idle 2.5 GT/s x16. Only inventory change: 59 → 51 IOMMU groups, same 76 devices. EDAC 0/0 before and after, no MCE/Xid. Idle Tctl 35 °C, socket 73.7 → 66.7 W.
- E25 rerun (8 GiB, six iterations): 33/35 rows within ±2%. Split ×16 read 125.0 → 126.3, write/write-nt 78.4/97.0, copy-nt 137.2, triad 123.7, expert-rows 120–125. Under two GPUs' DMA, CPU 121.2 → 125.5 plus 57.0 + 57.0 = **239.5**, erasing the 3% penalty.
- Single-thread read **39.9 → 55.0 (+38%)** (ranges 38.7–42.8 vs 54.5–56.7); SMT ×32 expert-rows **91.8 → 115.5 (+26%)** (86–98 vs 104–118). Both suggest lower loaded latency. Cold kt (E21, 208 GPU experts, 40 iterations) stayed within ±5%: three CPU slots/token T=1 0.590 → 0.603 ms, T=8 4.12 → 3.97; six slots 1.138 → 1.083 and 7.70 → 7.76.

E23 R0 comparison: `serve-hybrid.sh`, D=4, 208 GPU experts, 32K, speculation off, 325 W; `bench-decode.py --concurrency 1,3,4 --max-tokens 512 --runs 3 --warmup 1 --distinct-prompts`.

**Erratum, September 23: the old C3/C4 numbers are invalid.** kt-kernel bug C returned correct CPU experts only for row 0 of the bs=4 graph; bs=3 padded into that graph. The patched baselines below aren't Boot 1 reruns. Only C1 and the host tests support the latency conclusion. Remeasure before claiming a batching effect.

| Load | R0 | Boot 1 | TTFT (s) | Interpretation / patched baseline |
|---|---:|---:|---:|---|
| C1 | 38.73 / 36.01 | 39.09 / 36.30 | 1.02 | +0.8% wall, noise |
| C3 (invalid) | 111.7 / 98.2 | 112.9 / 97.0 | 1.98 | Patched 38.3 / 35.8 (12.8 per stream) |
| C4 (invalid) | 148.3 / 131.9 | 150.5 / 132.6 | 1.88 | Patched 50.8 / 47.0 (12.7 per stream) |

Cold relaunch took 3 min 15 s (GPU weights 46 s, CPU experts ≈ 2 min from NVMe, capture 18 s; 7.1 GiB free/card). GPU temperatures in the 60s °C vs earlier 84–89 °C were an owner observation, not sampled. Both `/start_profile` traces lacked CUPTI kernels; E20's 470 µs was D=0, not D=4. The kt compute (0.19 ms/token×expert) and handshake explanation remains an inference. Kept RAS; latency policy was first to revert if isolation was needed.

### Boots 2–3: JEDEC lost bandwidth; EXPO restored it

[Boot 2](../evidence/bios-trials/2026-09-23-boot2-t2a-jedec/) used slot 3 **temporarily** for T2-a (owner confirmed 4800 MT/s). [Boot 3](../evidence/bios-trials/2026-09-23-boot3-expo-restored/) reloaded slot 2 (6400 via `dmidecode`). Both cold boots had EDAC 0/0 and reset GPUs to 300 W. Boot 2 had one node and no MCE.

| Six-iteration host suite | Boot 1 | Boot 2 | Boot 3 |
|---|---:|---:|---:|
| Per CCD | 63.1 | 56.4 (−11%) | 62.2–63.1 |
| Socket read | 125–126 | 111–114 (−9 to −12%) | 125–126 |
| Split ×2 read | 104.7 | 91.2 | 108.4 |
| Write / copy / triad | 78 / 115 / 124 | 70 / 94 / 102 | 78.4 / 115.2 / 122.9 |
| Copy-nt / expert-chunk | 137 / 121.8 | 121 / 109.5 | 136.2 / 121.7 |
| Expert-rows / SMT ×32 | 120–125 / 115.5 | 110–113 / 64.7 (50–87) | 121–125.6 / 117.1 |

Boot 2 cut MEMCLK 25%. Cold kt layer 5 (208 GPU experts, 16 threads) T=1 went 0.603 → 0.681 ms (+13%); T=2/3/4/8 +12/+12/+11/+10%. No serve on either boot: the ≈ 2 ms/step cost (≈ −5% C1) was projected. Boot 3 recovered the baseline and supplied T3-0: **2000/3200 in 52/52 samples** idle and under load. Controller copy traffic peaked at 174 GB/s including read-for-ownership, not a CPU read result.

### Boots 4–5: 2100 on Auto voltage failed despite clean DRAM

[T3-F1 evidence](../evidence/bios-trials/2026-09-23-boot4-t3f1-fclk2100/): only FCLK changed from slot 2, unsaved. Both cold boots passed POST and DRAM training. At 1.0–2.7 s the kernel began logging ≈ 500 **corrected machine checks/s**: 127,156 and 70,871 `Hardware Error` lines in 32 s and 23 s, plus `mce_gen_pool_process hogged` warnings.

Every event implicated bank 16 **Global Memory Interconnect PCS Unit**, Ext. Error Code 6, status `0x9820000000060150` (corrected, MiscV, SyndV), IPID `0x0000024113309200`, syndrome `0x0000812d4a000000`, FRU `Perr S0:T000:B10`, `tx: INSN, mem-tx: IRD`. DRAM EDAC was 0/0. No shell, so HSMP never confirmed 2100. **Stop under §5.** The owner restored slot 2: 2000/3200, EDAC 0/0, zero MCE. See `mce-summary.txt`, `hsmp-after-revert.*`, `edac-after-revert.txt`.

### Boot 6: DDR5-6600 booted cleanly but failed the performance gate

[T3-M1](../evidence/bios-trials/2026-09-23-boot6-t3m1-memclk6600/): only Memory Frequency changed from slot 2, unsaved. EXPO timings/1.40 V still selected; FCLK, UCLK and voltage controls Auto. First training succeeded. HSMP **2000/3300 in 86/86 samples**, EDAC 0/0 before and after, no hardware errors. Controller peak 159 GB/s.

| Metric vs Boot 3 | 6400 | 6600 (repeat where shown) |
|---|---:|---:|
| Per-CCD / socket read | 62.7 / 125.7 | **62.7 / 125.6** |
| Expert-chunk / rows | 121.7 / 122–125 | 121.8 / 120–125 |
| One-thread read | 56.7 | 50.9 / 52.0 |
| Split ×2 read | 108.4 | 97.2 / 99.1 |
| Copy ×16 | 115.2 | 104.6 / 105.0 |
| Triad | 122.9 | 114.4 / 114.6 |
| Copy-nt ×8 | 69.7 | 67.8 |

Saturated write/write-nt/copy-nt stayed within ±0.5%. The slower latency-sensitive rows (−3 to −10%) suggest relaxed timings or UCLK 1:2; neither was measured. The Zen 4 divider rule above DDR5-6000/6400 isn't evidence for Zen 5.

Cold kt layer 5 (208 GPU experts, three CPU slots/token, 40 iterations) T=1 0.603 → 0.589 ms (−2.3%); T=2/3/4/8 +2.4/−0.2/+0.3/+1.7%, within ±2–5% spread. The 0% per-CCD gain failed the ≥ 4% gate. No C1 serve or 30-min stress; the owner reverted to slot 2.

### Boots 7–12: separate SoC-voltage trials and recovery

**Recorded values, not voltage recommendations.** The owner used EXPO 6400 (1.40 V profile), UCLK Auto and Boot 1 policy. VDDG CCD and VDDG IOD had the same setting. On every successful cold boot HSMP read 2100/3200 at idle and throughout the suite, with zero `Hardware Error` lines and EDAC 0/0.

| Boot | FCLK set (MHz) | VSOC (V) | VDDG (mV each) | Result |
|---|---:|---:|---:|---|
| [7, T3-F1v](../evidence/bios-trials/2026-09-23-boot7-t3f1v-fclk2100-vddg1050-vsoc1200/) | 2100 | 1.20 | 1050 | Clean first try, suite 61/61, C1 120/120. Candidate only. |
| [8, first reduction](../evidence/bios-trials/2026-09-23-boot8-t3f1v-floor-vddg1000-vsoc1100/) | 2100 | 1.10 | 1000 | Clean first try, 69/69. Not saved. |
| [9, final reduction](../evidence/bios-trials/2026-09-23-boot9-t3f1v-floor-vddg950-vsoc1050/) | 2100 | 1.05 | 950 | Clean first try, 85/85. Owner saved as slot 3 before Boot 10. |
| 10, T3-F2v | 2200 | 1.05 | 950 | Failed after GRUB. |
| 11, T3-F2v | 2200 | 1.10 | 1000 | Failed after GRUB. No higher voltage allowed. |
| [12, slot 3 reloaded](../evidence/bios-trials/2026-09-23-boot12-slot3-2nd-cold-boot/) | 2100 | 1.05 | 950 | Clean, 60/60. Second cold boot at the final settings. |

**Host comparison.** Suite medians in GB/s, cold kt in ms. Boot 12 is the recovery run.

| Measurement | 3 (Auto) | 7 | 8 | 9 | 12 |
|---|---:|---:|---:|---:|---:|
| CCD0 / CCD1 ×8 read | 62.2 / 62.7 | 66.0 / 66.4 | 66.0 / 66.3 | 65.2 / 66.3 | 66.0 / 66.2 |
| Socket ×16 read | 125.1 | 132.0 | 131.3 | 130.9 | 130.8 |
| Best split read (first pass) | 125.7 | 132.0 | 132.8 | 131.7 | 130.8 |
| Write-nt | 96.9 | 102.5 | 102.6 | 102.4 | 102.3 |
| Copy-nt | 136.2 | 140.4 | 140.4 | 140.8 | 140.4 |
| Triad | 122.9 | 125.5 | 125.7 | 125.4 | 125.8 |
| Expert-chunk 2 MiB | 121.7 | 127.2 | 129.4 | 127.0 | 130.0 |
| kt T=1 | 0.603 | 0.582 | 0.581 | 0.583 | 0.575 rerun |
| kt T=4 / T=8 | — | 2.002 / 3.836 | 2.001 / 3.803 | 2.001 / 3.849 | 2.005 / 3.941 rerun |
| Idle socket (W) | 57–65 | 87–92 | 67–72 | 64–68 | 67–71 |
| Suite peak socket (W) | 152 | 191 | 172 | 165 | — |
| Suite max Tctl (°C) | 53 | 62 | 54 | 61 | — |

#### Boot 7: faster decode, higher power

Per-CCD read rose **62.7 → 66.4 (+6.0%)**, split ×16 **125.1 → 132.0 (+5.5%)** vs predicted 66/131. CCD0 ×2/4/8 read 65.3/66.2/66.0; split ×4/8/12 131.9/131.3/130.9. Write 78.4 → 81.5, write-nt +5.8%, expert-chunk +4.6%, expert-rows 122–126 → 125–131 (+3.2 to +5.1%). Controller peak 176. Same kt test as Boot 6: T=1/2/3/4/8 improved 3.5/3.3/3.1/4.3/3.3%.

The ≈ 45 min covered host tests, model load, decode, NLL and prefill. `serve-hybrid.sh` used 226/158, `MEM_FRACTION_STATIC` 0.96, bs 1–4, D=4, speculation off. The 300 W cap didn't bind vs E28 at 325 W: GPU peaks 152/160 W C1, 123/137 C3/C4, 143/148 prefill.

| Test | E28 | Boot 7 | Change |
|---|---:|---:|---|
| C1 | 41.23 / 36.08 | **42.61 / 37.19** | +3.3% / +3.1%; TTFT 0.91 → 0.907 s |
| C3 | 53.04 / 48.72 | 54.92 / 50.44 | +3.5% wall |
| C4 | 56.18 / 51.91 | 58.19 / 53.87 | +3.6% / +3.8% |
| 32K prefill (tok/s, TTFT) | 845, 38.1 s | 846, 37.9 s | Unchanged |

Batch consistency passed (minimum pairwise prefix 310 characters). ΔNLL vs E22 stream +0.00182 nats/token, z −0.48, 143/148, identical to E28. C1 socket median ≈ 206 → 277 W, peak 270 → 323 W (comparable, not identical windows): ≈ +65 W for +1.1 wall tok/s. This was **Boot 7's** serve, not a throughput rerun at Boot 9's voltages.

#### Boots 8–9: same speed at lower power

The two approved reductions cut idle/suite peak cost from ≈ +25/+40 W to **≈ +7/+13 W** vs Auto. Boot 9's read rows ran at 42 °C; 61 °C came late in expert-rows. The owner allowed no further reduction after Boot 9, even if clean. Any MCE required rollback and a stop. This was a test floor, **not** a measured minimum or lifetime margin.

| Boot 9 stress | Result | HSMP FCLK 2100; median / peak socket |
|---|---|---|
| 30 min `stressapptest -M 200000 -s 1800 -m 16 -W` | PASS, 249 TB copied and byte-verified in 1800 s at 138 GB/s, zero hardware incidents/errors | 367/367; 163 / 178 W |
| 20 min `stress-ng --cpu 8 --cpu-method all --matrix 8 --matrix-method all --vm 4 --vm-bytes 32G --verify` | PASS 20/20, none failed, Tctl ≈ 82 °C peak, no throttling | 256/256; 234 / 279 W |

Both ended with zero hardware errors and EDAC 0/0. Byte verification checks transfers that DIMM ECC can't cover.

#### Boots 10–11: both 2200 attempts failed

The owner saw POST, training and GRUB both times, but neither kernel booted. `journalctl --list-boots` has no entry for either attempt. This suggests insufficient operating margin after training; no OS measurement confirms the clock or cause. **No 1.20 V / 1050 mV attempt at 2200 was allowed.** The owner ended the test and restored slot 3.

#### Boot 12: slot 3 qualified

The first kt T=1 median was **5.997 ms** (min 0.446; T=2/3/4/8 1.094/1.595/2.015/3.868). An immediate rerun gave **0.575/1.103/1.542/2.005/3.941 ms** at T=1/2/3/4/8. Both files were retained; the outlier didn't recur.

The first soak launch failed at graph capture because of the NaN probe, not BIOS (E27). The [served soak](../evidence/bios-trials/2026-09-23-boot12-slot3-2nd-cold-boot/soak/) passed that day: **141,312 decoded tokens** across C1–C4, batch consistency passed, ΔNLL +0.0018 vs E22 stream (z −0.48), 16K prefill ≈ 860 tok/s, zero NaN/Xid/MCE, EDAC 0/0, FCLK 2100 in 781/781 samples.

That qualified the historical D=4, bs ≤ 4 profile: **slot 3 = Boot 1 policy + EXPO 6400 + Boot 9 settings**. Slot 2 retained FCLK Auto (2000), SoC voltages Auto. Neither result qualifies BIOS 1405.

## 8. Owner checklist before the first trial

- [ ] Reserve an approved maintenance window. Check `docker ps`. No model should be serving, GPUs must be idle and no benchmark can be running.
- [ ] Save the known-good profile and private photos (§5 step 1). Confirm the recovery path. Collect the owner-only baselines in steps 1–2.
- [ ] Approve the exact settings, rollback slot and stop criteria. Only the owner changes setup or reboots. For T3, record live baseline clocks first (HSMP, not the Monitor screen).
- [ ] After each reboot repeat §5 step 4 and check GPU caps before comparing runs. The old two-card host reset to 300 W; the owner reapplied `sudo nvidia-smi -pl 325` for Boot 1. [Today's recipes use 300 W](HARDWARE.md#power-and-cooling); leave the old `systemd/gpu-power-limit.service` disabled.
- [ ] If a stale `dsv41-kt` blocks `scripts/serve.sh`, confirm with `docker ps -a` that it is **exited** and yours before removing it (`docker rm dsv41-kt`). Never force-remove a running service.
