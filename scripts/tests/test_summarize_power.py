#!/usr/bin/env python3
"""Thermal events can occur while a rank is waiting for its peer."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def test_low_utilization_samples():
    script = Path(__file__).resolve().parents[1] / 'summarize-power.py'
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / 'power-c4.csv'
        trace.write_text(
            'timestamp, index, power.draw [W], clocks.current.sm [MHz], temperature.gpu, '
            'utilization.gpu [%], fan.speed [%], clocks_event_reasons.active\n'
            '2026/12/18 11:21:55.000, 0, 150, 2200, 75, 50, 45, 0x400\n'
            '2026/12/18 11:21:55.000, 1, 180, 2300, 70, 96, 40, 0x0\n'
            '2026/12/18 11:21:55.500, 1, 105, 1400, 88, 10, 60, 0x24\n')
        report = json.loads(subprocess.check_output([sys.executable, script, trace]))[trace.name]
        idle, mixed = report['0'], report['1']
        assert idle['busy_samples'] == 0 and idle['power_busy_median_w'] is None
        assert idle['temp_max_c'] == 75 and idle['thermal_slowdown_samples'] == 0
        assert mixed['power_busy_median_w'] == 180 and mixed['sm_clock_busy_median_mhz'] == 2300
        assert mixed['temp_max_c'] == 88 and mixed['fan_max_pct'] == 60
        assert mixed['thermal_slowdown_samples'] == 1 and mixed['power_cap_samples'] == 1

        subprocess.run([sys.executable, script, '--smoke', tmp], check=True, stdout=subprocess.DEVNULL)
        smoke = json.loads((Path(tmp) / 'power-summary.json').read_text())
        assert smoke['c4']['total_busy_w'] is None

        trace.rename(Path(tmp) / 'power-decode-c4-300w.csv')
        (Path(tmp) / 'decode-c4-300w.json').write_text(
            '{"levels":[{"median_wall_tps":90,"runs":[{"wall_tps":90}]}]}')
        subprocess.run([sys.executable, script, tmp], check=True, stdout=subprocess.DEVNULL)
        sweep = json.loads((Path(tmp) / 'summary.json').read_text())['decode-c4-300w']
        assert sweep['total_busy_w'] is None and sweep['tps_per_w'] is None


if __name__ == '__main__':
    test_low_utilization_samples()
