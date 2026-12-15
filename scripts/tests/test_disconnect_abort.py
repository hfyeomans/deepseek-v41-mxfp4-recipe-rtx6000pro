#!/usr/bin/env python3
"""A partial batch or a naturally completed peer must not count as cancellation."""
import os
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

probe = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'verify-disconnect-abort.py'))
with TemporaryDirectory() as tmp, patch.dict(os.environ, EVIDENCE_MANIFEST='none'):
    freed = probe['slot_freed']
    assert freed([(-1, 4), (0.5, 3)], 3) == 0.5
    assert freed([(-1, 3), (0.5, 3)], 3) is None
    assert freed([(-1, 4), (-0.1, 3), (0.5, 3)], 3) is None
    assert freed([(-1, 4), (0.5, 3)], 0.4) is None
    assert freed([(-1, 4), (0.5, 2)], 3) is None
    out = Path(tmp) / 'probe.json'
    probe['save_report']({'pass': False}, out)
    assert '"pass": false' in out.read_text() and '"evidence"' in out.read_text()
