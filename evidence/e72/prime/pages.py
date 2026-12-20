"""Optional E72e packed-page diagnostic. Prepare an overlap map offline, sample on the host."""
import argparse
import ctypes as ct
import json
import mmap
import os
from pathlib import Path
import runpy
import sys

sys.path.insert(0, str(Path.cwd() / 'scripts'))
from packed_engram import LAYOUT, SHARDS, SNAPSHOT, identity


def packed_ids(rows):
    # Patch 0064: global row (not rank-local); weights and scales share a page.
    return {row // 15 for row in rows}


def prepare(snapshot):
    from probe import fingerprints, length_ok, prompts
    if snapshot.name != SNAPSHOT or LAYOUT != '15x256+15x8/4096-v1':
        raise ValueError('requires the Flash-1214 packed layout')
    texts = prompts()
    encoder = runpy.run_path(str(snapshot / 'encoding/encoding.py'))
    h = runpy.run_path('scripts/engram-working-set.py')['Hasher'](snapshot)
    if h.shards != [SHARDS[layer][0] for layer in h.layer_ids] or set(h.layer_ids) != set(SHARDS):
        raise ValueError('unexpected Engram layers')
    # E51 / E60: hash chat IDs, not raw text with a second set of special tokens.
    tokenizer = h.tok
    h.tok = lambda ids, **kw: {'input_ids': ids}
    layers = {name: {} for name in h.shards}
    tokens = {}
    for key, text in texts.items():
        chat = encoder['encode_messages']([dict(role='user', content=text)], 'chat')
        ids = list(encoder['tokenize_prompt'](chat, tokenizer))
        tokens[key] = len(ids)
        if not length_ok(key, len(ids)):
            raise ValueError(f'{key}: unexpected {len(ids)} chat tokens')
        # Keep only body-internal n-grams. Drop eight tokens at each join and
        # require the entire interior to match; never count wrapper/question hits.
        body = tokenizer.encode(text.rsplit('\n\n', 1)[0], add_special_tokens=False)
        offset = next((i for i in range(32) if ids[i+8:i+len(body)-8] == body[8:-8]), None)
        if offset is None:
            raise ValueError(f'{key}: cannot align chat and body tokens')
        rows = h.ids(ids)
        for li, name in enumerate(h.shards):
            layer = rows[:, li, :]
            layers[name][key] = packed_ids(layer[offset+8:offset+len(body)-8].flatten().tolist())
            if key in ('code', 'prose'):
                layers[name]['all_' + key] = packed_ids(layer.flatten().tolist())
    for name, sets in layers.items():
        common = (sets['mixed'] | sets['synthetic']) & (sets['code'] | sets['prose'])
        layers[name] = dict(body_pages={k: len(sets[k]) for k in texts},
                            masks={k: sorted(common & pages) for k, pages in sets.items()})
    return dict(snapshot=SNAPSHOT, layout=LAYOUT, sha256=fingerprints(texts), tokens=tokens, layers=layers)


def resident(path, targets):
    # E55d mincore, no seeding, reads, advice or writes to the backing file.
    if mmap.PAGESIZE != 4096 or path.stat().st_uid != os.geteuid():
        raise ValueError('needs 4 KiB host pages and packed file ownership for truthful mincore')
    with path.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as mm:
        if len(mm) % 4096:
            raise ValueError('truncated packed page')
        vector = bytearray(len(mm) // 4096)
        addr = ct.addressof(ct.c_char.from_buffer(mm))
        if ct.CDLL(None, use_errno=True).mincore(ct.c_void_p(addr), ct.c_size_t(len(mm)),
                                                (ct.c_char * len(vector)).from_buffer(vector)):
            raise OSError(ct.get_errno(), 'mincore')
        return {p for p in targets if vector[p] & 1}, vector.count(1)


def useful(masks, arm, first, follow, before, after, later):
    overlap = set(masks.get(arm, []))
    gained = (overlap & after) - before
    return dict(overlap=len(overlap), already_hot=len(overlap & before), new_after_prime=len(gained),
                first_useful=len(gained.intersection(masks[first])),
                followup_useful=len(gained.intersection(later, masks[follow]).difference(masks['all_' + first])))


class Meter:
    def __init__(self, page_map, directory, hashes):
        data = json.loads(page_map.read_text())
        manifest = json.loads((directory / 'manifest.json').read_text())
        for source in (manifest, data):
            if source['snapshot'] != SNAPSHOT or source['layout'] != LAYOUT:
                raise ValueError('wrong snapshot/layout')
        self.layers, self.tokens = data['layers'], data['tokens']
        if data['sha256'] != hashes or set(self.layers) != {v[0] for v in SHARDS.values()}:
            raise ValueError('stale page map')
        self.directory, self.samples = directory, {}
        for name in self.layers:
            path = directory / (name + '.packed')
            if path.is_symlink() or identity(path) != manifest['files'][name]['packed']:
                raise ValueError(f'stale packed file: {name}')

    def capture(self, stage):
        self.samples[stage] = {}
        for name, layer in self.layers.items():
            masks = layer['masks']
            targets = set(masks['mixed']).union(masks['synthetic'])
            self.samples[stage][name] = resident(self.directory / (name + '.packed'), targets)

    def report(self, arm, first, follow):
        result = {}
        for name, layer in self.layers.items():
            samples = {k: s[name][0] for k, s in self.samples.items()}
            result[name] = dict(body_pages=layer['body_pages'],
                                resident_before={k: s[name][1] for k, s in self.samples.items()},
                                **useful(layer['masks'], arm, first, follow, samples.get('prime', samples['first']),
                                         samples['first'], samples['followup']))
        return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('snapshot', type=Path)
    ap.add_argument('output', type=Path)
    args = ap.parse_args()
    data = prepare(args.snapshot)
    with args.output.open('x') as output:
        json.dump(data, output)
    print(json.dumps(data['tokens']))
