"""Replay greedy DSpark verification on synthetic logits, without a checkpoint."""
from types import SimpleNamespace

import torch
from sglang.srt.speculative.dspark_components.dspark_verify import DsparkVerifyEpilogue
from sglang.srt.speculative.spec_tp_sync import SpecTpSync


def check():
    op = DsparkVerifyEpilogue(max_bs=4, verify_num_draft_tokens=6, device='cuda',
                              tp_sync=SpecTpSync(SimpleNamespace(world_size=1)))
    ids = torch.empty(24, dtype=torch.long, device='cuda')
    logits = torch.empty(24, 32, device='cuda')
    hidden = torch.zeros(24, 128, device='cuda')
    prefix = torch.tensor([11, 220, 3300, 44], dtype=torch.int32, device='cuda')
    indices = torch.arange(4, device='cuda')
    drafts = [[7, 2, 3, 4, 5], [2, 3, 4, 5, 6], [0, 7, 8, 9, 1], [7, 9, 2, 1, 8]]
    op.draft_tokens_buf.copy_(torch.tensor(drafts).flatten())
    graph = torch.cuda.CUDAGraph()

    def run():
        op(compact_logits=logits, compact_hidden=hidden, input_ids=ids,
           seq_lens=prefix, req_pool_indices=indices, bs=4)

    trims = []
    for n in range(1, 7):
        widths = [n, 7 - n, 6, 4]
        op.begin_step(torch.tensor(widths, device='cuda'), armed=False)
        tokens = [x for d, w in zip(drafts, widths) for x in [10, *d][:w]]
        ids.fill_(31)
        ids[:len(tokens)].copy_(torch.tensor(tokens))
        winners = [*drafts[0][:n-1], 0, *([0] * (7-n)), *drafts[2], 12, 7, 9, 11, 6]
        logits.zero_()
        logits[torch.arange(len(winners)), winners] = 1
        if n == 1:
            run()
            with torch.cuda.graph(graph):
                run()
        graph.replay()
        out = op.read_accept(4)
        expected = [drafts[0][:n-1] + [0], [0], drafts[2] + [12], [7, 9, 11]]
        assert out.commit_lens.tolist() == [n, 1, 6, 3]
        assert out.correct_len.tolist() == [n-1, 0, 5, 2]
        assert out.bonus.tolist() == [0, 0, 12, 11]
        assert out.new_seq_lens.tolist() == [11+n, 221, 3306, 47]
        assert [row[:len(e)] for row, e in zip(out.out_tokens.tolist(), expected)] == expected
        trims.append(out.cap_trim_lens.tolist())
    assert trims == [[0] * 4] * 6, trims
    print('24 exact prefixes, no padded drafts counted')


if __name__ == '__main__':
    check()
