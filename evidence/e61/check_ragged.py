"""Compare compact Engram lookups with the same requests verified at full width."""

from types import SimpleNamespace
import torch
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast
from sglang.srt.layers.engram import EngramHasher, EngramLayout
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout


def check(device):
    vocab = {str(i): i for i in range(256)}
    tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(vocab)))
    layout = EngramLayout.build((2, 8), (10000, 10000), 4, 2, 8, len(tok))
    h = EngramHasher(layout, tok, 0, len(tok)).to(device)
    h.init_history(8, device)
    h.history[:8].copy_(torch.arange(1, 25, device=device).view(8, 3))
    original = h.history.clone()
    slots = torch.tensor([5, 2, 7, 1], device=device)
    ids = torch.arange(80, 104, device=device).view(4, 6)
    pos = (
        torch.arange(6, device=device)[None, :]
        + torch.tensor([7, 0, 2, 9], device=device)[:, None]
    )
    batch = SimpleNamespace(
        req_pool_indices=slots,
        forward_mode=ForwardMode.TARGET_VERIFY,
        positions=pos.flatten(),
        spec_info=SimpleNamespace(draft_token_num=6, ragged_verify_layout=None),
    )
    dense = h(ids.flatten(), batch).view(4, 6, 2, 6)
    sizes = torch.tensor([6, 1, 5, 6], device=device, dtype=torch.int32)
    ptr = torch.zeros(5, device=device, dtype=torch.int32)
    ragged = RaggedVerifyLayout(
        verify_lens=sizes,
        graph_num_tokens=18,
        extend_start_loc=ptr[:-1].clone(),
        qo_indptr_device=ptr,
    )
    batch.spec_info.ragged_verify_layout = ragged
    packed = torch.zeros(18, device=device, dtype=ids.dtype)
    batch.positions = torch.zeros_like(packed)
    graph = None
    for lengths in ([6, 1, 5, 6], [1, 6, 6, 5], [4, 0, 6, 2], [5, 5, 4, 4]):
        sizes.copy_(torch.tensor(lengths, device=device))
        ptr[1:].copy_(sizes.cumsum(0))
        mask = torch.arange(6, device=device)[None, :] < sizes[:, None]
        n = sum(lengths)
        packed.fill_(42)
        packed[:n] = ids[mask]
        batch.positions.fill_(0)
        batch.positions[:n] = pos[mask]
        if graph is None:
            actual = h(packed, batch)
            if device == "cuda":
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = h(packed, batch)
        if graph is not None:
            graph.replay()
            actual = captured
        torch.testing.assert_close(actual[:n], dense[mask], rtol=0, atol=0)
        torch.testing.assert_close(h.history, original, rtol=0, atol=0)
        print(device, lengths, "exact", n, "of 18; history unchanged")
    h.commit_after_verify(
        ids, slots, torch.tensor([3, 1, 4, 2], dtype=torch.int32, device=device)
    )
    for i, k in enumerate([3, 1, 4, 2]):
        expected = torch.cat([original[slots[i]], ids[i, :k].int()])[-3:]
        torch.testing.assert_close(h.history[slots[i]], expected, rtol=0, atol=0)
    print(device, "commit exact")


check("cpu")
check("cuda")
