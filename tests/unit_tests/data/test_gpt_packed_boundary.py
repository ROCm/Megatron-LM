import os

import numpy
import pytest
import torch

from megatron.core.datasets.gpt_dataset import GPTDatasetConfig, MockGPTDataset
from megatron.core.datasets.utils import Split, compile_helpers
from megatron.core.tokenizers import MegatronTokenizer
from megatron.core.utils import flatten_batch_for_packed_sequences


@pytest.mark.parametrize("document_length", [1, 5])
def test_document_boundary_without_extra_token(document_length):
    if int(os.environ.get("WORLD_SIZE", "1")) > 1 and not torch.distributed.is_initialized():
        if not torch.cuda.is_available():
            pytest.skip("Multi-process CPU runs require an initialized process group")
        from tests.unit_tests.test_utilities import Utils

        Utils.initialize_distributed()
    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
        compile_helpers()
    if torch.distributed.is_initialized():
        torch.distributed.barrier()

    config = GPTDatasetConfig(
        random_seed=1234,
        sequence_length=5,
        split="990,9,1",
        reset_position_ids=False,
        reset_attention_mask=False,
        eod_mask_loss=False,
        create_attention_mask=False,
        inter_document_masking=True,
        add_extra_token_to_sequence=False,
        tokenizer=MegatronTokenizer.from_pretrained(
            metadata_path={"library": "null-text"}, vocab_size=8192
        ),
    )
    documents = MockGPTDataset.build_low_level_dataset(None, config)
    indices = numpy.arange(10 // document_length, dtype=numpy.int32)
    documents.sequence_lengths[indices] = document_length
    dataset = MockGPTDataset(documents, None, indices, 2, Split.train, config)

    # The second sample starts exactly at the end of the preceding document.
    batch = torch.utils.data.default_collate([dataset[0], dataset[1]])
    packed = flatten_batch_for_packed_sequences(batch)
    expected = torch.arange(0, 11, document_length, dtype=torch.int32).unsqueeze(0)
    torch.testing.assert_close(packed["cu_seqlens"], expected)
    assert packed["max_seqlen"].item() == document_length
    assert packed["tokens"].shape == (1, 10)
