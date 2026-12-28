import os

import numpy
import pytest
import torch

from megatron.core.datasets.gpt_dataset import GPTDatasetConfig, MockGPTDataset
from megatron.core.datasets.utils import Split, compile_helpers
from megatron.core.tokenizers import MegatronTokenizer


def test_partial_validation_sample_does_not_change_cached_loss_mask():
    if int(os.environ.get("WORLD_SIZE", "1")) > 1 and not torch.distributed.is_initialized():
        if not torch.cuda.is_available():
            pytest.skip("Multi-process CPU runs require an initialized process group")
        from tests.unit_tests.test_utilities import Utils

        Utils.initialize_distributed()
    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
        compile_helpers()
    if torch.distributed.is_initialized():
        torch.distributed.barrier()

    tokenizer = MegatronTokenizer.from_pretrained(
        metadata_path={"library": "null-text"}, vocab_size=8192
    )
    config = GPTDatasetConfig(
        random_seed=3,
        sequence_length=5,
        split="990,9,1",
        reset_position_ids=False,
        reset_attention_mask=False,
        eod_mask_loss=False,
        create_attention_mask=False,
        drop_last_partial_validation_sequence=False,
        tokenizer=tokenizer,
    )
    documents = MockGPTDataset.build_low_level_dataset(None, config)
    documents.sequence_lengths[:2] = [6, 2]
    # One validation epoch has five full targets and two targets in the tail.
    indices = numpy.arange(2, dtype=numpy.int32)
    dataset = MockGPTDataset(documents, None, indices, None, Split.valid, config)
    short_idx = dataset.shuffle_index.tolist().index(1)
    full_idx = dataset.shuffle_index.tolist().index(0)
    expected_short = torch.tensor([1, 1, 0, 0, 0], dtype=torch.float)
    torch.testing.assert_close(dataset[short_idx]["loss_mask"], expected_short)
    torch.testing.assert_close(dataset[full_idx]["loss_mask"], torch.ones(5, dtype=torch.float))
    torch.testing.assert_close(dataset[short_idx]["loss_mask"], expected_short)
