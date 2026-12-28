# REQUIRES: torch, torch_mlir
# RUN: %PYTHON %s | FileCheck %s

"""Check causal prefill on a local one-layer Llama without running XPU kernels."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from tokenizers import Tokenizer, models, pre_tokenizers

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "xegpu"))

import hf_bench
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
from transformers.masking_utils import create_causal_mask


with TemporaryDirectory() as model_dir:
    tokenizer = Tokenizer(models.WordLevel({"a": 0, "b": 1, "<eos>": 2}))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, eos_token="<eos>"
    ).save_pretrained(model_dir)
    prompts = Path(model_dir) / "prompts.txt"
    prompts.write_text("a <eos>\na b a b b\n", encoding="utf-8")

    # EOS is both a real token and the fallback pad ID.
    ids, validity = hf_bench.load_prompt_batch(model_dir, prompts, 2, 4)
    assert ids.tolist() == [[2, 2, 0, 2], [0, 1, 0, 1]]
    assert validity.tolist() == [[0, 0, 1, 1], [1, 1, 1, 1]]
    try:
        hf_bench.load_prompt_ids(model_dir, prompts, 2, 4)
    except ValueError as error:
        assert "padding is not supported" in str(error)
    else:
        raise AssertionError("Accepted a padded prompt without a mask")

    config = LlamaConfig(
        vocab_size=256,
        hidden_size=1024,
        intermediate_size=2048,
        num_hidden_layers=1,
        num_attention_heads=8,
        num_key_value_heads=2,
        attn_implementation=hf_bench.register_lighthouse_sdpa(),
    )
    embeddings = torch.empty(2, 4, 1, dtype=torch.bfloat16)
    for tokens in (validity, torch.ones_like(validity)):
        bias = create_causal_mask(config, embeddings, tokens, None)
        allowed = (
            torch.ones(4, 4, dtype=torch.bool).tril() & tokens[:, None, None, :].bool()
        )
        assert bias.dtype == embeddings.dtype
        assert torch.equal(bias == 0, allowed)
        assert torch.equal(torch.isneginf(bias), ~allowed)

    logits = torch.arange(8).reshape(2, 4, 1)
    for keep, expected in ((3, [2, 3, 5, 6, 7]), (1, [3, 7])):
        suffix = logits[:, -keep:]
        chunks = hf_bench.valid_logit_chunks(suffix, suffix, validity)
        assert torch.cat([rows for rows, _ in chunks]).flatten().tolist() == expected

    LlamaForCausalLM(config).bfloat16().save_pretrained(model_dir)
    argv = [
        "hf_bench.py",
        model_dir,
        "--batch-size",
        "2",
        "--sequence-length",
        "512",
        "--prompt-file",
        str(prompts),
        "--dump-kernel",
        "xegpu-wg",
    ]
    with patch.object(sys, "argv", argv):
        hf_bench.main()

# The attention kernel reads 2D validity and clips both key loops to the query tile.
# CHECK: gpu.func @main_kernel({{.*}}memref<2x2x4x512x128xbf16>{{.*}}memref<2x512xi64>
# CHECK: %[[VISIBLE:.+]] = arith.minsi {{.*}}, %c512
# CHECK: %[[END:.+]] = arith.minsi {{.*}}, %c512
# CHECK: scf.for {{.*}} = %c0 to %[[VISIBLE]] step %c16
# CHECK: %[[DIAGONAL:.+]] = arith.subi %[[END]], %[[VISIBLE]]
# CHECK: scf.for {{.*}} = %c0 to %[[DIAGONAL]] step %c16
# CHECK: arith.cmpi sle
