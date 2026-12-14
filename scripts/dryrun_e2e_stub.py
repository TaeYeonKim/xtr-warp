"""Offline end-to-end pipeline dry run with a stub XTR model.

Validates the ENTIRE experiment stack without network access or the real
google/xtr-base-en weights: a tiny randomly-initialized T5 (d_model=768 to
match XTRLinear) is planted into a fabricated HuggingFace cache, a synthetic
BEIR-layout dataset is generated under a separate collection root, and then
the real, unmodified pipeline runs: collection_indexer -> convert_index ->
executor.py -> latency_runner.py -> pytrec_eval.

Because the stub encoder is deterministic, identical tokens map to identical
embeddings, so a document that literally contains the query's marker token
scores highest under MaxSim — retrieval quality becomes a correctness signal
(expected ndcg_cut@5 ~ 1.0) even though the model weights are random.

The synthetic dataset is named "nfcorpus" (the harness asserts dataset names
against BEIR_DATASETS) but lives under its own roots, so it never collides
with the real data:

    BEIR_COLLECTION_PATH=<dryroot>/beir   INDEX_ROOT=<dryroot>/indexes

Usage: python scripts/dryrun_e2e_stub.py [--rebuild]
"""

import os
import sys
import json
import random
import shutil
import argparse
import subprocess

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
DRYROOT = os.environ.get(
    "WARP_DRYRUN_ROOT", os.path.join(REPO, "experiments", "dryrun")
)

# Environment must be fixed before importing torch/transformers/warp.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HOME"] = os.path.join(DRYROOT, "hf")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["BEIR_COLLECTION_PATH"] = os.path.join(DRYROOT, "beir")
os.environ["LOTTE_COLLECTION_PATH"] = os.path.join(DRYROOT, "lotte")
os.environ["INDEX_ROOT"] = os.path.join(DRYROOT, "indexes")
os.environ["EXPERIMENT_ROOT"] = os.path.join(DRYROOT, "experiments")

import torch

MODEL_NAME = "google/xtr-base-en"
SNAPSHOT = "dryrunstub"
N_DOCS = 200
N_QUERIES = 40
FILLERS = (
    "alpha bravo charlie delta echo foxtrot golf hotel india juliett kilo "
    "lima mike november oscar papa quebec romeo sierra tango uniform victor "
    "whiskey xray yankee zulu".split()
)


def fabricate_hf_cache():
    repo_dir = os.path.join(
        os.environ["HF_HOME"], "hub", f"models--{MODEL_NAME.replace('/', '--')}"
    )
    snap = os.path.join(repo_dir, "snapshots", SNAPSHOT)
    if os.path.exists(os.path.join(snap, "model.safetensors")):
        return snap
    os.makedirs(os.path.join(repo_dir, "refs"), exist_ok=True)
    os.makedirs(os.path.join(snap, "2_Dense"), exist_ok=True)
    with open(os.path.join(repo_dir, "refs", "main"), "w") as f:
        f.write(SNAPSHOT)

    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    words = sorted(set(FILLERS) | {f"marker{i:03d}" for i in range(N_DOCS)})
    vocab = {"<pad>": 0, "</s>": 1, "<unk>": 2}
    for word in words:
        vocab[word] = len(vocab)
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.TemplateProcessing(
        single="$A </s>", pair="$A </s> $B </s>", special_tokens=[("</s>", 1)]
    )
    tok.save(os.path.join(snap, "tokenizer.json"))
    with open(os.path.join(snap, "tokenizer_config.json"), "w") as f:
        json.dump(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "model_max_length": 512,
                "pad_token": "<pad>",
                "eos_token": "</s>",
                "unk_token": "<unk>",
            },
            f,
        )
    with open(os.path.join(snap, "special_tokens_map.json"), "w") as f:
        json.dump({"pad_token": "<pad>", "eos_token": "</s>", "unk_token": "<unk>"}, f)

    from transformers import T5Config, T5Model

    torch.manual_seed(42)
    config = T5Config(
        vocab_size=len(vocab),
        d_model=768,  # XTRLinear is hardcoded 768 -> 128
        d_kv=64,
        d_ff=256,
        num_layers=1,
        num_decoder_layers=1,
        num_heads=12,
        decoder_start_token_id=0,
        pad_token_id=0,
        eos_token_id=1,
    )
    T5Model(config).save_pretrained(snap, safe_serialization=True)
    torch.save(
        {"linear.weight": torch.randn(128, 768) * 0.05},
        os.path.join(snap, "2_Dense", "pytorch_model.bin"),
    )
    return snap


def fabricate_dataset():
    root = os.path.join(os.environ["BEIR_COLLECTION_PATH"], "nfcorpus")
    if os.path.exists(os.path.join(root, "collection.tsv")):
        return root
    os.makedirs(os.path.join(root, "qrels"), exist_ok=True)
    rng = random.Random(7)

    docs = []
    for i in range(N_DOCS):
        filler = " ".join(rng.choice(FILLERS) for _ in range(8))
        docs.append(f"marker{i:03d} {filler}")

    with open(os.path.join(root, "collection.tsv"), "w") as f:
        for i, text in enumerate(docs):
            f.write(f"{i}\t{text}\n")
    with open(os.path.join(root, "collection_map.json"), "w") as f:
        json.dump({str(i): f"d{i}" for i in range(N_DOCS)}, f)
    with open(os.path.join(root, "corpus.jsonl"), "w") as f:
        for i, text in enumerate(docs):
            f.write(json.dumps({"_id": f"d{i}", "title": "", "text": text}) + "\n")

    query_docs = rng.sample(range(N_DOCS), N_QUERIES)
    with open(os.path.join(root, "questions.test.tsv"), "w") as f:
        for q, i in enumerate(query_docs):
            f.write(f"q{q}\tmarker{i:03d}\n")
    with open(os.path.join(root, "queries.jsonl"), "w") as f:
        for q, i in enumerate(query_docs):
            f.write(json.dumps({"_id": f"q{q}", "text": f"marker{i:03d}"}) + "\n")
    with open(os.path.join(root, "qrels", "test.tsv"), "w") as f:
        f.write("query-id\tcorpus-id\tscore\n")
        for q, i in enumerate(query_docs):
            f.write(f"q{q}\td{i}\t1\n")
    return root


def build_index(rebuild):
    index_path = os.path.join(
        os.environ["INDEX_ROOT"], "beir-nfcorpus.split=test.nbits=4"
    )
    if rebuild and os.path.exists(index_path):
        shutil.rmtree(index_path)
    if os.path.exists(os.path.join(index_path, "residuals.repacked.compacted.pt")):
        return index_path

    torch.set_num_threads(os.cpu_count())
    from warp.engine.config import WARPRunConfig
    from warp.engine.utils.collection_indexer import index
    from warp.engine.utils.index_converter import convert_index

    config = WARPRunConfig(
        nranks=1, collection="beir", dataset="nfcorpus", datasplit="test", nbits=4
    )
    index(config)
    convert_index(index_path)
    return index_path


def run_executor():
    results_path = os.path.join(REPO, "experiments", "results", "warp_dryrun_stub.json")
    if os.path.exists(results_path):
        os.remove(results_path)
    proc = subprocess.run(
        [sys.executable, "executor.py", "-c", "experiments/configs/warp_dryrun_stub.json"],
        cwd=REPO,
        env=os.environ,
    )
    assert proc.returncode == 0, "executor.py failed"
    with open(results_path) as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser("dryrun_e2e_stub.py")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    print("#> [1/4] Fabricating stub HF cache...")
    fabricate_hf_cache()
    print("#> [2/4] Fabricating synthetic BEIR dataset...")
    fabricate_dataset()
    print("#> [3/4] Building index (collection_indexer + convert_index)...")
    build_index(args.rebuild)
    print("#> [4/4] Running executor.py (latency, 3 runs per config)...")
    results = run_executor()

    print("\n#> Results:")
    failures = 0
    for entry in results:
        prov = entry["provenance"]
        ndcg5 = entry["metrics"]["ndcg_cut@5"]
        label = "OK " if ndcg5 >= 0.9 else "LOW"
        if ndcg5 < 0.9:
            failures += 1
        print(
            f"   [{label}] threads={prov['num_threads']} nprobe={prov['nprobe']} "
            f"ndcg_cut@5={ndcg5:.4f}"
        )

    if failures:
        print(f"\n#> FAIL ({failures} configs below ndcg 0.9)")
        sys.exit(1)
    print("\n#> PASS — full pipeline (index build -> executor -> eval) works offline")


if __name__ == "__main__":
    main()
