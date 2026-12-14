"""CPU-only index build runner.

utils.py hardcodes nranks=4, which breaks on CPU-only machines: with
nranks > 1 the spawned ranks call torch.distributed collectives
(all_reduce for avg_doclen_est, barrier), but distributed.init() only
creates a process group when CUDA is available. This runner builds the
same index with nranks=1 and a controlled thread count instead.

Usage: python scripts/build_index_cpu.py -c beir -d nfcorpus -s test -n 4 [--threads 4]
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # before importing torch

from dotenv import load_dotenv

load_dotenv()

import torch


def main():
    parser = argparse.ArgumentParser("build_index_cpu.py")
    parser.add_argument("-c", "--collection", required=True, choices=["beir", "lotte"])
    parser.add_argument("-d", "--dataset", required=True)
    parser.add_argument("-t", "--type", choices=["search", "forum"])
    parser.add_argument("-s", "--split", required=True, choices=["train", "test", "dev"])
    parser.add_argument("-n", "--nbits", type=int, required=True, choices=[2, 4])
    parser.add_argument("--threads", type=int, default=os.cpu_count())
    parser.add_argument("--resume", action="store_true",
                        help="reuse existing plan/codec/chunks of an interrupted build")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)

    from warp.engine.config import WARPRunConfig
    from warp.engine.utils.collection_indexer import index
    from warp.engine.utils.index_converter import convert_index

    config = WARPRunConfig(
        nranks=1,
        collection=args.collection,
        dataset=args.dataset,
        type_=args.type if args.collection == "lotte" else None,
        datasplit=args.split,
        nbits=args.nbits,
        k=100,
    )

    index(config, overwrite="resume" if args.resume else False)

    index_path = os.path.join(config.index_root, config.index_name)
    convert_index(index_path)

    print(f"#> Index ready at {index_path}")


if __name__ == "__main__":
    main()
