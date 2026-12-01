"""Optional two-node model regression. Requires llama-bench, llama-perplexity, numactl and a local GGUF."""
import argparse
import filecmp
import json
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("text", type=Path, help="local corpus containing at least 128 tokens")
    parser.add_argument("results", type=Path, help="new directory for commands, raw results and reference files")
    parser.add_argument("--bin", type=Path, default=Path("build/bin"))
    parser.add_argument("--cpus", required=True, help="physical CPU mask for numactl, e.g. 0-27")
    parser.add_argument("--threads", required=True, type=int)
    parser.add_argument("--min-decode-ratio", type=float, help="optional site-specific packed/plain performance floor")
    parser.add_argument("--packed-reference", type=Path, help="approved packed-none.logits from the same model and corpus")
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=False)

    def run(label, packed, command):
        env = dict(os.environ, GGML_CPU_NUMA_DEVICES="1", GGML_CPU_NUMA_REPACK=str(int(packed)))
        full = ["numactl", "--physcpubind=" + args.cpus, *map(str, command)]
        with (args.results / "commands.jsonl").open("a") as manifest:
            print(json.dumps({"command": full, "packing": packed}), file=manifest)
        with (args.results / (label + ".out")).open("w") as out, (args.results / (label + ".err")).open("w") as err:
            subprocess.run(full, env=env, stdout=out, stderr=err, check=True)

    common = ["-m", args.model, "-sm", "tensor", "-t", args.threads]
    scores = {}
    for layout, packed in (("plain", False), ("packed", True)):
        for mode in ("none", "mmap"):
            label = f"{layout}-{mode}"
            scores[label] = args.results / (label + ".logits")
            run(label, packed, [args.bin / "llama-perplexity", *common, "-dev", "NUMA0,NUMA1", "--load-mode", mode,
                                "-f", args.text, "-c", 64, "-b", 64, "-ub", 64, "--chunks", 2, "-fa", "on",
                                "--fit", "off", "--kl-divergence-base", scores[label]])
            if scores[label].stat().st_size < 4096:
                raise RuntimeError(f"incomplete reference stream in {label}")
        if not filecmp.cmp(scores[layout + "-none"], scores[layout + "-mmap"], shallow=False):
            raise RuntimeError(f"{layout} scores changed between explicit and mmap transfers")
    if args.packed_reference and not filecmp.cmp(args.packed_reference, scores["packed-none"], shallow=False):
        raise RuntimeError("packed scores differ from the approved same-layout reference")

    rates = {}
    for layout, packed in (("plain", False), ("packed", True)):
        label = "bench-" + layout
        run(label, packed, [args.bin / "llama-bench", *common, "-dev", "NUMA0/NUMA1", "--load-mode", "none",
                            "-p", 512, "-n", 96, "-b", 512, "-ub", 512, "-r", 3, "-o", "json"])
        pp, tg = json.loads((args.results / (label + ".out")).read_text())
        if [(r["n_prompt"], r["n_gen"]) for r in (pp, tg)] != [(512, 0), (0, 96)]:
            raise RuntimeError("unexpected benchmark phases")
        rates[layout] = {"prefill": pp["avg_ts"], "decode": tg["avg_ts"]}
    ratio = rates["packed"]["decode"] / rates["plain"]["decode"]
    print(json.dumps({"tokens_per_second": rates, "decode_ratio": ratio}, indent=2))
    if args.min_decode_ratio is not None and ratio < args.min_decode_ratio:
        raise RuntimeError("decode throughput below requested floor")


if __name__ == "__main__":
    main()
