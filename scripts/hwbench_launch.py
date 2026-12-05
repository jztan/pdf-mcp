#!/usr/bin/env python
"""Run the cross-hardware indexing benchmark on one EC2 box, from the Mac.

  stage   build the payload (pdf-mcp at HEAD via `git archive`, the timing
          corpus, the scanned 10-K set with its question set, the query
          texts, the vector sample and its reference vectors) as one tar and
          upload it to a private S3 bucket.
  launch  start one on-demand instance whose user-data downloads the payload
          (presigned GET), runs scripts/hwbench_box.sh, uploads its results
          and progress (presigned PUT) and shuts down. Shutdown terminates the
          instance, and a 6 h timer shuts it down whatever happens, so a box
          can never bill idle. No SSH, key pair or inbound port.
  status  print the box's phase log and the instance state.
  fetch   download and unpack the results.

The bucket holds the private question set and query texts while the round
runs: delete it afterwards (`aws s3 rb s3://BUCKET --force`).

Run (needs AWS credentials and boto3: `uv run --extra bedrock ...`):
  scripts/hwbench_launch.py stage --bucket B --units U.json --ref R.npy
  scripts/hwbench_launch.py launch --bucket B --instance-type c8g.2xlarge --arm cpu
  scripts/hwbench_launch.py launch --bucket B --instance-type g6.xlarge --arm cuda
  scripts/hwbench_launch.py launch --bucket B --instance-type inf2.xlarge --arm remote
  scripts/hwbench_launch.py status --bucket B --instance-type c8g.2xlarge
  scripts/hwbench_launch.py fetch --bucket B --instance-type c8g.2xlarge --out DIR
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
REGION = "us-east-1"
PAYLOAD_KEY = "payload.tar"
EXPIRES = 7 * 24 * 3600
MAX_LIFETIME_MIN = 360
VOLUME_GB = 100
UBUNTU_AMI_PARAM = (
    "/aws/service/canonical/ubuntu/server/24.04/stable/current/"
    "{arch}/hvm/ebs-gp3/ami-id"
)
# Per-arm public SSM parameters for the AMI, all Ubuntu 24.04 and all with a
# /dev/sda1 root of at most VOLUME_GB. cuda: NVIDIA driver, no frameworks
# (the box installs onnxruntime-gpu and the CUDA 12 wheels itself). remote:
# the Neuron PyTorch 2.9 DLAMI, because PyTorch 2.9 is the last torch-neuronx
# on PyTorch/XLA, whose torch_neuronx.trace is the Inf2 inference path; the
# newer TorchNeuron (PyTorch 2.13+) targets Trn2 and Trn3.
ARM_AMI_PARAMS = {
    "cuda": "/aws/service/deeplearning/ami/x86_64/"
    "base-oss-nvidia-driver-gpu-ubuntu-24.04/latest/ami-id",
    "remote": "/aws/service/neuron/dlami/pytorch-2.9/ubuntu-24.04/latest/image_id",
}
# Accelerator AMIs are x86_64 only, and so are g6 and inf2.
ARM_ARCH = {"cpu": "arm64", "cuda": "amd64", "remote": "amd64"}
FIN = "benchmark_data/financial_reports"
FIN_FILES = ("manifest.json", "answerability_questions.json", "fidelity_questions.json")


def user_data(
    payload_url: str,
    results_url: str,
    progress_url: str,
    machine: str,
    arm: str,
    steps: str = "all",
) -> str:
    """The boot script: run the box script, always upload the results, stop."""
    return f"""#!/bin/bash
shutdown -h +{MAX_LIFETIME_MIN}
export HOME=/root PROGRESS_URL='{progress_url}'
mkdir -p /root/work /root/results
curl -fsS '{payload_url}' | tar -x -C /root/work \\
  && bash /root/work/pdf-mcp/scripts/hwbench_box.sh '{machine}' '{arm}' '{steps}' \\
  || echo "$(date +%s) failed boot" >> /root/results/phases.log
cp /var/log/cloud-init-output.log /root/results/ 2>/dev/null
tar -czf /root/results.tgz -C /root results
curl -fsS -X PUT --upload-file /root/results.tgz '{results_url}'
curl -fsS -X PUT --upload-file /root/results/phases.log '{progress_url}'
shutdown -h now
"""


def resolve_arch(arm: str, arch: str | None) -> str:
    """The arch to launch: --arch if given, else the arm's default. An
    accelerator arm on arm64 has no AMI, so it is refused up front."""
    arch = arch or ARM_ARCH[arm]
    if arm != "cpu" and arch != "amd64":
        raise ValueError(f"arm {arm} needs --arch amd64, not {arch}")
    return arch


def ami_param(arm: str, arch: str, override: str | None = None) -> str:
    """The SSM parameter holding the AMI id for this arm."""
    if override:
        return override
    return ARM_AMI_PARAMS.get(arm) or UBUNTU_AMI_PARAM.format(arch=arch)


def _s3():
    import boto3

    return boto3.client("s3", region_name=REGION)


def _keys(instance_type: str) -> tuple[str, str]:
    return f"results/{instance_type}.tgz", f"progress/{instance_type}.log"


def build_payload(root: Path, units: str, ref: str, queries_path: str) -> None:
    """Lay the payload out under root, as the box expects it in ~/work."""
    src = root / "pdf-mcp"
    src.mkdir(parents=True)
    archive = subprocess.run(
        ["git", "archive", "HEAD"], cwd=REPO, check=True, capture_output=True
    ).stdout
    subprocess.run(["tar", "-x", "-C", str(src)], input=archive, check=True)
    for rel in (
        "benchmark_data/.financial_pdfs",
        "benchmark_data/.scanned_pdfs/financial",
    ):
        shutil.copytree(REPO / rel, src / rel)
    (src / FIN).mkdir(parents=True)
    for name in FIN_FILES:
        if (REPO / FIN / name).exists():
            shutil.copy2(REPO / FIN / name, src / FIN / name)
    manifest = REPO / "benchmark_data/hardware_bench/timing_corpus.json"
    shutil.copy2(manifest, root / "timing_corpus.json")
    subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts/hwbench_corpus.py"),
            "materialize",
            str(manifest),
            str(root / "timing"),
        ],
        check=True,
    )
    queries = json.loads(Path(queries_path).read_text())["queries"]
    (root / "queries.json").write_text(
        json.dumps({"queries": [{"id": q["id"], "query": q["query"]} for q in queries]})
    )
    shutil.copy2(units, root / "units.json")
    shutil.copy2(ref, root / "ref.npy")


def cmd_stage(args: argparse.Namespace) -> int:
    if args.local_dir:
        build_payload(Path(args.local_dir), args.units, args.ref, args.queries)
        print(f"payload laid out in {args.local_dir}")
        return 0
    if not args.bucket:
        print("ERROR: --bucket or --local-dir is required")
        return 2
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "payload"
        build_payload(root, args.units, args.ref, args.queries)
        tar_path = Path(tmp) / "payload.tar"
        with tarfile.open(tar_path, "w") as tar:
            for p in sorted(root.iterdir()):
                tar.add(p, arcname=p.name)
        size = tar_path.stat().st_size
        print(
            f"payload {size / 1e9:.2f} GB,"
            f" uploading to s3://{args.bucket}/{PAYLOAD_KEY}"
        )
        _s3().upload_file(str(tar_path), args.bucket, PAYLOAD_KEY)
    return 0


def cmd_launch(args: argparse.Namespace) -> int:
    import boto3

    s3 = _s3()
    results_key, progress_key = _keys(args.instance_type)
    get = s3.generate_presigned_url(
        "get_object",
        Params={"Bucket": args.bucket, "Key": PAYLOAD_KEY},
        ExpiresIn=EXPIRES,
    )
    put = {
        k: s3.generate_presigned_url(
            "put_object", Params={"Bucket": args.bucket, "Key": k}, ExpiresIn=EXPIRES
        )
        for k in (results_key, progress_key)
    }
    try:
        arch = resolve_arch(args.arm, args.arch)
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 2
    param = ami_param(args.arm, arch, args.ami_param)
    ssm = boto3.client("ssm", region_name=REGION)
    ami = args.ami or ssm.get_parameter(Name=param)["Parameter"]["Value"]
    ec2 = boto3.client("ec2", region_name=REGION)
    resp = ec2.run_instances(
        ImageId=ami,
        InstanceType=args.instance_type,
        MinCount=1,
        MaxCount=1,
        **({"Placement": {"AvailabilityZone": args.az}} if args.az else {}),
        InstanceInitiatedShutdownBehavior="terminate",
        UserData=user_data(
            get,
            put[results_key],
            put[progress_key],
            args.instance_type,
            args.arm,
            args.steps,
        ),
        BlockDeviceMappings=[
            {
                "DeviceName": "/dev/sda1",
                "Ebs": {
                    "VolumeSize": VOLUME_GB,
                    "VolumeType": "gp3",
                    "DeleteOnTermination": True,
                },
            }
        ],
        TagSpecifications=[
            {
                "ResourceType": "instance",
                "Tags": [{"Key": "Name", "Value": f"hwbench-{args.instance_type}"}],
            }
        ],
    )
    iid = resp["Instances"][0]["InstanceId"]
    print(
        json.dumps(
            {
                "instance_id": iid,
                "ami": ami,
                "ami_param": None if args.ami else param,
                "instance_type": args.instance_type,
            }
        )
    )
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    import boto3

    _, progress_key = _keys(args.instance_type)
    try:
        log = (
            _s3()
            .get_object(Bucket=args.bucket, Key=progress_key)["Body"]
            .read()
            .decode()
        )
    except Exception:  # noqa: BLE001 - no progress yet
        log = "(no progress yet)\n"
    print(log, end="")
    ec2 = boto3.client("ec2", region_name=REGION)
    res = ec2.describe_instances(
        Filters=[{"Name": "tag:Name", "Values": [f"hwbench-{args.instance_type}"]}]
    )
    for r in res["Reservations"]:
        for i in r["Instances"]:
            print(i["InstanceId"], i["State"]["Name"], i["LaunchTime"].isoformat())
    return 0


def cmd_fetch(args: argparse.Namespace) -> int:
    results_key, _ = _keys(args.instance_type)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tgz = out / "results.tgz"
    _s3().download_file(args.bucket, results_key, str(tgz))
    with tarfile.open(tgz) as tar:
        tar.extractall(out, filter="data")
    print(f"unpacked to {out / 'results'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stage")
    s.add_argument("--bucket")
    s.add_argument(
        "--local-dir", help="lay the payload out here instead of uploading it"
    )
    s.add_argument("--units", required=True)
    s.add_argument("--ref", required=True)
    s.add_argument(
        "--queries", default=str(REPO / "benchmark_data/corpus_search/queries.json")
    )
    la = sub.add_parser("launch")
    la.add_argument("--bucket", required=True)
    la.add_argument("--instance-type", required=True)
    la.add_argument("--arm", required=True, choices=("cpu", "cuda", "remote"))
    la.add_argument(
        "--arch",
        choices=("arm64", "amd64"),
        help="default: arm64 for cpu, amd64 for cuda and remote",
    )
    la.add_argument("--ami", help="an AMI id; skips the SSM lookup")
    la.add_argument("--ami-param", help="SSM parameter for the AMI id")
    la.add_argument("--az", help="availability zone (not every zone offers every type)")
    la.add_argument(
        "--steps",
        choices=("all", "latency"),
        default="all",
        help="latency: setup, index and latency only (no recheck, incremental,"
        " vectors or OCR)",
    )
    for name in ("status", "fetch"):
        p = sub.add_parser(name)
        p.add_argument("--bucket", required=True)
        p.add_argument("--instance-type", required=True)
        if name == "fetch":
            p.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    handlers: dict[str, Any] = {
        "stage": cmd_stage,
        "launch": cmd_launch,
        "status": cmd_status,
        "fetch": cmd_fetch,
    }
    return handlers[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
