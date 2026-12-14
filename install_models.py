"""Download or verify the pinned files needed by one native Realita precision."""
import argparse
from pathlib import Path
import time

from realita_native.download import download, scan


def main():
    parser = argparse.ArgumentParser(description="下载或校验 SenseNova Realita 权重")
    parser.add_argument("--models", type=Path, default=Path(__file__).resolve().parents[2]/"models"/"sensenova_realita",
                        help="权重存放目录，基础与量化仓库将各有一个子目录")
    parser.add_argument("--precision", choices=["Q4_0","Q6_K","Q8_0","FP8","BF16"], default="Q4_0")
    parser.add_argument("--verify", action="store_true", help="核对已有文件的官方哈希，并修复损坏文件")
    parser.add_argument("--source", choices=["upstream", "t8star"], default="upstream",
                        help="指定模型来源。t8star 支持直接下载，无需登录或申请")
    parser.add_argument("--check", action="store_true", help="仅查看缺少的文件及体积")
    args = parser.parse_args()
    inventory = scan(args.models,args.precision)
    print(f"{args.precision}: {inventory['files']} 个文件，缺少 {inventory['missing_bytes']/1e9:.2f} GB", flush=True)
    if args.check:
        for item in inventory["missing"]:
            print(item)
        return
    last = 0
    def report(name, done, total):
        nonlocal last
        now = time.monotonic()
        if now-last >= 2 or done == total:
            print(f"{done/1e9:.2f} / {total/1e9:.2f} GB  {name}", flush=True)
            last = now
    print("模型适用 MiniMax H3 社区许可（含地域限制）。请阅读随附的 MiniMax-H3-LICENSE.txt。")
    try:
        path = download(args.models, args.precision, verify=args.verify, report=report, source=args.source)
    except Exception as exc:
        if args.source == "t8star" and getattr(getattr(exc, "response", None), "status_code", None) in (401, 403):
            parser.error("模型仓库已公开。请检查网络连接或本地令牌设置，也可改用 --source upstream")
        raise
    print(path, flush=True)


if __name__ == "__main__":
    main()
