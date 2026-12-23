#!/usr/bin/env python3
"""Download official TACO images and annotations with EXIF and aspect-ratio verification."""

from __future__ import annotations

import argparse
import io
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

DEFAULT_ANNOTATIONS_URL = "https://raw.githubusercontent.com/pedropro/TACO/master/data/annotations.json"
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) final-project-taco-downloader/1.0"
ASPECT_TOL = 0.03


def fetch_bytes_with_retry(url: str, timeout: int = 25, max_retries: int = 4) -> tuple[bytes | None, str | None]:
    last_err = None
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read(), None
        except urllib.error.HTTPError as exc:
            last_err = f"HTTP {exc.code}"
            if exc.code in {404, 410}:
                return None, f"permanent:{last_err}"
            if exc.code == 429 or exc.code >= 500:
                retry_after = exc.headers.get("Retry-After")
                wait_s = float(retry_after) if (retry_after and retry_after.isdigit()) else min(20.0, 1.5 * (2**attempt))
                time.sleep(wait_s)
                continue
            return None, last_err
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt + 1 < max_retries:
                time.sleep(min(15.0, 1.0 * (2**attempt)))
    return None, last_err or "unknown_error"


def download_one_image(
    img_info: dict[str, Any],
    data_dir: Path,
    prefer_640: bool,
    max_size: int,
    timeout: int,
) -> dict[str, Any]:
    file_name = img_info["file_name"]
    dest = data_dir / file_name
    ann_w = int(img_info["width"])
    ann_h = int(img_info["height"])
    ann_ar = ann_w / ann_h if ann_h > 0 else 0.0

    # Resume check
    if dest.is_file() and dest.stat().st_size > 0:
        try:
            with Image.open(dest) as im:
                im = ImageOps.exif_transpose(im)
                w, h = im.size
            if h > 0 and ann_ar > 0 and abs((w / h) - ann_ar) <= ASPECT_TOL:
                return {"status": "cached", "file_name": file_name, "bytes": dest.stat().st_size, "size": [w, h]}
            dest.unlink(missing_ok=True)
        except Exception:
            dest.unlink(missing_ok=True)

    urls: list[tuple[str, str]] = []
    if prefer_640 and img_info.get("flickr_640_url"):
        urls.append(("640", str(img_info["flickr_640_url"])))
    if img_info.get("flickr_url"):
        urls.append(("orig", str(img_info["flickr_url"])))
    if not prefer_640 and img_info.get("flickr_640_url"):
        urls.append(("640", str(img_info["flickr_640_url"])))

    if not urls:
        return {"status": "no_url", "file_name": file_name, "error": "no flickr url"}

    last_err = ""
    for tag, url in urls:
        raw, err = fetch_bytes_with_retry(url, timeout=timeout)
        if raw is None:
            last_err = f"{tag}:{err}"
            continue
        try:
            pil = Image.open(io.BytesIO(raw))
            pil = ImageOps.exif_transpose(pil)
            if pil.mode != "RGB":
                pil = pil.convert("RGB")
            w, h = pil.size
            if h <= 0 or ann_ar <= 0:
                last_err = f"{tag}:invalid_size_{w}x{h}"
                continue
            ar_diff = abs((w / h) - ann_ar)
            if ar_diff > ASPECT_TOL:
                return {
                    "status": "aspect_mismatch",
                    "file_name": file_name,
                    "source": tag,
                    "ann_size": [ann_w, ann_h],
                    "actual_size": [w, h],
                    "ar_diff": round(ar_diff, 4),
                }
            if tag == "orig" and max_size > 0 and max(w, h) > max_size:
                scale = max_size / float(max(w, h))
                new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
                pil = pil.resize(new_size, Image.Resampling.LANCZOS)
                w, h = pil.size
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            pil.save(tmp, format="JPEG", quality=92)
            tmp.replace(dest)
            return {
                "status": "downloaded",
                "file_name": file_name,
                "source": tag,
                "bytes": dest.stat().st_size,
                "size": [w, h],
            }
        except Exception as exc:
            last_err = f"{tag}:decode_error:{type(exc).__name__}:{exc}"
            continue

    return {"status": "failed", "file_name": file_name, "error": last_err}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="공식 TACO 데이터셋 이미지 및 annotations.json 다운로더")
    parser.add_argument("--annotations", default=None, help="로컬 annotations.json 경로 (미지정 시 공식 GitHub에서 다운로드)")
    parser.add_argument("--annotations-url", default=DEFAULT_ANNOTATIONS_URL)
    parser.add_argument("--output", default="./datasets/taco_raw")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--prefer-640", action=argparse.BooleanOptionalAction, default=True, help="flickr_640_url 우선 사용")
    parser.add_argument("--max-size", type=int, default=1024, help="원본 다운로드 시 긴 변 최대 픽셀 (0이면 원본 유지)")
    parser.add_argument("--timeout", type=int, default=25)
    parser.add_argument("--limit", type=int, default=0, help="디버그용 최대 다운로드 장수 (0이면 전체)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output_dir = Path(args.output).expanduser().resolve()
    data_dir = output_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    ann_dest = output_dir / "annotations.json"
    if args.annotations:
        src = Path(args.annotations).expanduser().resolve()
        ann_dest.write_bytes(src.read_bytes())
    elif not ann_dest.is_file() or ann_dest.stat().st_size == 0:
        print(f"[taco] downloading annotations: {args.annotations_url}")
        raw, err = fetch_bytes_with_retry(args.annotations_url, timeout=30)
        if raw is None:
            print(f"[error] annotations.json 다운로드 실패: {err}", file=sys.stderr)
            return 1
        ann_dest.write_bytes(raw)

    ann_data = json.loads(ann_dest.read_text(encoding="utf-8"))
    images = list(ann_data.get("images", []))
    if args.limit and args.limit > 0:
        images = images[: args.limit]
    total = len(images)
    print(f"[taco] total images to fetch={total} workers={args.workers} prefer_640={args.prefer_640} max_size={args.max_size}")

    counts: dict[str, int] = {"downloaded": 0, "cached": 0, "failed": 0, "aspect_mismatch": 0, "no_url": 0}
    sources: dict[str, int] = {"640": 0, "orig": 0}
    total_bytes = 0
    errors: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []
    lock = threading.Lock()
    done = 0

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [
            pool.submit(download_one_image, info, data_dir, args.prefer_640, args.max_size, args.timeout)
            for info in images
        ]
        for fut in as_completed(futs):
            res = fut.result()
            with lock:
                done += 1
                st = res["status"]
                counts[st] = counts.get(st, 0) + 1
                if st in {"downloaded", "cached"}:
                    total_bytes += int(res.get("bytes", 0))
                    src = res.get("source")
                    if src in sources:
                        sources[src] += 1
                elif st == "aspect_mismatch":
                    mismatches.append(res)
                else:
                    errors.append(res)
                if done % 150 == 0 or done == total:
                    elapsed = time.monotonic() - t0
                    print(
                        f"[taco] progress {done}/{total} ({elapsed:.1f}s) "
                        f"ok={counts['downloaded'] + counts['cached']} failed={counts['failed']} "
                        f"mismatch={counts['aspect_mismatch']}"
                    )

    ok_count = counts["downloaded"] + counts["cached"]
    report = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(output_dir),
        "annotations_json": str(ann_dest),
        "total_requested": total,
        "ok_count": ok_count,
        "counts": counts,
        "download_sources": sources,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "aspect_mismatches_count": len(mismatches),
        "aspect_mismatches_sample": mismatches[:20],
        "errors_count": len(errors),
        "errors_sample": errors[:30],
    }
    report_path = output_dir / "taco_download_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[taco] report saved: {report_path}")
    print(f"[taco] ok={ok_count}/{total} ({report['total_mb']} MB) failed={counts['failed']} mismatch={len(mismatches)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
