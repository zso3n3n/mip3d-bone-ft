#!/usr/bin/env python
"""Resume an HTTPS dataset download into an Azure Blob CSI mount."""

import argparse
import hashlib
import json
import os
import ssl
import string
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


CHUNK_SIZE = 8 * 1024 * 1024
DEFAULT_ATTEMPTS = 20
DEFAULT_TIMEOUT_SECONDS = 120


class DownloadError(RuntimeError):
    pass


class SourceChangedError(DownloadError):
    pass


def _validate_source_url(url):
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError("The dataset URL must be an HTTPS URL.")
    if parsed.username or parsed.password:
        raise ValueError("The dataset URL must not contain embedded credentials.")


def _completion_marker(output_path):
    return output_path.with_name(f"{output_path.name}.import.json")


def _partial_marker(part_path):
    return part_path.with_name(f"{part_path.name}.import.json")


def _read_marker(marker_path):
    if not marker_path.exists():
        return None

    try:
        with marker_path.open("r", encoding="utf-8") as marker_file:
            return json.load(marker_file)
    except (json.JSONDecodeError, OSError):
        return None


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as dataset_file:
        for chunk in iter(lambda: dataset_file.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _total_size(content_range, content_length, start):
    if content_range and "/" in content_range:
        total = content_range.rsplit("/", 1)[1]
        if total != "*":
            return int(total)
    if content_length is not None:
        return start + int(content_length)
    return None


def _write_marker(marker_path, source_url, output_path, checksum):
    marker_path.write_text(
        json.dumps(
            {
                "source_url": source_url,
                "file_name": output_path.name,
                "size_bytes": output_path.stat().st_size,
                "sha256": checksum,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def _write_partial_marker(marker_path, source_url, response_headers):
    marker_path.write_text(
        json.dumps(
            {
                "source_url": source_url,
                "etag": response_headers.get("ETag"),
                "last_modified": response_headers.get("Last-Modified"),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def _resume_validator(part_path, source_url):
    marker_path = _partial_marker(part_path)
    marker = _read_marker(marker_path)
    if not marker or marker.get("source_url") != source_url:
        return None
    return marker.get("etag") or marker.get("last_modified")


def _restart_partial(part_path):
    part_path.unlink(missing_ok=True)
    _partial_marker(part_path).unlink(missing_ok=True)


def _copy_response(
    response,
    part_path,
    source_url,
    start,
    resume_validator,
    total_size,
):
    status = response.status
    if status not in (200, 206):
        raise DownloadError(f"Dataset server returned HTTP {status}.")

    content_range = response.headers.get("Content-Range")
    response_validator = (
        response.headers.get("ETag") or response.headers.get("Last-Modified")
    )
    if status == 206:
        if not content_range or content_range.lower().startswith("bytes */"):
            raise DownloadError("The dataset server did not return a byte range.")
        response_start = int(content_range.split(" ", 1)[1].split("-", 1)[0])
        if response_start != start:
            raise DownloadError(
                f"Expected range start {start}, received {response_start}."
            )
        if (
            resume_validator
            and response_validator
            and resume_validator != response_validator
        ):
            raise SourceChangedError(
                "The dataset representation changed while resuming."
            )

    mode = "ab" if status == 206 and start > 0 else "wb"
    if status == 200 and start > 0:
        start = 0

    response_size = _total_size(
        content_range,
        response.headers.get("Content-Length"),
        start,
    )
    if (
        response_size is not None
        and total_size is not None
        and response_size != total_size
    ):
        raise DownloadError("The dataset server changed the reported file size.")
    total_size = response_size or total_size

    if mode == "wb":
        _write_partial_marker(
            _partial_marker(part_path),
            source_url,
            response.headers,
        )

    with part_path.open(mode) as part_file:
        while True:
            chunk = response.read(CHUNK_SIZE)
            if not chunk:
                break
            part_file.write(chunk)
    return total_size


def _request_dataset(
    url,
    part_path,
    start,
    resume_validator,
    total_size,
    timeout,
    tls_context,
):
    headers = {
        "Range": f"bytes={start}-",
        "User-Agent": "mip3d-bone-ft-data-import/1",
    }
    if resume_validator:
        headers["If-Range"] = resume_validator
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(
        request,
        timeout=timeout,
        context=tls_context,
    ) as response:
        return _copy_response(
            response,
            part_path,
            url,
            start,
            resume_validator,
            total_size,
        )


def _completed_size_from_error(error, start, expected_size):
    completed_range = error.headers.get("Content-Range")
    if error.code != 416 or not completed_range or "/" not in completed_range:
        return None

    origin_size = int(completed_range.rsplit("/", 1)[1])
    if origin_size != start:
        return None
    if expected_size is not None and origin_size != expected_size:
        raise DownloadError(
            f"Dataset origin has {origin_size} bytes; "
            f"expected {expected_size} bytes."
        ) from error
    return origin_size


def _retry_or_raise(error, attempt, attempts):
    if attempt == attempts:
        raise DownloadError(
            f"Dataset download failed after {attempts} attempts: {error}"
        ) from error
    time.sleep(min(60, 2 ** min(attempt - 1, 6)))


def _completed_download(url, output_path, expected_size, expected_sha256):
    if not output_path.exists():
        return False

    marker = _read_marker(_completion_marker(output_path))
    if not marker or marker.get("source_url") != url:
        return False
    if marker.get("size_bytes") != output_path.stat().st_size:
        return False
    if expected_size is not None and output_path.stat().st_size != expected_size:
        return False

    marked_sha256 = marker.get("sha256")
    if not marked_sha256 or _sha256(output_path) != marked_sha256:
        return False
    return not expected_sha256 or marked_sha256.lower() == expected_sha256.lower()


def download_dataset(
    url,
    output_path,
    expected_size=None,
    expected_sha256=None,
    attempts=DEFAULT_ATTEMPTS,
    timeout=DEFAULT_TIMEOUT_SECONDS,
):
    _validate_source_url(url)
    if attempts < 1:
        raise ValueError("Download attempts must be positive.")
    if expected_size is not None and expected_size < 1:
        raise ValueError("Expected size must be positive.")
    if expected_sha256 and (
        len(expected_sha256) != 64
        or any(character not in string.hexdigits for character in expected_sha256)
    ):
        raise ValueError("Expected SHA-256 must contain 64 hexadecimal characters.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if _completed_download(url, output_path, expected_size, expected_sha256):
        return output_path

    part_path = output_path.with_name(f"{output_path.name}.part")
    marker_path = _completion_marker(output_path)
    total_size = expected_size

    tls_context = ssl.create_default_context()
    for attempt in range(1, attempts + 1):
        start = part_path.stat().st_size if part_path.exists() else 0
        resume_validator = None
        if start > 0:
            resume_validator = _resume_validator(part_path, url)
            if resume_validator is None:
                _restart_partial(part_path)
                start = 0
        if total_size is not None and start > total_size:
            raise DownloadError(
                f"Partial file is larger than the expected size: {start} > {total_size}."
            )
        if total_size is not None and start == total_size:
            break

        try:
            total_size = _request_dataset(
                url,
                part_path,
                start,
                resume_validator,
                total_size,
                timeout,
                tls_context,
            )
            current_size = part_path.stat().st_size if part_path.exists() else 0
            print(
                f"Downloaded {current_size} bytes"
                + (f" of {total_size}" if total_size is not None else "")
                + " from the dataset source.",
                flush=True,
            )
        except urllib.error.HTTPError as error:
            completed_size = _completed_size_from_error(
                error,
                start,
                expected_size,
            )
            if completed_size is not None:
                total_size = completed_size
                break
            _retry_or_raise(error, attempt, attempts)
        except SourceChangedError as error:
            _restart_partial(part_path)
            _retry_or_raise(error, attempt, attempts)
        except (
            OSError,
            TimeoutError,
            urllib.error.URLError,
            DownloadError,
        ) as error:
            _retry_or_raise(error, attempt, attempts)

        current_size = part_path.stat().st_size if part_path.exists() else 0
        if total_size is not None and current_size == total_size:
            break
        if total_size is not None and current_size > total_size:
            raise DownloadError(
                f"Partial file exceeded the reported size: {current_size} > {total_size}."
            )
    else:
        raise DownloadError(
            f"Dataset download did not complete after {attempts} transfer attempts."
        )

    final_size = part_path.stat().st_size
    if total_size is not None and final_size != total_size:
        raise DownloadError(
            f"Dataset size is {final_size} bytes; expected {total_size} bytes."
        )

    checksum = _sha256(part_path)
    if expected_sha256 and checksum.lower() != expected_sha256.lower():
        raise DownloadError(
            f"Dataset SHA-256 is {checksum}; expected {expected_sha256}."
        )

    os.replace(part_path, output_path)
    _partial_marker(part_path).unlink(missing_ok=True)
    _write_marker(marker_path, url, output_path, checksum)
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Resume an HTTPS dataset download into a Blob CSI mount."
    )
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--expected-size", type=int)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--attempts", type=int, default=DEFAULT_ATTEMPTS)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_SECONDS)
    args = parser.parse_args()

    path = download_dataset(
        args.url,
        args.output,
        expected_size=args.expected_size,
        expected_sha256=args.expected_sha256,
        attempts=args.attempts,
        timeout=args.timeout,
    )
    print(f"Dataset ready: {path}")


if __name__ == "__main__":
    main()
