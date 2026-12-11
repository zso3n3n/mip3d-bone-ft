import hashlib
import tempfile
import unittest
import urllib.error
from email.message import Message
from pathlib import Path
from unittest.mock import patch

from src.data_prep.import_dataset import DownloadError, download_dataset


class FakeResponse:
    def __init__(self, payload, content_range=None, status=206, etag='"v1"'):
        self._payload = payload
        self.status = status
        self.headers = Message()
        if content_range:
            self.headers["Content-Range"] = content_range
        if etag:
            self.headers["ETag"] = etag
        self.headers["Content-Length"] = str(len(payload))

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, size):
        chunk, self._payload = self._payload[:size], self._payload[size:]
        return chunk


class DataImportTests(unittest.TestCase):
    def test_download_resumes_and_writes_checksum_marker(self):
        payloads = [
            FakeResponse(b"data", "bytes 0-3/8"),
            FakeResponse(b"more", "bytes 4-7/8"),
        ]

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "dataset.zip"
            with patch(
                "src.data_prep.import_dataset.urllib.request.urlopen",
                side_effect=payloads,
            ):
                result = download_dataset(
                    "https://downloads.example.test/dataset.zip",
                    output,
                    attempts=2,
                )

            expected_hash = hashlib.sha256(b"datamore").hexdigest()
            marker = result.with_name(f"{result.name}.import.json")
            self.assertEqual(result.read_bytes(), b"datamore")
            self.assertIn(f'"sha256": "{expected_hash}"', marker.read_text())

    def test_existing_complete_download_is_reused(self):
        payload = b"complete"
        checksum = hashlib.sha256(payload).hexdigest()

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "dataset.zip"
            output.write_bytes(payload)
            with patch(
                "src.data_prep.import_dataset.urllib.request.urlopen"
            ) as urlopen:
                with self.assertRaises(DownloadError):
                    download_dataset(
                        "https://downloads.example.test/dataset.zip",
                        output,
                        expected_sha256=checksum,
                        attempts=1,
                    )

            marker = output.with_name(f"{output.name}.import.json")
            marker.write_text(
                '{"source_url":"https://downloads.example.test/dataset.zip",'
                f'"file_name":"dataset.zip","size_bytes":8,"sha256":"{checksum}"}}'
            )
            with patch(
                "src.data_prep.import_dataset.urllib.request.urlopen"
            ) as urlopen:
                result = download_dataset(
                    "https://downloads.example.test/dataset.zip",
                    output,
                    expected_sha256=checksum,
                    attempts=1,
                )

            self.assertEqual(result, output)
            urlopen.assert_not_called()

    def test_server_can_confirm_complete_validator_bound_partial_file(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "dataset.zip"
            part = output.with_name(f"{output.name}.part")
            part.write_bytes(b"complete")
            part.with_name(f"{part.name}.import.json").write_text(
                '{"source_url":"https://downloads.example.test/dataset.zip",'
                '"etag":"\\"v1\\"","last_modified":null}'
            )
            headers = Message()
            headers["Content-Range"] = "bytes */8"
            error = urllib.error.HTTPError(
                "https://downloads.example.test/dataset.zip",
                416,
                "Range Not Satisfiable",
                headers,
                None,
            )

            with patch(
                "src.data_prep.import_dataset.urllib.request.urlopen",
                side_effect=error,
            ):
                result = download_dataset(
                    "https://downloads.example.test/dataset.zip",
                    output,
                    attempts=1,
                )

            self.assertEqual(result.read_bytes(), b"complete")
            self.assertFalse(part.exists())

    def test_http_416_cannot_bypass_expected_size(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "dataset.zip"
            part = output.with_name(f"{output.name}.part")
            part.write_bytes(b"short")
            part.with_name(f"{part.name}.import.json").write_text(
                '{"source_url":"https://downloads.example.test/dataset.zip",'
                '"etag":"\\"v1\\"","last_modified":null}'
            )
            headers = Message()
            headers["Content-Range"] = "bytes */5"
            error = urllib.error.HTTPError(
                "https://downloads.example.test/dataset.zip",
                416,
                "Range Not Satisfiable",
                headers,
                None,
            )

            with patch(
                "src.data_prep.import_dataset.urllib.request.urlopen",
                side_effect=error,
            ):
                with self.assertRaisesRegex(DownloadError, "expected 10"):
                    download_dataset(
                        "https://downloads.example.test/dataset.zip",
                        output,
                        expected_size=10,
                        attempts=1,
                    )

    def test_changed_source_restarts_instead_of_mixing_partial_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "dataset.zip"
            part = output.with_name(f"{output.name}.part")
            part.write_bytes(b"old")
            part.with_name(f"{part.name}.import.json").write_text(
                '{"source_url":"https://downloads.example.test/dataset.zip",'
                '"etag":"\\"v1\\"","last_modified":null}'
            )

            with patch(
                "src.data_prep.import_dataset.urllib.request.urlopen",
                return_value=FakeResponse(b"new-version", status=200, etag='"v2"'),
            ) as urlopen:
                download_dataset(
                    "https://downloads.example.test/dataset.zip",
                    output,
                    attempts=1,
                )

            self.assertEqual(output.read_bytes(), b"new-version")
            self.assertEqual(urlopen.call_args.args[0].headers["If-range"], '"v1"')

    def test_rejects_unencrypted_and_credentialed_urls(self):
        with self.assertRaisesRegex(ValueError, "HTTPS"):
            download_dataset("http://example.test/data.zip", "data.zip")
        with self.assertRaisesRegex(ValueError, "credentials"):
            download_dataset("https://user@example.test/data.zip", "data.zip")


if __name__ == "__main__":
    unittest.main()
