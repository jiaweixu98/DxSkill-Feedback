"""Synthetic checks for data integrity, patient leakage, and skill-state isolation."""

import hashlib
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from zipfile import ZipFile

from clinical_skill_loop.cli import write_json
from clinical_skill_loop.data.archive import CDMArchive, CaseIndex
from clinical_skill_loop.agent.inference import smoke_test
from clinical_skill_loop.agent.skills import snapshot
from clinical_skill_loop.data.splits import make_split


class FoundationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def archive(self, radiology=None, corrupt=False):
        files = {
            "history_of_present_illness.csv": "hadm_id,hpi\n1,Synthetic history\n2,Synthetic history\n",
            "radiology_reports.csv": radiology or "hadm_id,note_id\n1,10-RR-1\n2,20-RR-1\n",
            "pathology_ids.json": json.dumps({"appendicitis": [1], "pancreatitis": [2]}),
        }
        checksums = "".join(f"{hashlib.sha256(v.encode()).hexdigest()}  {k}\n"
                            for k, v in files.items())
        if corrupt:
            files["history_of_present_illness.csv"] += "\n"
        path = self.root / "fixture.zip"
        with ZipFile(path, "w") as archive:
            for name, body in {**files, "SHA256SUMS.txt": checksums}.items():
                archive.writestr("fixture/" + name, body)
        return CDMArchive(path)

    def test_archive_mapping_and_checksum(self):
        archive = self.archive()
        self.assertEqual(archive.index()[0], CaseIndex("1", "10", "appendicitis"))
        report = archive.audit()
        self.assertEqual(report["patients"], 2)
        self.assertEqual(report["verified_member_checksums"], 3)
        self.assertNotIn("Synthetic history", json.dumps(report))

    def test_corrupted_archive_fails(self):
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            self.archive(corrupt=True).audit()

    def test_ambiguous_or_incomplete_patient_mapping_fails(self):
        for rows in ["1,10-RR-1\n1,11-RR-1\n2,20-RR-1\n", "1,10-RR-1\n",
                     "1,invalid\n2,20-RR-1\n"]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.archive("hadm_id,note_id\n" + rows).index()

    def test_split_is_reproducible_and_patient_disjoint(self):
        cases = [CaseIndex(str(i), str(i // 2), "a" if i % 3 else "b") for i in range(40)]
        result = make_split(cases, 5, 10, 42)
        self.assertEqual(result, make_split(list(reversed(cases)), 5, 10, 42))
        train = {c["patient_id"] for c in result["train"]}
        holdout = {c["patient_id"] for c in result["holdout"]}
        self.assertEqual((len(train), len(holdout)), (5, 10))
        self.assertFalse(train & holdout)
        with self.assertRaises(ValueError):
            make_split(cases, 5, 16, 42)
        with self.assertRaises(ValueError):
            make_split(cases + [cases[0]], 5, 10, 42)

    def test_manifest_cannot_be_overwritten(self):
        path = self.root / "split.json"
        write_json(path, {"seed": 42})
        with self.assertRaises(FileExistsError):
            write_json(path, {"seed": 43})
        self.assertEqual(json.loads(path.read_text()), {"seed": 42})

    def test_snapshot_preserves_old_bytes_and_detects_changes(self):
        source = self.root / "working"
        source.mkdir()
        (source / "example.md").write_text("version one")
        first = snapshot(source, self.root / "v0")
        (source / "example.md").write_text("version two")
        second = snapshot(source, self.root / "v1")
        self.assertNotEqual(first["tree_sha256"], second["tree_sha256"])
        self.assertEqual((self.root / "v0/skills/example.md").read_text(), "version one")
        with self.assertRaises(FileExistsError):
            snapshot(source, self.root / "v0")

    def test_snapshot_rejects_links_and_recursive_destination(self):
        source = self.root / "working"
        source.mkdir()
        with self.assertRaises(ValueError):
            snapshot(source, source / "nested")
        (source / "outside").symlink_to(self.root / "secret")
        with self.assertRaises(ValueError):
            snapshot(source, self.root / "v0")
        self.assertFalse((self.root / "v0").exists())

    def test_smoke_rejects_remote_endpoints_before_network(self):
        for url in ["https://example.com/v1", "http://user:secret@localhost/v1"]:
            with self.assertRaises(ValueError):
                smoke_test(url, "synthetic")

    def test_smoke_request_and_incomplete_response(self):
        requests = []
        response = {"model": "synthetic", "choices": [
            {"message": {"content": "READY"}, "finish_reason": "stop"}]}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                requests.append((self.path, json.loads(self.rfile.read(
                    int(self.headers["Content-Length"])))))
                body = json.dumps(response).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/v1"
            self.assertEqual(smoke_test(url, "synthetic")["content"], "READY")
            self.assertEqual(requests[0][0], "/v1/chat/completions")
            self.assertFalse(requests[0][1]["chat_template_kwargs"]["enable_thinking"])
            response["choices"][0]["finish_reason"] = "length"
            with self.assertRaises(ValueError):
                smoke_test(url, "synthetic")
        finally:
            server.shutdown()
            worker.join()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
