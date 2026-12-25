"""Hierarchical context compression end to end: durable summaries, recovery, and
revision conflicts over HTTP, using a mock engine with a small context.

The mock counts a token per four prompt bytes and refuses at capacity (the same
shape the engines use). The gateway's hierarchical compaction creates durable
summary blocks, reuses them across turns, persists them to a SQLite database,
and supports exact recovery of original messages.
"""
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

SERVER = Path(__file__).resolve().parent.parent / "openai_server.py"
CAPACITY = 700            # tokens, a token per four bytes
SUMMARY = "SUMMARY: the user listed topics one to four."

MOCK_ENGINE = r'''#!/usr/bin/env python3
import json, os, sys
out, inp = sys.stdout.buffer, sys.stdin.buffer
cap = int(os.environ["MOCK_CTX"])
out.write(b"\x01\x01READY\x01\x01\n" + b"STAT 0 0 0 0 0\n"); out.flush()

def log(entry):
    with open(os.environ["MOCK_LOG"], "a") as f:
        f.write(json.dumps(entry) + "\n")

while True:
    line = inp.readline()
    if not line: break
    f = line.decode().strip().split()
    if not f or f[0] != "SUBMIT": continue
    rid, plen, max_tok = f[1], int(f[3]), int(f[4])
    prompt = inp.read(plen).decode("utf-8", "replace"); inp.read(1)
    tokens = (len(prompt.encode()) + 3) // 4
    if tokens >= cap:
        log({"prompt": prompt, "tokens": tokens, "refused": True})
        out.write(("ERROR %s CONTEXT_EXCEEDED prompt_tokens=%d requested=%d capacity=%d\n"
                   % (rid, tokens, max_tok, cap)).encode()); out.flush()
        continue
    log({"prompt": prompt, "tokens": tokens, "refused": False, "max_tokens": max_tok})
    out.write(("ACCEPT %s %d\n" % (rid, tokens)).encode()); out.flush()
    text = (SUMMARY if ("Summarize our conversation so far" in prompt
                       or "Summarize only the new completed message range at the end" in prompt)
            else "Noted, turn answered.")
    data = text.encode()
    out.write(("DATA %s %d\n" % (rid, len(data))).encode() + data + b"\n")
    out.write(("DONE %s STAT %d 1.0 50.0 1.0 %d 0\n" % (rid, len(text.split()), tokens)).encode())
    out.flush()
'''.replace("SUMMARY", repr(SUMMARY))


def filler(i):
    return f"Topic {i}: " + ("lorem ipsum dolor sit amet " * 10).strip()


def conversation(turns):
    messages = [{"role": "system", "content": "You are a helpful assistant."}]
    for i in range(turns):
        messages.append({"role": "user", "content": filler(i)})
        messages.append({"role": "assistant", "content": f"Reply {i}: " + "noted " * 40})
    messages.append({"role": "user", "content": "What was the last topic?"})
    return messages


@unittest.skipUnless(os.name == "posix",
                     "the mock engine is a shebang script the gateway execs directly")
class HierarchicalContextE2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        (Path(cls.tmp.name) / "config.json").write_text(
            json.dumps({"model_type": "glm_moe_dsa"}), encoding="utf-8")
        mock = Path(cls.tmp.name) / "mock_engine.py"
        mock.write_text(MOCK_ENGINE)
        mock.chmod(0o755)
        cls.log = Path(cls.tmp.name) / "prompts.jsonl"
        cls.log.touch()
        cls.db_path = Path(cls.tmp.name) / "context.db"
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            cls.port = probe.getsockname()[1]
        env = dict(os.environ, MOCK_LOG=str(cls.log), MOCK_CTX=str(CAPACITY),
                   CTX=str(CAPACITY), COLI_CONTEXT_DB=str(cls.db_path))
        env.pop("COLI_API_KEY", None)
        env.pop("COLI_COMPACT", None)
        cls.server = subprocess.Popen(
            [sys.executable, str(SERVER), "--model", cls.tmp.name, "--engine", str(mock),
             "--port", str(cls.port), "--max-tokens", "64"],
            env=env, stderr=subprocess.DEVNULL)
        cls.base = f"http://127.0.0.1:{cls.port}/v1"
        for _ in range(100):
            try:
                with urllib.request.urlopen(cls.base + "/models", timeout=2) as resp:
                    cls.model = json.loads(resp.read())["data"][0]["id"]
                    return
            except OSError:
                if cls.server.poll() is not None:
                    raise RuntimeError("gateway exited during startup")
                time.sleep(0.1)
        raise RuntimeError("gateway did not come up")

    @classmethod
    def tearDownClass(cls):
        cls.server.terminate()
        cls.server.wait(timeout=5)
        cls.tmp.cleanup()

    def prompts(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def post(self, body, stream=False):
        body = dict(body, stream=stream, model=self.model)
        req = urllib.request.Request(self.base + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            headers = dict(resp.headers)
            if not stream:
                return json.loads(resp.read()), headers
            events = []
            for raw in resp:
                line = raw.decode().strip()
                if line.startswith("data: ") and line != "data: [DONE]":
                    events.append(json.loads(line[6:]))
            return events, headers

    def post_error(self, body):
        body = dict(body, model=self.model)
        req = urllib.request.Request(self.base + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return None, json.loads(resp.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def http(self, method, path, body=None):
        url = self.base + path
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_1_hierarchical_overflow_creates_blocks(self):
        """A conversation that overflows creates durable summary blocks."""
        messages = conversation(6)
        body = {
            "messages": messages,
            "max_tokens": 16,
            "context_compaction": "hierarchical",
            "context_session": {"id": "sess-1", "branch": "main", "revision": 0}
        }
        reply, headers = self.post(body)
        self.assertEqual(reply["choices"][0]["message"]["content"], "Noted, turn answered.")
        compaction = reply["compaction"]
        self.assertEqual(compaction["mode"], "hierarchical")
        self.assertEqual(compaction["session_id"], "sess-1")
        self.assertEqual(compaction["branch"], "main")
        self.assertGreater(compaction["revision"], 0)
        self.assertGreater(compaction["summarized_messages"], 0)
        self.assertIn("blocks", compaction)
        self.assertIsInstance(compaction["blocks"], list)
        self.assertGreater(len(compaction["blocks"]), 0)
        block = compaction["blocks"][0]
        self.assertIn("id", block)
        self.assertIn("start", block)
        self.assertIn("end", block)
        self.assertIn("summary", block)
        self.assertEqual(block["summary"], SUMMARY)
        # Header set when blocks are active
        self.assertEqual(headers.get("x-colibri-compacted-messages"),
                         str(compaction["summarized_messages"]))

    def test_2_same_summary_reused_on_followup(self):
        """A follow-up turn reuses the existing summary without re-summarizing."""
        messages = conversation(6)
        body = {
            "messages": messages,
            "max_tokens": 16,
            "context_compaction": "hierarchical",
            "context_session": {"id": "sess-2", "branch": "main", "revision": 0}
        }
        reply, _ = self.post(body)
        first_blocks = len(reply["compaction"]["blocks"])
        self.assertGreater(first_blocks, 0)

        # An identical retry never duplicates or rewrites an earlier block. Token
        # measurements may select another completed range, whose block is new.
        retry, _ = self.post(body)
        retry_blocks = {b["id"]: b["summary"] for b in retry["compaction"]["blocks"]}
        self.assertEqual(len(retry_blocks), len(retry["compaction"]["blocks"]))
        for block in reply["compaction"]["blocks"]:
            self.assertEqual(retry_blocks[block["id"]], block["summary"])

        # A follow-up may add a new block, but every earlier block stays unchanged.
        messages = messages + [
            {"role": "assistant", "content": "Noted, turn answered."},
            {"role": "user", "content": "And the one before?"}
        ]
        body["messages"] = messages
        body["context_session"]["revision"] = reply["compaction"]["revision"]
        followup, _ = self.post(body)
        previous = {b["id"]: b["summary"] for b in reply["compaction"]["blocks"]}
        retained = {b["id"]: b["summary"] for b in followup["compaction"]["blocks"]}
        for block_id, summary in previous.items():
            self.assertEqual(retained[block_id], summary)

    def test_3_restart_persists_blocks(self):
        """Blocks survive a server restart via COLI_CONTEXT_DB."""
        messages = conversation(6)
        body = {
            "messages": messages,
            "max_tokens": 16,
            "context_compaction": "hierarchical",
            "context_session": {"id": "sess-3", "branch": "main", "revision": 0}
        }
        reply, _ = self.post(body)
        first_revision = reply["compaction"]["revision"]
        self.assertGreater(first_revision, 0)

        # Restart the server
        self.server.terminate()
        self.server.wait(timeout=5)
        mock = Path(self.tmp.name) / "mock_engine.py"
        env = dict(os.environ, MOCK_LOG=str(self.log), MOCK_CTX=str(CAPACITY),
                   CTX=str(CAPACITY), COLI_CONTEXT_DB=str(self.db_path))
        env.pop("COLI_API_KEY", None)
        env.pop("COLI_COMPACT", None)
        self.server = subprocess.Popen(
            [sys.executable, str(SERVER), "--model", self.tmp.name, "--engine", str(mock),
             "--port", str(self.port), "--max-tokens", "64"],
            env=env, stderr=subprocess.DEVNULL)
        for _ in range(100):
            try:
                with urllib.request.urlopen(self.base + "/models", timeout=2) as resp:
                    json.loads(resp.read())
                    break
            except OSError:
                if self.server.poll() is not None:
                    raise RuntimeError("gateway exited during restart")
                time.sleep(0.1)

        # Same session, same history: should find the persisted block
        messages = messages + [
            {"role": "assistant", "content": "Noted, turn answered."},
            {"role": "user", "content": "What about topic 0?"}
        ]
        body["messages"] = messages
        body["context_session"]["revision"] = first_revision
        reply2, _ = self.post(body)
        # Found the persisted block, did not re-summarize
        self.assertGreater(len(reply2["compaction"]["blocks"]), 0)
        later = [p for p in self.prompts() if "topic 0" in p.get("prompt", "")]
        self.assertFalse(any(("Summarize our conversation so far" in p["prompt"] or
                                          "Summarize only the new completed" in p["prompt"]) for p in later),
                         "re-summarized after restart instead of using persisted block")

    def test_4_revision_conflict_on_edited_prefix(self):
        """A same-branch request with an edited prefix returns 409."""
        # First establish a session
        messages = conversation(6)
        body = {
            "messages": messages,
            "max_tokens": 16,
            "context_compaction": "hierarchical",
            "context_session": {"id": "sess-4", "branch": "main", "revision": 0}
        }
        reply, _ = self.post(body)
        committed_revision = reply["compaction"]["revision"]

        # Now send a modified prefix with the same session/branch but claiming the old revision
        messages_edited = conversation(6)
        messages_edited[1] = {"role": "user", "content": filler(999)}  # different first user message
        body["messages"] = messages_edited
        body["context_session"]["revision"] = committed_revision
        code, error = self.post_error(body)
        self.assertEqual(code, 409)
        self.assertEqual(error["error"]["code"], "context_revision_conflict")

    def test_5_malformed_session_options_return_400(self):
        """Invalid context_session options return 400."""
        body = {
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 16,
            "context_compaction": "hierarchical",
            "context_session": {"id": 123}  # id must be a string
        }
        code, error = self.post_error(body)
        self.assertEqual(code, 400)

    def test_6_streaming_reports_compaction_first(self):
        """Streaming hierarchical responses report compaction before content."""
        messages = conversation(6)
        body = {
            "messages": messages,
            "max_tokens": 16,
            "context_compaction": "hierarchical",
            "context_session": {"id": "sess-6", "branch": "main", "revision": 0}
        }
        events, headers = self.post(body, stream=True)
        marks = [e for e in events if "compaction" in e]
        self.assertEqual(len(marks), 1)
        first_text = next(i for i, e in enumerate(events)
                          if any(c.get("delta", {}).get("content") for c in e.get("choices", [])))
        self.assertLess(events.index(marks[0]), first_text)
        self.assertEqual(marks[0]["compaction"]["mode"], "hierarchical")
        self.assertEqual(marks[0]["compaction"]["session_id"], "sess-6")
        self.assertIn("blocks", marks[0]["compaction"])
        self.assertIn("x-colibri-compacted-messages", headers)

    def test_7_list_blocks(self):
        """GET /v1/context/sessions/{id}/blocks lists the session's blocks."""
        # First create a session with blocks
        messages = conversation(6)
        body = {
            "messages": messages,
            "max_tokens": 16,
            "context_compaction": "hierarchical",
            "context_session": {"id": "sess-7", "branch": "main", "revision": 0}
        }
        self.post(body)

        # List blocks
        status, result = self.http("GET", "/context/sessions/sess-7/blocks?branch=main")
        self.assertEqual(status, 200)
        self.assertIn("blocks", result)
        self.assertIn("revision", result)
        self.assertGreater(len(result["blocks"]), 0)
        block = result["blocks"][0]
        self.assertIn("id", block)
        self.assertIn("summary", block)

    def test_8_search_blocks_and_originals(self):
        """GET /v1/context/sessions/{id}/search finds content."""
        # Create a session with known content
        messages = conversation(4)
        body = {
            "messages": messages,
            "max_tokens": 16,
            "context_compaction": "hierarchical",
            "context_session": {"id": "sess-8", "branch": "main", "revision": 0}
        }
        self.post(body)

        # Search for "Topic 0" which should be in the original messages
        status, result = self.http("GET", "/context/sessions/sess-8/search?q=Topic+0&branch=main")
        self.assertEqual(status, 200)
        self.assertIn("results", result)
        self.assertIsInstance(result["results"], list)
        self.assertGreater(len(result["results"]), 0, "search returned no results for known content")
        found = any("topic 0" in json.dumps(r).lower() for r in result["results"])
        self.assertTrue(found, "no search result contained the searched term")

    def test_9_exact_recovery(self):
        """POST /v1/context/recovery returns exact original messages."""
        # Create a session
        messages = conversation(4)
        body = {
            "messages": messages,
            "max_tokens": 16,
            "context_compaction": "hierarchical",
            "context_session": {"id": "sess-9", "branch": "main", "revision": 0}
        }
        reply, _ = self.post(body)
        block_id = reply["compaction"]["blocks"][0]["id"]

        # Recover the exact original messages from that block
        recovery_body = {
            "model": self.model,
            "context_session": {"id": "sess-9", "branch": "main"},
            "block_id": block_id
        }
        status, result = self.http("POST", "/context/recovery", recovery_body)
        self.assertEqual(status, 200)
        self.assertIn("messages", result)
        # The recovered messages should contain the original content
        recovered_text = json.dumps(result["messages"])
        self.assertIn("Topic 0", recovered_text)
        self.assertIn("Topic 1", recovered_text)

    def test_10_delete_session_branch(self):
        """DELETE /v1/context/sessions/{id}?branch=main deletes the branch."""
        # Create a session
        messages = conversation(4)
        body = {
            "messages": messages,
            "max_tokens": 16,
            "context_compaction": "hierarchical",
            "context_session": {"id": "sess-10", "branch": "main", "revision": 0}
        }
        self.post(body)

        # Verify blocks exist
        status, result = self.http("GET", "/context/sessions/sess-10/blocks?branch=main")
        self.assertEqual(status, 200)
        self.assertGreater(len(result["blocks"]), 0)

        # Delete the branch
        status, result = self.http("DELETE", "/context/sessions/sess-10?branch=main")
        self.assertEqual(status, 200)
        self.assertTrue(result["deleted"])

        # Verify blocks are gone
        status, result = self.http("GET", "/context/sessions/sess-10/blocks?branch=main")
        self.assertEqual(status, 404)
        self.assertEqual(result["error"]["code"], "context_session_not_found")

    def test_11_health_reports_hierarchical_support(self):
        """Health endpoint reports hierarchical context support."""
        with urllib.request.urlopen(self.base[:-len("/v1")] + "/health", timeout=5) as resp:
            health = json.loads(resp.read())
        self.assertIs(health.get("context_compaction"), True)
        self.assertIs(health.get("hierarchical_context"), True)

    def test_12_auto_off_compatibility(self):
        """Existing auto/off compaction behavior is unchanged."""
        messages = conversation(6)
        # Auto mode still works
        reply, _ = self.post({"messages": messages, "max_tokens": 16,
                              "context_compaction": "auto"})
        self.assertEqual(reply["choices"][0]["message"]["content"], "Noted, turn answered.")
        self.assertIn("compaction", reply)
        # Off mode (default) still works for short conversations
        reply2, _ = self.post({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16})
        self.assertEqual(reply2["choices"][0]["message"]["content"], "Noted, turn answered.")


if __name__ == "__main__":
    unittest.main()
