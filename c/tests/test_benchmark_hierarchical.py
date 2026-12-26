"""Unit tests for the hierarchical context benchmark harness."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.benchmark_hierarchical import (
    make_session_id,
    record_base,
    record_error,
    extract_compaction_info,
    extract_verilog_files,
    mode_options,
    process_result,
    safe_verilog_filename,
    failure_message,
)


class TestSessionId(unittest.TestCase):
    def test_session_id_contains_components(self):
        sid = make_session_id("bench", "repeated", 1, "auto")
        self.assertIn("bench", sid)
        self.assertIn("repeated", sid)
        self.assertIn("r1", sid)
        self.assertIn("auto", sid)

    def test_session_ids_are_unique(self):
        sid1 = make_session_id("bench", "repeated", 1, "auto")
        sid2 = make_session_id("bench", "repeated", 1, "auto")
        self.assertNotEqual(sid1, sid2)


class TestRecordBase(unittest.TestCase):
    def test_record_base_has_required_fields(self):
        rec = record_base("repeated", 1, "auto", "glm-5.2", "sess-1")
        self.assertEqual(rec["schema_version"], 1)
        self.assertEqual(rec["workload"], "repeated")
        self.assertEqual(rec["run"], 1)
        self.assertEqual(rec["mode"], "auto")
        self.assertEqual(rec["model"], "glm-5.2")
        self.assertEqual(rec["session_id"], "sess-1")
        self.assertIn("timestamp", rec)

    def test_record_base_with_context_cap(self):
        rec = record_base("repeated", 1, "auto", "glm-5.2", "sess-1", context_cap=131072)
        self.assertEqual(rec["context_cap"], 131072)


class TestRecordError(unittest.TestCase):
    def test_error_record_has_error_field(self):
        rec = record_error("repeated", 1, "auto", "glm-5.2", "sess-1", "connection timeout")
        self.assertEqual(rec["error"], "connection timeout")
        self.assertEqual(rec["status"], "error")
        self.assertEqual(rec["workload"], "repeated")
        self.assertEqual(rec["mode"], "auto")


class TestExtractCompactionInfo(unittest.TestCase):
    def test_empty_response(self):
        info = extract_compaction_info({})
        self.assertEqual(info["block_count"], 0)
        self.assertEqual(info["max_tier"], 0)
        self.assertIsNone(info["active_tokens"])

    def test_compaction_with_blocks(self):
        result = {
            "compaction": {
                "active_tokens": 500,
                "blocks": [
                    {"id": "b1", "tier": 1},
                    {"id": "b2", "tier": 2},
                ],
                "summarized_messages": 10,
            }
        }
        info = extract_compaction_info(result)
        self.assertEqual(info["active_tokens"], 500)
        self.assertEqual(info["block_count"], 2)
        self.assertEqual(info["max_tier"], 2)
        self.assertEqual(info["compaction_summary_count"], 10)

    def test_non_halved_fallback_is_detected(self):
        result = {"compaction": {"events": [{"selection": {
            "mode": "model", "outcome": "fallback_deterministic"}}]}}
        self.assertTrue(extract_compaction_info(result)["selection_fallback"])

    def test_selection_metadata(self):
        result = {
            "compaction": {
                "blocks": [],
                "events": [{"selection": {
                    "mode": "model",
                    "fallback": True,
                    "selected_outcome": "invalid json"
                }}]
            }
        }
        info = extract_compaction_info(result)
        self.assertEqual(info["selection_mode"], "model")
        self.assertTrue(info["selection_fallback"])
        self.assertEqual(info["selection_reason"], "invalid json")


class TestExtractVerilogFiles(unittest.TestCase):
    def test_extract_verilog_fenced_blocks(self):
        content = """Here is the CPU design:

```verilog
// File: cpu.v
module cpu(input clk, input reset);
endmodule
```

And the testbench:

```systemverilog
// File: tb_cpu.sv
module tb_cpu;
endmodule
```
"""
        files = extract_verilog_files(content)
        self.assertEqual(len(files), 2)
        self.assertIn("cpu.v", files)
        self.assertIn("tb_cpu.sv", files)
        self.assertIn("module cpu", files["cpu.v"])
        self.assertIn("module tb_cpu", files["tb_cpu.sv"])

    def test_extract_without_filename_comment(self):
        content = """```verilog
module test(input a);
endmodule
```
"""
        files = extract_verilog_files(content)
        self.assertEqual(len(files), 1)
        # Should have a generated filename
        self.assertTrue(any(k.startswith("file_") for k in files.keys()))

    def test_extract_is_case_insensitive_and_allows_space(self):
        content = "```Verilog  \n// File: cpu.v\nmodule cpu; endmodule\n```"
        files = extract_verilog_files(content)
        self.assertIn("cpu.v", files)

    def test_extract_bare_file_comment_source(self):
        content = "// File: cpu.sv\nmodule cpu; endmodule\n"
        self.assertEqual(extract_verilog_files(content)["cpu.sv"], "module cpu; endmodule")

    def test_unsafe_filename_falls_back(self):
        self.assertEqual(safe_verilog_filename("../../escape.v", "file_0.sv"), "file_0.sv")
        self.assertEqual(safe_verilog_filename("cpu.sv", "file_0.sv"), "cpu.sv")

    def test_no_verilog_blocks(self):
        content = "Just some text, no code blocks."
        files = extract_verilog_files(content)
        self.assertEqual(len(files), 0)


class TestModeAndProcessHandling(unittest.TestCase):
    def test_mode_protocol_mapping(self):
        self.assertEqual(mode_options("auto")["context_compaction"], "auto")
        self.assertEqual(mode_options("deterministic")["context_compaction"], "hierarchical")
        self.assertEqual(mode_options("model")["context_compaction"], "hierarchical")
        self.assertEqual(mode_options("model")["context_selection"], "model")

    def test_completed_process_is_normalized(self):
        result = process_result(MagicMock(returncode=2, stdout="out", stderr="err"))
        self.assertEqual(result, {"returncode": 2, "output": "outerr"})


class TestSimulatorLifecycle(unittest.TestCase):
    def test_missing_vvp_preserves_compile_success(self):
        from tools.benchmark_hierarchical import run_verilog_workload
        response = (200, {"choices": [{"message": {"content": "// File: cpu.sv\nmodule cpu; endmodule\n"}}],
                          "usage": {}, "compaction": {"revision": 1}}, {})
        with patch("tools.benchmark_hierarchical.chat_completion", return_value=response), \
             patch("tools.benchmark_hierarchical.subprocess.run",
                   side_effect=[MagicMock(returncode=0, stdout="", stderr=""), FileNotFoundError]):
            rec = run_verilog_workload("http://127.0.0.1:8767/v1", "m", None, 1, "auto", "bench", 10, 2048)[0]
        self.assertEqual(rec["compile_returncode"], 0)
        self.assertEqual(rec["run_output"], "vvp not found")
        self.assertTrue(rec["simulation_skipped"])
        self.assertEqual(rec["simulation_status"], "not_attempted")

    def test_missing_iverilog_is_reported_skipped(self):
        from tools.benchmark_hierarchical import run_verilog_workload
        response = (200, {"choices": [{"message": {"content": "// File: cpu.sv\nmodule cpu; endmodule\n"}}],
                          "usage": {}, "compaction": {"revision": 1}}, {})
        with patch("tools.benchmark_hierarchical.chat_completion", return_value=response), \
             patch("tools.benchmark_hierarchical.subprocess.run", side_effect=FileNotFoundError):
            rec = run_verilog_workload("http://127.0.0.1:8767/v1", "m", None, 1, "auto", "bench", 10, 2048)[0]
        self.assertIsNone(rec["compile_returncode"])
        self.assertTrue(rec["simulation_skipped"])

    def test_iverilog_timeout_is_reported(self):
        from tools.benchmark_hierarchical import run_verilog_workload
        response = (200, {"choices": [{"message": {"content": "// File: cpu.sv\nmodule cpu; endmodule\n"}}],
                          "usage": {}, "compaction": {"revision": 1}}, {})
        with patch("tools.benchmark_hierarchical.chat_completion", return_value=response), \
             patch("tools.benchmark_hierarchical.subprocess.run",
                   side_effect=__import__('subprocess').TimeoutExpired("iverilog", 1)):
            rec = run_verilog_workload("http://127.0.0.1:8767/v1", "m", None, 1, "auto", "bench", 10, 2048)[0]
        self.assertEqual(rec["compile_returncode"], -1)
        self.assertIn("iverilog timeout", rec["compile_output"])

    def test_failure_message_includes_network_reason(self):
        result = {"error": {"status": "connection refused"}}
        self.assertEqual(failure_message(None, result, "chat failed"),
                         "chat failed: connection refused")

    def test_unknown_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            mode_options("unknown")


class TestBenchmarkIntegration(unittest.TestCase):
    """Test the benchmark harness with mocked HTTP calls."""

    @patch("tools.benchmark_hierarchical.chat_completion")
    @patch("tools.benchmark_hierarchical.http_request")
    def test_repeated_workload_produces_records(self, mock_http, mock_chat):
        from tools.benchmark_hierarchical import run_repeated_workload

        # Mock successful chat completion
        mock_chat.return_value = (200, {
            "choices": [{"message": {"content": "E-1 in src/mod_1.py, D-1, C-1, 51"}}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 50},
            "compaction": {
                "revision": 1,
                "blocks": [{"id": "b1", "tier": 1}],
                "summarized_messages": 5
            }
        }, {})

        results = run_repeated_workload(
            "http://127.0.0.1:8767/v1", "glm-5.2", None, 1, "auto", "bench", 900, 131072)

        # Should produce 2 records (early and late recall)
        self.assertEqual(len(results), 2)
        for rec in results:
            self.assertEqual(rec["workload"], "repeated")
            self.assertEqual(rec["mode"], "auto")
            self.assertEqual(rec["schema_version"], 1)
            self.assertIn("recall", rec)
            self.assertIn("elapsed_seconds", rec)

    @patch("tools.benchmark_hierarchical.chat_completion")
    def test_tiers_workload_not_triggered(self, mock_chat):
        from tools.benchmark_hierarchical import run_tiers_workload

        mock_chat.return_value = (200, {
            "choices": [{"message": {"content": "10 seconds, /var/log/app/f10.log"}}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 50},
            "compaction": {
                "blocks": [{"id": "b1", "tier": 1}],
                "summarized_messages": 10
            }
        }, {})

        results = run_tiers_workload(
            "http://127.0.0.1:8767/v1", "glm-5.2", None, 1, "auto", "bench", 900, 131072)

        self.assertEqual(len(results), 1)
        rec = results[0]
        self.assertEqual(rec["workload"], "tiers")
        self.assertFalse(rec["tier_triggered"])
        self.assertEqual(rec["tier_status"], "not_triggered")

    @patch("tools.benchmark_hierarchical.chat_completion")
    def test_error_handling(self, mock_chat):
        from tools.benchmark_hierarchical import run_repeated_workload

        mock_chat.return_value = (500, {"error": {"message": "internal error"}}, {})

        results = run_repeated_workload(
            "http://127.0.0.1:8767/v1", "glm-5.2", None, 1, "auto", "bench", 900, 131072)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["status"], "error")
        self.assertIn("error", results[0])


if __name__ == "__main__":
    unittest.main()
