#!/usr/bin/env python3
"""Benchmark harness for hierarchical context compression.

Runs a suite of workloads against a running colibri server and emits structured
JSONL results for comparing compaction modes across repeated runs.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import urllib.error
import urllib.request

SCHEMA_VERSION = 1


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def make_session_id(prefix, workload, run, mode):
    return f"{prefix}-{workload}-r{run}-{mode}-{uuid.uuid4().hex[:8]}"


def http_request(base_url, path, method="GET", body=None, api_key=None, timeout=900):
    url = base_url.rstrip("/") + path
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read()), dict(resp.headers)
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            result = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            result = {"error": {"status": raw.decode("utf-8", "replace")[:1000]}}
        return e.code, result, {}
    except (urllib.error.URLError, TimeoutError, ValueError) as e:
        return None, {"error": {"status": str(getattr(e, "reason", e))}}, {}


def mode_options(mode):
    if mode not in ("auto", "deterministic", "model"):
        raise ValueError(f"unknown compaction mode: {mode}")
    return {
        "context_compaction": "auto" if mode == "auto" else "hierarchical",
        "context_selection": "model" if mode == "model" else "deterministic",
    }


def chat_completion(base_url, model, messages, api_key=None, timeout=900,
                    context_compaction=None, context_session=None,
                    context_selection=None, max_tokens=2048, stream=False,
                    reasoning_effort=None):
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
    }
    if context_compaction is not None:
        body["context_compaction"] = context_compaction
    if context_session is not None:
        body["context_session"] = context_session
    if context_selection is not None:
        body["context_selection"] = context_selection
    if reasoning_effort is not None:
        body["reasoning_effort"] = reasoning_effort
    if stream:
        body["stream"] = True
        req = urllib.request.Request(
            base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json",
                     **({"Authorization": f"Bearer {api_key}"} if api_key else {})})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                events = []
                for raw in response:
                    line = raw.decode().strip()
                    if line.startswith("data: ") and line != "data: [DONE]":
                        events.append(json.loads(line[6:]))
                return response.status, events, dict(response.headers)
        except urllib.error.HTTPError as error:
            raw = error.read()
            try:
                result = json.loads(raw)
            except (ValueError, UnicodeDecodeError):
                result = {"error": {"status": raw.decode("utf-8", "replace")[:1000]}}
            return error.code, result, {}
        except (urllib.error.URLError, TimeoutError, ValueError) as error:
            return None, {"error": {"status": str(getattr(error, "reason", error))}}, {}
    status, result, headers = http_request(
        base_url, "/chat/completions", "POST", body, api_key, timeout)
    return status, result, headers


def get_health(base_url, api_key=None):
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    try:
        status, result, _ = http_request(base, "/health", "GET", api_key=api_key, timeout=30)
        return status, result
    except Exception:
        return None, None


def get_vram_usage():
    """Return VRAM usage from nvidia-smi, or None if unavailable."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            lines = result.stdout.strip().split("\n")
            gpus = []
            for line in lines:
                parts = line.split(", ")
                if len(parts) == 2:
                    gpus.append({
                        "used_mb": int(parts[0]),
                        "total_mb": int(parts[1])
                    })
            return gpus
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return None


def record_base(workload, run, mode, model, session_id, context_cap=None):
    return {
        "schema_version": SCHEMA_VERSION,
        "timestamp": utc_now(),
        "workload": workload,
        "run": run,
        "mode": mode,
        "model": model,
        "session_id": session_id,
        "context_cap": context_cap,
    }


def record_error(workload, run, mode, model, session_id, error, context_cap=None):
    rec = record_base(workload, run, mode, model, session_id, context_cap)
    rec["error"] = error
    rec["status"] = "error"
    return rec


def failure_message(status, result, prefix):
    error = result.get("error", {}) if isinstance(result, dict) else {}
    detail = error.get("status") or error.get("message") or status or "unknown error"
    return f"{prefix}: {detail}"


def extract_compaction_info(result):
    """Extract compaction metadata from a chat completion response."""
    info = {
        "active_tokens": None,
        "block_count": 0,
        "max_tier": 0,
        "selection_mode": None,
        "selection_fallback": False,
        "selection_reason": None,
        "compaction_summary_count": 0,
    }
    compaction = result.get("compaction", {})
    if compaction:
        info["active_tokens"] = compaction.get("active_tokens")
        blocks = compaction.get("blocks", [])
        info["block_count"] = len(blocks)
        if blocks:
            tiers = [b.get("tier", 1) for b in blocks]
            info["max_tier"] = max(tiers)
        info["compaction_summary_count"] = compaction.get("summarized_messages", 0)
        events = compaction.get("events", [])
        selection = events[-1].get("selection", {}) if events else {}
        if selection:
            info["selection_mode"] = selection.get("mode")
            info["selection_fallback"] = bool(
                selection.get("fallback") or
                selection.get("outcome") == "fallback_deterministic" or
                selection.get("selected_outcome") == "fallback_deterministic")
            info["selection_reason"] = selection.get("selected_outcome") or selection.get("outcome")
    return info


def run_repeated_workload(base_url, model, api_key, run, mode, prefix, timeout, context_cap):
    """Build a long coding/debug history with exact identifiers, then test recall."""
    session_id = make_session_id(prefix, "repeated", run, mode)
    messages = [
        {"role": "system", "content": "You are a senior software engineer debugging a large Python codebase."}
    ]

    # Build history with exact error codes, decisions, and file references
    for i in range(1, 15):
        messages.append({
            "role": "user",
            "content": f"Error E-{i}: TypeError in src/mod_{i}.py line {100+i}: "
                       f"'NoneType' object has no attribute 'process'. "
                       f"Stack trace shows call from src/handler.py:{200+i}. "
                       f"Decision D-{i}: Add null check before calling process(). "
                       f"Constraint C-{i}: Must not change public API of mod_{i}. "
                       f"Also note: config value MAX_RETRIES should be {50+i} for this module."
        })
        messages.append({
            "role": "assistant",
            "content": f"Fixed E-{i} in src/mod_{i}.py. Added null check as per D-{i}. "
                       f"Updated config MAX_RETRIES to {50+i}. Constraint C-{i} satisfied."
        })
        # Add some filler to make the context substantial
        messages.append({
            "role": "user",
            "content": f"Also, the test suite for module {i} is in tests/test_mod_{i}.py. "
                       f"Run it with pytest -x. The tests should all pass after the fix. "
                       f"Make sure to check edge cases with empty input and timeout scenarios."
        })
        messages.append({
            "role": "assistant",
            "content": f"Tests in tests/test_mod_{i}.py all pass. Edge cases verified."
        })

    # Now ask recall questions about early and late targets
    recall_targets = [
        ("early", "E-1", "src/mod_1.py", "D-1", "C-1", "51"),
        ("late", "E-14", "src/mod_14.py", "D-14", "C-14", "64"),
    ]

    results = []
    revision = 0
    for phase, error_id, file_path, decision_id, constraint_id, config_val in recall_targets:
        messages.append({
            "role": "user",
            "content": f"What was the exact error code, file, decision, constraint, "
                       f"and MAX_RETRIES config value for the first module we fixed?"
            if phase == "early" else
            f"What was the exact error code, file, decision, constraint, "
            f"and MAX_RETRIES config value for the last module we fixed?"
        })

        start = time.time()
        status, result, headers = chat_completion(
            base_url, model, messages, api_key, timeout,
            **mode_options(mode),
            context_session={"id": session_id, "branch": "main", "revision": revision},
            max_tokens=512)
        elapsed = time.time() - start

        if status != 200:
            results.append(record_error("repeated", run, mode, model, session_id,
                                        failure_message(status, result, "chat failed"), context_cap))
            return results

        choice = result.get("choices", [{}])[0]
        content = choice.get("message", {}).get("content", "")
        usage = result.get("usage", {})
        compaction_info = extract_compaction_info(result)
        revision = result.get("compaction", {}).get("revision", revision)

        # Check recall accuracy
        recall = {
            "error_code": error_id in content,
            "file_path": file_path in content,
            "decision": decision_id in content,
            "constraint": constraint_id in content,
            "config_value": config_val in content,
        }

        rec = record_base("repeated", run, mode, model, session_id, context_cap)
        rec.update({
            "phase": phase,
            "elapsed_seconds": elapsed,
            "usage": usage,
            "response_length": len(content),
            "recall": recall,
            "recall_all_correct": all(recall.values()),
        })
        rec.update(compaction_info)
        results.append(rec)

        messages.append({"role": "assistant", "content": content})

    return results


def run_tiers_workload(base_url, model, api_key, run, mode, prefix, timeout, context_cap):
    """Build history long enough to potentially trigger tier merges."""
    session_id = make_session_id(prefix, "tiers", run, mode)
    messages = [
        {"role": "system", "content": "You are tracking a long development session."}
    ]

    # Build substantial history
    for i in range(1, 20):
        messages.append({
            "role": "user",
            "content": f"Task {i}: Implement feature F-{i} in src/feature_{i}.py. "
                       f"Requirements: must handle async I/O, support timeout of {10*i} seconds, "
                       f"and log to /var/log/app/f{i}.log. Integration test in tests/integration/f{i}_test.py."
        })
        messages.append({
            "role": "assistant",
            "content": f"Feature F-{i} implemented. Async I/O with {10*i}s timeout. "
                       f"Logging configured. Integration tests pass."
        })

    # Ask a question that requires the full context
    messages.append({
        "role": "user",
        "content": "What was the timeout for feature F-5, and what log file does F-10 write to?"
    })

    start = time.time()
    status, result, headers = chat_completion(
        base_url, model, messages, api_key, timeout,
        **mode_options(mode),
        context_session={"id": session_id, "branch": "main", "revision": 0},
        max_tokens=512)
    elapsed = time.time() - start

    if status != 200:
        return [record_error("tiers", run, mode, model, session_id,
                             failure_message(status, result, "chat failed"), context_cap)]

    choice = result.get("choices", [{}])[0]
    content = choice.get("message", {}).get("content", "")
    usage = result.get("usage", {})
    compaction_info = extract_compaction_info(result)

    # Check if tiers were triggered
    tier_triggered = compaction_info["max_tier"] > 1
    if not tier_triggered:
        status_note = "not_triggered"
    else:
        status_note = "triggered"

    rec = record_base("tiers", run, mode, model, session_id, context_cap)
    rec.update({
        "elapsed_seconds": elapsed,
        "usage": usage,
        "tier_triggered": tier_triggered,
        "tier_status": status_note,
        "response_length": len(content),
    })
    rec.update(compaction_info)
    return [rec]


def run_recovery_workload(base_url, model, api_key, run, mode, prefix, timeout, context_cap):
    """Test exact recovery, search, and block listing."""
    session_id = make_session_id(prefix, "recovery", run, mode)
    messages = [
        {"role": "system", "content": "You are debugging a production issue."}
    ]

    # Build some history with unique identifiers
    for i in range(1, 17):
        messages.append({
            "role": "user",
            "content": f"Production error PROD-{i}: Database connection timeout on "
                       f"server db-{i}.example.com at {14+i}:00 UTC. Query was SELECT * FROM orders "
                       f"WHERE customer_id = {1000+i}. Table has {50000*i} rows. "
                       f"Index on customer_id exists but is fragmented. " +
                       ("Diagnostic frame: connection timed out; " * 12)
        })
        messages.append({
            "role": "assistant",
            "content": f"Analyzed PROD-{i}. Recommend REINDEX on customer_id column. "
                       f"Temporary fix: add LIMIT 1000 to query."
        })

    # Ask a question to trigger compaction
    messages.append({
        "role": "user",
        "content": "How many production database errors did we see today?"
    })

    start = time.time()
    status, result, headers = chat_completion(
        base_url, model, messages, api_key, timeout,
        **mode_options(mode),
        context_session={"id": session_id, "branch": "main", "revision": 0},
        max_tokens=256)
    elapsed = time.time() - start

    if status != 200:
        return [record_error("recovery", run, mode, model, session_id,
                             failure_message(status, result, "chat failed"), context_cap)]

    compaction_info = extract_compaction_info(result)
    content = result.get("choices", [{}])[0].get("message", {}).get("content", "")
    revision = result.get("compaction", {}).get("revision", 0)
    stream_metadata_first = False
    if revision:
        messages += [{"role": "assistant", "content": content},
                     {"role": "user", "content": "Continue with the recovery plan."}]
        _sstatus, events, _headers = chat_completion(
            base_url, model, messages, api_key, timeout,
            **mode_options(mode),
            context_session={"id": session_id, "branch": "main", "revision": revision},
            max_tokens=64, stream=True)
        if _sstatus == 200 and isinstance(events, list):
            first_metadata = next((i for i, event in enumerate(events) if "compaction" in event), None)
            first_text = next((i for i, event in enumerate(events)
                               for choice in event.get("choices", [])
                               if choice.get("delta", {}).get("content") or
                               choice.get("delta", {}).get("reasoning_content")), None)
            stream_metadata_first = (first_metadata is not None and first_text is not None and
                                     first_metadata < first_text)
    block_id = None
    if compaction_info["block_count"] > 0:
        # Get block ID from blocks list
        blocks_url = f"/context/sessions/{session_id}/blocks?branch=main"
        bstatus, blocks_result, _ = http_request(base_url, blocks_url, "GET", api_key=api_key)
        if bstatus == 200 and blocks_result.get("blocks"):
            block_id = blocks_result["blocks"][0].get("id")

    # Test recovery of exact original
    recovery_result = None
    if block_id:
        recovery_body = {
            "model": model,
            "context_session": {"id": session_id, "branch": "main"},
            "block_id": block_id,
            "limit": 10
        }
        rstatus, recovery_result, _ = http_request(
            base_url, "/context/recovery", "POST", recovery_body, api_key=api_key, timeout=timeout)

    rec = record_base("recovery", run, mode, model, session_id, context_cap)
    rec.update({
        "elapsed_seconds": elapsed,
        "recovery_status": rstatus if recovery_result is not None else None,
        "recovery_success": rstatus == 200 if recovery_result is not None else False,
        "recovery_exact": (recovery_result["messages"][0]["message"]["content"] == messages[1]["content"]
                           if recovery_result and rstatus == 200 and recovery_result.get("messages") else False),
        "recovered_messages": len(recovery_result.get("messages", [])) if recovery_result and rstatus == 200 else 0,
        "stream_metadata_first": stream_metadata_first,
        "stream_status": _sstatus if revision else None,
        "stream_error": (failure_message(_sstatus, events, "stream failed")
                         if revision and _sstatus != 200 else None),
    })
    rec.update(compaction_info)
    return [rec]


def safe_verilog_filename(filename, fallback):
    if (not isinstance(filename, str) or len(filename) > 128 or
            not re.fullmatch(r"[A-Za-z0-9_.-]+\.(?:v|sv)", filename) or
            ".." in filename or "\x00" in filename):
        return fallback
    return filename


def extract_verilog_files(content):
    """Extract fenced Verilog/SystemVerilog source files from response."""
    pattern = re.compile(r'```(verilog|systemverilog|system-verilog|sv)\s*\n(.*?)```',
                         re.DOTALL | re.IGNORECASE)
    files = {}
    for match in pattern.finditer(content):
        lang = match.group(1)
        code = match.group(2).strip()
        # Try to extract filename from comment or use counter
        filename_match = re.search(r'//\s*File:\s*(\S+)', code)
        ext = "sv" if lang.lower() in ("systemverilog", "system-verilog", "sv") else "v"
        fallback = f"file_{len(files)}.{ext}"
        filename = safe_verilog_filename(filename_match.group(1) if filename_match else fallback,
                                         fallback)
        files[filename] = code
    if not files:
        matches = list(re.finditer(r'//\s*File:\s*(\S+)\s*\n', content))
        for index, match in enumerate(matches):
            start = match.end()
            end = matches[index + 1].start() if index + 1 < len(matches) else len(content)
            code = content[start:end].strip()
            module_start = code.find("module ")
            package_start = code.find("package ")
            if module_start >= 0 or package_start >= 0:
                code = code[min(x for x in (module_start, package_start) if x >= 0):]
                files[safe_verilog_filename(match.group(1), f"file_{len(files)}.sv")] = code.strip()
    return files


def process_result(result):
    if result is None or isinstance(result, dict):
        return result
    return {"returncode": result.returncode,
            "output": (result.stdout or "") + (result.stderr or "")}


def run_verilog_workload(base_url, model, api_key, run, mode, prefix, timeout, context_cap):
    """Build an RV32I processor in bounded, compileable stages."""
    session_id = make_session_id(prefix, "verilog", run, mode)
    messages = [
        {"role": "system", "content": "You are a digital design engineer implementing a RISC processor in Verilog."},
        {"role": "user", "content": """Build an RV32I five-stage pipelined processor in synthesizable SystemVerilog.
Stages: IF, ID, EX, MEM, WB. Include a zeroed x0 register file, I/S/B/U/J immediates,
ALU add/sub/slt/sltu/xor/or/and/sll/srl/sra, branches beq/bne/blt/bge/bltu/bgeu,
jal/jalr, lb/lh/lw/lbu/lhu/sb/sh/sw, forwarding, load-use stalls, control hazards,
and synchronous reset. Use the existing design constraints in this session when present.
Output only the requested file at each stage, starting with // File: <filename>."""},
    ]
    stages = [
        ("rv32i_pkg.sv", "Create rv32i_pkg.sv with opcode/funct constants, ALU control encodings, and immediate decode helpers for I, S, B, U, and J instructions."),
        ("rv32i_decode.sv", "Create rv32i_decode.sv using rv32i_pkg. Decode all required ALU, branch, jump, load/store instructions and emit complete pipeline control signals."),
        ("rv32i_alu.sv", "Create rv32i_alu.sv using rv32i_pkg. Implement every ALU operation and all signed/unsigned branch comparisons."),
        ("rv32i_pipeline.sv", "Create rv32i_pipeline.sv using the package, decoder and ALU. Include IF/ID/EX/MEM/WB registers, register file, data memory, forwarding, load-use stalls, control flushes and synchronous reset."),
        ("tb_cpu.sv", "Create tb_cpu.sv with a self-checking testbench for arithmetic, logic, memory, branches, jal/jalr, forwarding and load-use stalls. End successful tests with the exact line TEST PASSED."),
    ]
    files = {}
    source_parts = []
    usage = {}
    elapsed = 0.0
    revision = 0
    compaction_info = {}
    for filename, instruction in stages:
        messages.append({"role": "user", "content": instruction})
        started = time.time()
        status, result, _headers = chat_completion(
            base_url, model, messages, api_key, timeout,
            **mode_options(mode),
            context_session={"id": session_id, "branch": "main", "revision": revision},
            max_tokens=4096, reasoning_effort="none")
        elapsed += time.time() - started
        if status != 200:
            return [record_error("verilog", run, mode, model, session_id,
                                 failure_message(status, result, f"{filename} failed"), context_cap)]
        content = result.get("choices", [{}])[0].get("message", {}).get("content", "")
        source_parts.append(content)
        files.update(extract_verilog_files(content))
        revision = result.get("compaction", {}).get("revision", revision)
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            usage[key] = usage.get(key, 0) + result.get("usage", {}).get(key, 0)
        compaction_info = extract_compaction_info(result)
        messages.append({"role": "assistant", "content": content})

    compile_result = None
    run_result = None
    fix_attempts = 0
    compile_fix_error = None
    if files:
        with tempfile.TemporaryDirectory() as tmpdir:
            while True:
                for fname, code in files.items():
                    target = (Path(tmpdir) / fname).resolve()
                    if target.parent != Path(tmpdir).resolve():
                        return [record_error("verilog", run, mode, model, session_id,
                                             "unsafe generated filename", context_cap)]
                    target.write_text(code, encoding="utf-8")
                v_files = list(Path(tmpdir).glob("*.v")) + list(Path(tmpdir).glob("*.sv"))
                if not v_files:
                    break
                try:
                    compile_result = subprocess.run(
                        ["iverilog", "-g2012", "-o", Path(tmpdir) / "simv"] + [str(f) for f in v_files],
                        capture_output=True, text=True, timeout=120)
                except FileNotFoundError:
                    compile_result = {"returncode": None, "output": "iverilog not found"}
                except subprocess.TimeoutExpired:
                    compile_result = {"returncode": -1, "output": "iverilog timeout"}
                if compile_result and process_result(compile_result)["returncode"] == 0:
                    try:
                        run_result = subprocess.run(
                            ["vvp", Path(tmpdir) / "simv"],
                            capture_output=True, text=True, timeout=120)
                    except FileNotFoundError:
                        run_result = {"returncode": None, "output": "vvp not found"}
                    except subprocess.TimeoutExpired:
                        run_result = {"returncode": -1, "output": "vvp timeout"}
                    break
                if fix_attempts >= 2 or not compile_result or process_result(compile_result)["returncode"] is None:
                    break
                fix_attempts += 1
                diagnostics = process_result(compile_result)["output"][:8000]
                messages.append({"role": "user", "content":
                    "The generated processor fails to compile. Return corrected complete source files "
                    "with // File: comments and no explanations. Fix every reported error and preserve "
                    "the required behavior. Compiler diagnostics:\n" + diagnostics})
                started = time.time()
                status, fix_result, _headers = chat_completion(
                    base_url, model, messages, api_key, timeout,
                    **mode_options(mode),
                    context_session={"id": session_id, "branch": "main", "revision": revision},
                    max_tokens=8192, reasoning_effort="none")
                elapsed += time.time() - started
                if status != 200:
                    compile_fix_error = failure_message(status, fix_result, "fix request failed")
                    break
                content = fix_result.get("choices", [{}])[0].get("message", {}).get("content", "")
                source_parts.append(content)
                files.update(extract_verilog_files(content))
                revision = fix_result.get("compaction", {}).get("revision", revision)
                for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                    usage[key] = usage.get(key, 0) + fix_result.get("usage", {}).get(key, 0)
                compaction_info = extract_compaction_info(fix_result)
                messages.append({"role": "assistant", "content": content})

    compile_result = process_result(compile_result)
    run_result = process_result(run_result)
    testbench_output = run_result["output"] if run_result else ""
    source = "\n\n".join(source_parts)
    rec = record_base("verilog", run, mode, model, session_id, context_cap)
    rec.update({
        "elapsed_seconds": elapsed,
        "usage": usage,
        "response_length": len(source),
        "source_response": source,
        "files_extracted": len(files),
        "file_names": list(files.keys()),
        "compile_fix_attempts": fix_attempts,
        "compile_fix_error": compile_fix_error,
        "compile_returncode": compile_result["returncode"] if compile_result else None,
        "compile_output": compile_result["output"][:500] if compile_result else None,
        "run_returncode": run_result["returncode"] if run_result else None,
        "run_output": testbench_output[:500] if run_result else None,
        "testbench_passed": "TEST PASSED" in testbench_output,
        "testbench_failed": "TEST FAILED" in testbench_output,
        "simulation_skipped": run_result is None or run_result["returncode"] is None,
        "simulation_status": ("not_attempted" if run_result is None or run_result["returncode"] is None else
                              "completed" if run_result["returncode"] == 0 else "failed"),
    })
    rec.update(compaction_info)
    return [rec]


def run_benchmark(args):
    """Run the full benchmark suite."""
    workloads = ["repeated", "tiers", "recovery", "verilog"] if args.workload == "all" else [args.workload]
    modes = [m.strip() for m in args.modes.split(",")]

    # Get context cap from health
    health_status, health = get_health(args.base_url, args.api_key)
    context_cap = health.get("context_tokens") if health else None
    model = args.model
    output_path = Path(args.output)
    if not model:
        status, models, _headers = http_request(
            args.base_url, "/models", "GET", api_key=args.api_key, timeout=30)
        if (status != 200 or not isinstance(models, dict) or
                not isinstance(models.get("data"), list) or not models["data"] or
                not isinstance(models["data"][0].get("id"), str)):
            rec = record_error("setup", 0, "setup", "unknown", "",
                               failure_message(status, models, "model discovery failed"))
            with output_path.open("w") as f:
                f.write(json.dumps(rec) + "\n")
            return
        model = models["data"][0]["id"]

    with output_path.open("w") as f:
        for mode in modes:
            for workload in workloads:
                for run in range(1, args.repeat + 1):
                    try:
                        if workload == "repeated":
                            results = run_repeated_workload(
                                args.base_url, model, args.api_key, run, mode,
                                args.context_session_prefix, args.timeout, context_cap)
                        elif workload == "tiers":
                            results = run_tiers_workload(
                                args.base_url, model, args.api_key, run, mode,
                                args.context_session_prefix, args.timeout, context_cap)
                        elif workload == "recovery":
                            results = run_recovery_workload(
                                args.base_url, model, args.api_key, run, mode,
                                args.context_session_prefix, args.timeout, context_cap)
                        elif workload == "verilog":
                            results = run_verilog_workload(
                                args.base_url, model, args.api_key, run, mode,
                                args.context_session_prefix, args.timeout, context_cap)
                        else:
                            results = [record_error(workload, run, mode, model, "",
                                                    f"unknown workload: {workload}", context_cap)]

                        for rec in results:
                            _health_status, current_health = get_health(args.base_url, args.api_key)
                            rec["scheduler"] = (current_health or {}).get("scheduler")
                            rec["vram"] = get_vram_usage()
                            f.write(json.dumps(rec) + "\n")
                            f.flush()
                    except Exception as e:
                        rec = record_error(workload, run, mode, model, "",
                                           f"unexpected: {e}", context_cap)
                        f.write(json.dumps(rec) + "\n")
                        f.flush()

    print(f"Results written to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Benchmark hierarchical context compression")
    parser.add_argument("--base-url", required=True, help="Server base URL (e.g. http://127.0.0.1:8767/v1)")
    parser.add_argument("--api-key", default=None, help="API key for authentication")
    parser.add_argument("--model", default=None, help="Model ID (default: the server's first model)")
    parser.add_argument("--workload", choices=["repeated", "tiers", "recovery", "verilog", "all"],
                        default="all", help="Workload to run")
    parser.add_argument("--repeat", type=int, default=1, help="Number of repetitions per workload/mode")
    parser.add_argument("--output", default="benchmark_results.jsonl", help="Output JSONL file")
    parser.add_argument("--modes", default="auto,deterministic",
                        help="Comma-separated compaction modes to test")
    parser.add_argument("--context-session-prefix", default="bench",
                        help="Prefix for session IDs")
    parser.add_argument("--timeout", type=int, default=900, help="Request timeout in seconds")
    args = parser.parse_args()
    if args.repeat < 1 or args.timeout < 1:
        parser.error("--repeat and --timeout must be positive integers")
    try:
        for mode in args.modes.split(","):
            mode_options(mode.strip())
    except ValueError as error:
        parser.error(str(error))

    run_benchmark(args)


if __name__ == "__main__":
    main()
