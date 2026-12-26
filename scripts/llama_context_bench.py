#!/usr/bin/env python3
"""
llama_context_bench.py — Reproducible long-context speed & retrieval benchmark
for MiniCPM5-15B-A2.5B (or similar GQA MoE models) on llama.cpp.

Pure Python standard library; cross-platform (Windows / Linux / macOS).

Revision (context-completion handoff):
  - GPU telemetry now records power.draw and clocks.sm in addition to temp/VRAM.
  - Each cold start writes its own metrics.jsonl (opened "w" on first sample) in a
    fresh, never-reused run directory.
  - Quality mode uses CLEAN independent queries: prefill the document once, save a
    KV slot checkpoint, then restore it before every single-turn question so no
    previous Q&A can leak into the next question (removes the multi-turn history
    confound of the earlier suite).
  - CLI accepts --kv-type and --cpu-expert-layers (E_gpu count) in addition to the
    original --kv-a/--kv-b and --cpu-moe-blocks-* range flags.
  - Defaults match the revised recommended config: f16 KV, -t 12 -tb 8 -b 512
    -ub 128 -cram 512, FlashAttention on, static expert offload via -ot.

Safety: single llama-server instance; hardware gates (GPU temp sustained/instant,
free VRAM, available RAM) abort cleanly; waits for GPU to cool to <=62 C per start.

Example:
  python scripts/llama_context_bench.py --self-test
  python scripts/llama_context_bench.py \
      --llama-server /path/to/llama-server \
      --model /path/to/MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
      --out-dir ./bench_out --mode all --kv-type f16 --cpu-expert-layers 13
"""
import argparse
import ctypes
from ctypes import wintypes
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
import http.client

SYSTEM_PROMPT = "你是严谨的长文档检索与分析助手。只依据用户给出的材料回答，不猜测、不补写材料里没有的验证码。"
CODES = [
    ("K1", "EMBER-2143"), ("K2", "COBALT-5821"), ("K3", "MAPLE-7364"), ("K4", "QUARTZ-4198"),
    ("K5", "CINDER-9052"), ("K6", "HARBOR-2675"), ("K7", "LUMEN-6483"), ("K8", "ZENITH-3916"),
]
POSITIONS = [0.02, 0.14, 0.27, 0.39, 0.52, 0.66, 0.81, 0.97]

FACT_SPECS = [
    (0.03, "【登记批次甲】本批登记项如下：P-01 对应密钥 VX-4102，P-02 对应密钥 VX-4103，P-03 对应密钥 VX-4127，P-04 对应密钥 VX-4106，P-05 对应密钥 VX-4119，P-06 对应密钥 VX-4155。"),
    (0.10, "【配置记录】网关 A 的并发配额最初设为 37。"),
    (0.16, "【库管档案】包裹 X 寄存于 驿站青。"),
    (0.22, "【人物档案】苏女士住在厦门，平日经营鲜花烘焙坊，她工作间的门禁密码是 8042。"),
    (0.28, "【配置变更】根据运维审批单，网关 A 的并发配额由 37 调整为 64。"),
    (0.36, "【库管档案】驿站青 的取件凭据保存在 服务站白。"),
    (0.44, "【登记批次乙】另一页登记项如下：P-11 对应密钥 VX-4161，P-12 对应密钥 VX-4163，P-13 对应密钥 VX-4178，P-14 对应密钥 VX-4196，P-15 对应密钥 VX-4182，P-16 对应密钥 VX-4191。"),
    (0.52, "【人物档案】老韩负责看守山谷果园里的备用水泵，水泵的启用编号是 6309。"),
    (0.58, "【库管档案】服务站白 的门禁密码由 值班室蓝 保管。"),
    (0.64, "【配置变更】晚间变更窗口中，网关 A 的并发配额再次由 64 调整为 89，同时网关 B 的并发配额设为 45。"),
    (0.74, "【人物档案】陈师傅常年驾驶内河驳船运送木材，他的船只登记编号是 远木-772。"),
    (0.83, "【配置变更】临时压测结束后，网关 A 的并发配额最终回调至 52（本次为最新生效值）。"),
]
QUESTIONS = [
    ("Q01_distractor_pair_a", "P-03 和 P-14 对应的密钥分别是什么？请写出这两个密钥。", ["VX-4127", "VX-4196"]),
    ("Q02_distractor_pair_b", "P-05 和 P-13 对应的密钥分别是什么？请写出这两个密钥。", ["VX-4119", "VX-4178"]),
    ("Q03_distractor_pair_c", "P-12 对应的密钥是什么？只写密钥。", ["VX-4163"]),
    ("Q04_distractor_pair_d", "P-02 对应的密钥是什么？只写密钥。", ["VX-4103"]),
    ("Q05_state_latest", "网关 A 的并发配额目前生效的是多少？注意有多次调整，只回复最终数字。", ["52"]),
    ("Q06_state_control", "网关 B 的并发配额是多少？只回复数字。", ["45"]),
    ("Q07_multihop_2", "要取走包裹 X，取件凭据保存在哪里？只写地点名称。", ["服务站白"]),
    ("Q08_multihop_3", "保管取件凭据的那个地点，它的门禁密码由哪个地点保管？只写地点名称。", ["值班室蓝"]),
    ("Q09_paraphrase_a", "有一位住在海滨城市、天天与鲜花甜饼打交道的女士，她工作间的门禁密码是多少？只写数字。", ["8042"]),
    ("Q10_paraphrase_b", "有一位靠在内河船上运送木头过活的船师傅，他的船号是什么？只写船号。", ["远木-772"]),
]
DOC_SUFFIX = "\n\n（资料阅读完毕。）"


# ---------------- Hardware monitoring (graceful degradation) ----------------

class MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def memory_snapshot():
    try:
        if platform.system() == "Windows":
            m = MemoryStatusEx()
            m.dwLength = ctypes.sizeof(MemoryStatusEx)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return {"avail_phys_mb": round(m.ullAvailPhys / 1048576.0, 1),
                    "avail_commit_mb": round(m.ullAvailPageFile / 1048576.0, 1)}
        if os.path.exists("/proc/meminfo"):
            kv = {}
            for ln in open("/proc/meminfo"):
                k, _, rest = ln.partition(":")
                kv[k] = int(rest.strip().split()[0]) / 1024.0
            return {"avail_phys_mb": round(kv.get("MemAvailable", kv.get("MemFree", 99999)), 1),
                    "avail_commit_mb": 99999.0}
    except Exception as exc:
        return {"memory_error": str(exc)}
    return {}


def _f(x):
    try:
        return float(x.strip())
    except Exception:
        return None


def gpu_snapshot():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {}
    out = subprocess.check_output(
        [exe, "--query-gpu=memory.used,memory.free,temperature.gpu,power.draw,clocks.sm",
         "--format=csv,noheader,nounits"],
        timeout=8, text=True, stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ).strip().splitlines()[0]
    v = [_f(x) for x in out.split(",")]
    while len(v) < 5:
        v.append(None)
    return {"vram_used_mb": v[0], "vram_free_mb": v[1], "gpu_temp_c": v[2],
            "gpu_power_w": v[3], "gpu_clock_mhz": v[4]}


def count_llama_processes():
    try:
        if platform.system() == "Windows":
            out = subprocess.check_output(
                ["tasklist", "/FI", "IMAGENAME eq llama-server.exe", "/FO", "CSV", "/NH"],
                timeout=10, stderr=subprocess.DEVNULL,
            ).decode("gbk", "ignore")
            return sum(1 for ln in out.splitlines() if "llama-server.exe" in ln.lower())
        out = subprocess.check_output(["ps", "-eo", "comm"], text=True, timeout=10)
        return sum(1 for ln in out.splitlines() if Path(ln.strip()).name.startswith("llama-server"))
    except Exception:
        return -1


def http_json(port, path, payload=None, timeout=30):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        conn.request("POST" if payload is not None else "GET", path, body=body, headers=headers)
        resp = conn.getresponse()
        text = resp.read().decode("utf-8", "replace")
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {text[:1000]}")
        return json.loads(text)
    finally:
        conn.close()


# ---------------- Prompt builders & scoring ----------------

def paragraph(idx):
    return (
        f"第{idx:05d}号资料单元：项目评审记录了推理服务在长文本处理中的工程约束。"
        f"评审第{idx % 23}小组比较了缓存布局、线程调度、批处理粒度和访存带宽对响应延迟的影响；"
        f"样本编号 {idx:05d} 对应的普通观测值为 {(idx * 37) % 997} 与 {(idx * 61) % 991}。"
        "本节属于一般背景资料，用于检验位置追踪能力，不指定任何项目代号，也不改变材料末尾的问题条件。\n"
    )


def build_needle_prompt(n):
    header = "以下是一份长项目资料汇编。材料中埋有八个位置锚点（K1 至 K8），每个锚点包含一个验证码和责任组名称。请仔细阅读全文，不要只看开头或结尾。\n\n"
    markers = {}
    for (label, code), pos in zip(CODES, POSITIONS):
        idx = min(n - 1, max(0, int(n * pos)))
        markers.setdefault(idx, []).append(f"【位置锚点 {label}】{label} 的验证码是 {code}。\n")
    parts = [paragraph(i) for i in range(n)]
    for idx, lines in markers.items():
        if parts:
            parts[idx] = "".join(lines) + parts[idx]
    footer = "\n\n任务：只依据以上材料，按 K1 到 K8 的顺序写出全部八个验证码。\n严格输出八行，每行格式为 K序号=验证码。"
    return header + "".join(parts) + footer


def assemble_quality_doc(n_paras):
    facts_by_slot = {}
    for frac, text in FACT_SPECS:
        idx = min(n_paras - 1, max(0, int(n_paras * frac)))
        facts_by_slot.setdefault(idx, []).append(text + "\n")
    header = "以下是一份综合资料汇编，混合了普通背景记录与若干具体档案条目。请通读全文，后续问题只依据这份资料回答。\n\n"
    parts = []
    for i in range(n_paras):
        if i in facts_by_slot:
            parts.extend(facts_by_slot[i])
        parts.append(paragraph(i))
    return header + "".join(parts) + "\n（资料汇编结束。）"


def score_needle(text):
    hits = sum(1 for _, c in CODES if c in text)
    pairs = sum(1 for l, c in CODES if re.search(rf"(?<![A-Za-z0-9]){l}\s*[=:：]\s*{re.escape(c)}", text))
    return {"needle_hits": hits, "pair_hits": pairs}


def score_question(qid, text, expects):
    ok = all(e in text for e in expects)
    if qid == "Q05_state_latest":
        if any(x in text for x in ("89", "64", "37")) and "52" not in text:
            ok = False
    return bool(ok)


def parse_range_list(spec):
    ids = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            ids.update(range(int(a), int(b) + 1))
        else:
            ids.add(int(part))
    return sorted(ids)


def expert_offload_arg(cpu_blocks):
    ids = "|".join(str(i) for i in cpu_blocks)
    return ["-ot", f"blk\\.({ids})\\.ffn_.*_exps=CPU"] if ids else []


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


# ---------------- Managed llama-server ----------------

class ManagedServer:
    def __init__(self, binary, model, run_dir, ctx, server_args, port, gates):
        self.binary = binary
        self.model = model
        self.run_dir = Path(run_dir)
        if self.run_dir.exists():
            raise RuntimeError(f"Run dir already exists (refuse to reuse): {self.run_dir}")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.ctx = int(ctx)
        self.server_args = list(server_args)
        self.port = int(port)
        self.gates = gates
        self.proc = None
        self.samples = []
        self.abort_reason = None
        self.ready_s = None
        self.cooldown_before_start_s = None
        self._stop_mon = threading.Event()
        self._mon = None
        self._metrics_written = False

    def _sample(self):
        row = {"t": round(time.time(), 3), "alive": bool(self.proc and self.proc.poll() is None)}
        row.update(memory_snapshot())
        try:
            row.update(gpu_snapshot())
        except Exception:
            pass
        self.samples.append(row)
        mode = "a" if self._metrics_written else "w"
        self._metrics_written = True
        with open(self.run_dir / "metrics.jsonl", mode, encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    def start(self):
        n = count_llama_processes()
        if n != 0:
            raise RuntimeError(f"Safety: expected 0 running llama-server processes, found {n}")
        t0 = time.time()
        if self.gates.get("max_gpu_temp_c"):
            while time.time() - t0 < 900:
                temp = gpu_snapshot().get("gpu_temp_c")
                if temp is None or temp <= 62:
                    break
                time.sleep(5)
        self.cooldown_before_start_s = round(time.time() - t0, 1)
        cmd = [
            self.binary, "-m", self.model, "--host", "127.0.0.1", "--port", str(self.port),
            "-c", str(self.ctx), "-np", "1", "--jinja", "-rea", "off", "--no-context-shift",
            "--metrics", "--slots", "--seed", "12345", "--temp", "0", "--top-k", "1",
            "--top-p", "1", "--min-p", "0", "--repeat-penalty", "1",
        ] + self.server_args
        (self.run_dir / "command.json").write_text(json.dumps(cmd, indent=2), encoding="utf-8")
        self._so = open(self.run_dir / "server.stdout.log", "ab")
        self._se = open(self.run_dir / "server.stderr.log", "ab")
        self.proc = subprocess.Popen(cmd, stdout=self._so, stderr=self._se,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self._mon = threading.Thread(target=self._monitor, daemon=True)
        self._mon.start()
        started = time.time()
        deadline = started + 300
        while time.time() < deadline:
            if self.abort_reason:
                self.stop()
                raise RuntimeError(f"Safety abort during startup: {self.abort_reason}")
            if self.proc.poll() is not None:
                self.stop()
                raise RuntimeError(f"llama-server exited with code {self.proc.returncode}")
            try:
                http_json(self.port, "/v1/models", timeout=2)
                self.ready_s = round(time.time() - started, 2)
                return self
            except Exception:
                time.sleep(0.5)
        self.stop()
        raise RuntimeError("Timed out waiting for llama-server readiness")

    def _monitor(self):
        hot = 0
        while not self._stop_mon.is_set():
            row = self._sample()
            g = self.gates
            temp = row.get("gpu_temp_c")
            hot = hot + 1 if (temp is not None and g.get("max_gpu_temp_c") and temp > g["max_gpu_temp_c"]) else 0
            reason = None
            if g.get("min_vram_free_mb") and row.get("vram_free_mb") is not None and row["vram_free_mb"] < g["min_vram_free_mb"]:
                reason = f"VRAM free {row['vram_free_mb']} < {g['min_vram_free_mb']} MiB"
            elif g.get("min_ram_mb") and row.get("avail_phys_mb") is not None and row["avail_phys_mb"] < g["min_ram_mb"]:
                reason = f"Avail RAM {row['avail_phys_mb']} < {g['min_ram_mb']} MiB"
            elif g.get("min_commit_mb") and row.get("avail_commit_mb") is not None and row["avail_commit_mb"] < g["min_commit_mb"]:
                reason = f"Avail commit {row['avail_commit_mb']} < {g['min_commit_mb']} MiB"
            elif temp is not None and g.get("instant_gpu_temp_c") and temp >= g["instant_gpu_temp_c"]:
                reason = f"GPU temp {temp} >= {g['instant_gpu_temp_c']} C instant"
            elif hot >= 3:
                reason = f"GPU sustained temp > {g['max_gpu_temp_c']} C for 3 samples"
            if reason:
                self.abort_reason = reason
                self.stop()
                break
            self._stop_mon.wait(0.8)

    def stop(self):
        self._stop_mon.set()
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=10)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
        for f in ("_so", "_se"):
            fh = getattr(self, f, None)
            if fh and not fh.closed:
                fh.close()
        if self._mon and threading.current_thread() is not self._mon:
            self._mon.join(timeout=3)

    def peak(self):
        def mn(k):
            vals = [r[k] for r in self.samples if r.get(k) is not None]
            return min(vals) if vals else None
        def mx(k):
            vals = [r[k] for r in self.samples if r.get(k) is not None]
            return max(vals) if vals else None
        def mean(k):
            vals = [r[k] for r in self.samples if r.get(k) is not None]
            return round(sum(vals) / len(vals), 2) if vals else None
        return {"min_vram_free_mb": mn("vram_free_mb"), "min_avail_phys_mb": mn("avail_phys_mb"),
                "min_avail_commit_mb": mn("avail_commit_mb"), "max_gpu_temp_c": mx("gpu_temp_c"),
                "max_gpu_power_w": mx("gpu_power_w"), "mean_gpu_power_w": mean("gpu_power_w"),
                "max_gpu_clock_mhz": mx("gpu_clock_mhz")}


def stream_chat(port, messages, max_tokens, ignore_eos=False, timeout=10800, abort_event=None, server_proc=None):
    payload = {
        "messages": messages, "stream": True, "max_tokens": max_tokens, "n_predict": max_tokens,
        "temperature": 0, "top_k": 1, "top_p": 1, "min_p": 0, "repeat_penalty": 1, "seed": 12345,
        "ignore_eos": ignore_eos, "cache_prompt": True, "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    t0 = time.perf_counter()
    content, finish, usage, timings, ttft = [], None, None, None, None
    status, error = "ok", ""
    try:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            status, error = "http_error", f"HTTP {resp.status}: {resp.read(4000).decode('utf-8', 'replace')}"
        else:
            while True:
                if abort_event is not None and abort_event.is_set():
                    status, error = "hardware_abort", "hardware safety abort"; break
                raw = resp.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", "replace").strip()
                if line.startswith("data:"):
                    line = line[5:].strip()
                if not line or line == "[DONE]":
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue
                choice = (chunk.get("choices") or [{}])[0]
                delta = choice.get("delta") or {}
                c = delta.get("content") or ""
                if c and ttft is None:
                    ttft = time.perf_counter() - t0
                if c:
                    content.append(c)
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
                if chunk.get("usage"):
                    usage = chunk["usage"]
                if chunk.get("timings"):
                    timings = chunk["timings"]
        if server_proc is not None and server_proc.poll() is not None and status == "ok":
            status, error = "process_exited", f"llama-server exited {server_proc.returncode}"
    except Exception as exc:
        status = "hardware_abort" if (abort_event is not None and abort_event.is_set()) else "exception"
        error = str(exc)
    finally:
        conn.close()
    g = lambda k, d=None: timings.get(k, d) if isinstance(timings, dict) else d
    return {
        "status": status, "error": error, "finish_reason": finish,
        "ttft_s": round(ttft, 3) if ttft is not None else None,
        "prompt_n": (usage or {}).get("prompt_tokens") or g("prompt_n"),
        "predicted_n": (usage or {}).get("completion_tokens") or g("predicted_n"),
        "prompt_ms": g("prompt_ms"), "prompt_per_second": g("prompt_per_second"),
        "predicted_ms": g("predicted_ms"), "predicted_per_second": g("predicted_per_second"),
        "content": "".join(content),
    }


def measure_count(port, text):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}]
    data = http_json(port, "/apply-template", {"messages": msgs, "chat_template_kwargs": {"enable_thinking": False}}, timeout=180)
    tok = http_json(port, "/tokenize", {"content": data["prompt"]}, timeout=180)
    return len(tok.get("tokens", [])), text


def calibrate(port, builder, target):
    # Fast linear calibration (<=4 full tokenizations).
    n0 = max(30, min(400, target // 150)); ns = max(10, n0 // 20)
    c0, _ = measure_count(port, builder(n0))
    cs, _ = measure_count(port, builder(ns))
    slope = max(1.0, (c0 - cs) / max(1, n0 - ns))
    n = max(ns, int(round(ns + (target - cs) / slope)))
    best = None
    for _ in range(2):
        cnt, text = measure_count(port, builder(n))
        if cnt <= target and (best is None or cnt > best[1]):
            best = (text, cnt)
        if best is not None and target - best[1] < 0.03 * target:
            break
        n = max(ns, int(round(n + (target - cnt) / slope))) if cnt <= target else max(ns, n - max(1, int(round((cnt - target) / slope))) - 1)
    if best is None:
        text, cnt = builder(max(ns, n // 2)), None
        cnt, text = measure_count(port, text)
        best = (text, cnt)
    return best


def run_speed(args, gates, common_args, session):
    out = Path(args.out_dir) / session / "speed_ab"
    out.mkdir(parents=True, exist_ok=True)
    results = []
    cached_text = None
    order = []
    for i in range(args.repeats):
        order.extend([args.kv_a, args.kv_b])
    for i, kv in enumerate(order):
        tag = f"run{i+1:02d}_{kv}"
        sargs = list(common_args) + ["-ctk", kv, "-ctv", kv]
        srv = ManagedServer(args.llama_server, args.model, out / tag, args.ctx, sargs, args.port, gates).start()
        item = {"tag": tag, "kv": kv, "args": sargs, "ready_s": srv.ready_s,
                "cooldown_before_start_s": srv.cooldown_before_start_s}
        try:
            if cached_text is None:
                cached_text, cnt = calibrate(args.port, build_needle_prompt, args.speed_target)
                item["calibrated_prompt_tokens"] = cnt
                (out / "shared_prompt.json").write_text(json.dumps({"est_tokens": cnt, "text": cached_text}, ensure_ascii=False), encoding="utf-8")
            msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": cached_text}]
            rm = stream_chat(args.port, msgs, 256, abort_event=srv.abort_event, server_proc=srv.proc)
            item["prefill_tps"] = rm["prompt_per_second"]; item["ttft_s"] = rm["ttft_s"]
            item["prompt_n"] = rm["prompt_n"]; item["needle"] = score_needle(rm["content"])
            decs = []
            for q in ("请详细总结这份材料中各小组评审关注的工程约束，写一段约二百字的综述。",
                      "请用连贯的语言谈谈你对这批项目资料的看法，写约二百字，不要分点。"):
                if srv.abort_reason:
                    break
                rq = stream_chat(args.port, msgs + [{"role": "assistant", "content": rm["content"]}, {"role": "user", "content": q}],
                                 256, ignore_eos=True, abort_event=srv.abort_event, server_proc=srv.proc)
                if rq["predicted_per_second"]:
                    decs.append(rq["predicted_per_second"])
            item["steady_decode_tps"] = statistics.median(decs) if decs else None
        finally:
            item["peak"] = srv.peak(); item["abort_reason"] = srv.abort_reason
            srv.stop()
        (out / f"{tag}.json").write_text(json.dumps(item, ensure_ascii=False, indent=2), encoding="utf-8")
        results.append(item)
        print(f"[speed] {tag} decode={item.get('steady_decode_tps')} t/s prefill={item.get('prefill_tps')} t/s abort={item['abort_reason']}", flush=True)
        time.sleep(3)
    return results


def run_quality(args, gates, common_args, session):
    out = Path(args.out_dir) / session / "quality"
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for tag, ctx, target in [("ctrl_8k", args.ctx, 7000), ("win_long", args.ctx, args.quality_target)]:
        slots = out / tag / "slots"
        sargs = list(common_args) + ["-ctk", args.kv_b, "-ctv", args.kv_b, "--slot-save-path", str(slots)]
        srv = ManagedServer(args.llama_server, args.model, out / tag, ctx, sargs, args.port, gates)
        slots.mkdir(parents=True, exist_ok=True)
        srv.start()
        rec = {"tag": tag, "ctx": ctx, "target": target, "kv": args.kv_b, "questions": []}
        try:
            builder = lambda n: assemble_quality_doc(n) + DOC_SUFFIX
            text, cnt = calibrate(args.port, builder, target)
            doc = text[:-len(DOC_SUFFIX)] if text.endswith(DOC_SUFFIX) else text
            rec["target_doc_tokens_measured"] = cnt
            prefill_msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}]
            rp = stream_chat(args.port, prefill_msgs, 1, abort_event=srv.abort_event, server_proc=srv.proc)
            rec["prefill"] = {"prompt_n": rp["prompt_n"], "prompt_ms": rp["prompt_ms"], "prefill_tps": rp["prompt_per_second"]}
            if rp["status"] == "ok" and not srv.abort_reason:
                http_json(args.port, "/slots/0?action=save", {"filename": "clean_doc.bin"}, timeout=120)
                for qid, q, exp in QUESTIONS:
                    if srv.abort_reason:
                        break
                    http_json(args.port, "/slots/0?action=restore", {"filename": "clean_doc.bin"}, timeout=120)
                    qmsgs = [{"role": "system", "content": SYSTEM_PROMPT},
                             {"role": "user", "content": doc + DOC_SUFFIX + "\n\n问题：" + q + "（请简短直接回答，不要解释）"}]
                    rq = stream_chat(args.port, qmsgs, 64, abort_event=srv.abort_event, server_proc=srv.proc)
                    ok = score_question(qid, rq["content"], exp)
                    rec["questions"].append({"qid": qid, "ok": ok, "answer": rq["content"], "expected": exp,
                                             "prompt_n": rq["prompt_n"], "ttft_s": rq["ttft_s"],
                                             "decode_tps": rq["predicted_per_second"]})
            rec["passed"] = sum(1 for x in rec["questions"] if x["ok"])
            rec["total"] = len(rec["questions"])
            rec["wilson95"] = wilson_ci(rec["passed"], rec["total"])
        finally:
            rec["peak"] = srv.peak(); rec["abort_reason"] = srv.abort_reason
            srv.stop()
        (out / f"{tag}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        results.append(rec)
        print(f"[quality] {tag} passed {rec['passed']}/{rec['total']} abort={rec['abort_reason']}", flush=True)
        time.sleep(3)
    return results


def self_test():
    doc = assemble_quality_doc(400)
    for a in ("VX-4127", "VX-4196", "值班室蓝", "8042", "远木-772"):
        assert doc.count(a) == 1, f"{a} count={doc.count(a)}"
    good = ["VX-4127 和 VX-4196", "VX-4119 和 VX-4178", "VX-4163", "VX-4103", "52", "45", "服务站白", "值班室蓝", "8042", "远木-772"]
    assert all(score_question(q[0], a, q[2]) for q, a in zip(QUESTIONS, good)), "self test failed on good answers"
    bad = ["VX-4102 和 VX-4161", "VX-4106 和 VX-4163", "VX-4161", "VX-4102", "89", "52", "驿站青", "服务站白", "6309", "8042"]
    assert sum(score_question(q[0], a, q[2]) for q, a in zip(QUESTIONS, bad)) <= 1, "self test failed on distractor answers"
    assert wilson_ci(10, 10)[1] <= 1.0
    print("SELF_TEST_OK")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--llama-server", default=shutil.which("llama-server") or shutil.which("llama-server.exe"))
    p.add_argument("--model")
    p.add_argument("--out-dir", default="./bench_out")
    p.add_argument("--port", type=int, default=9961)
    p.add_argument("--mode", choices=["all", "speed", "quality"], default="all")
    p.add_argument("--kv-a", default="q4_0")
    p.add_argument("--kv-b", default="f16")
    p.add_argument("--kv-type", default=None, help="Alias: sets the recommended KV type (overrides --kv-b)")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--ctx", type=int, default=65536)
    p.add_argument("--speed-target", type=int, default=48000)
    p.add_argument("--quality-target", type=int, default=60000)
    p.add_argument("--cpu-moe-blocks-speed", default="14-27")
    p.add_argument("--cpu-moe-blocks-quality", default="11-27")
    p.add_argument("--cpu-expert-layers", type=int, default=None,
                   help="Alias: E_gpu = N expert layers on GPU -> CPU expert blocks N+1..27 (overrides both range flags)")
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--threads-batch", type=int, default=8)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--ubatch", type=int, default=128)
    p.add_argument("--cache-ram", type=int, default=512)
    p.add_argument("--min-vram-free-mb", type=float, default=250)
    p.add_argument("--min-ram-mb", type=float, default=300)
    p.add_argument("--min-commit-mb", type=float, default=2048)
    p.add_argument("--max-gpu-temp-c", type=float, default=86)
    p.add_argument("--instant-gpu-temp-c", type=float, default=93)
    args = p.parse_args()
    if args.self_test:
        self_test(); return
    if not args.llama_server or not args.model:
        p.error("--llama-server and --model are required (or use --self-test)")
    if args.kv_type:
        args.kv_b = args.kv_type
    if args.cpu_expert_layers is not None:
        rng = f"{args.cpu_expert_layers + 1}-27"
        args.cpu_moe_blocks_speed = rng
        args.cpu_moe_blocks_quality = rng
    args.llama_server = str(Path(args.llama_server).resolve())
    args.model = str(Path(args.model).resolve())
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    session = time.strftime("%Y%m%d_%H%M%S")
    gates = {"min_vram_free_mb": args.min_vram_free_mb, "min_ram_mb": args.min_ram_mb,
             "min_commit_mb": args.min_commit_mb, "max_gpu_temp_c": args.max_gpu_temp_c,
             "instant_gpu_temp_c": args.instant_gpu_temp_c}
    summary = {"environment": {"platform": platform.platform(), "llama_server": args.llama_server,
                               "model": Path(args.model).name}, "gates": gates, "session": session}
    batch = ["-t", str(args.threads), "-tb", str(args.threads_batch), "-b", str(args.batch),
             "-ub", str(args.ubatch), "-cram", str(args.cache_ram)]
    if args.mode in ("all", "speed"):
        common = ["-ngl", "99", "-fa", "on"] + expert_offload_arg(parse_range_list(args.cpu_moe_blocks_speed)) + batch
        summary["speed"] = run_speed(args, gates, common, session)
    if args.mode in ("all", "quality"):
        common = ["-ngl", "99", "-fa", "on"] + expert_offload_arg(parse_range_list(args.cpu_moe_blocks_quality)) + batch
        summary["quality"] = run_quality(args, gates, common, session)
    (Path(args.out_dir) / session / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("BENCH_DONE", Path(args.out_dir).resolve() / session / "summary.json")


if __name__ == "__main__":
    main()
