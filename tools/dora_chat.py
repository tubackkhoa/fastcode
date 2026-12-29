"""Chat page for Dora, the kapitsa fork tuned for the M1.

    python dora_chat.py               # Qwen3.5-4B with the draft model (KFlash), fastest
    python dora_chat.py --model qwen4 # Qwen4-35B-A3B: stronger, slower, about 24 GB of RAM
    python dora_chat.py --model qwen4 --experts 50  # half its experts in RAM, the rest read
                                      # from the SSD as needed: about 15 GB, slower
                                      # (--fast-experts: faster, slightly different replies)
    python dora_chat.py --mode mtp    # the model's own multi-token prediction head
    python dora_chat.py --mode plain  # one token at a time
    python dora_chat.py --no-memory   # without long-term memory

Then open http://127.0.0.1:8091. The page shows the decode speed, the memory Dora
uses, and the architecture of the loaded model. Dora's OpenAI-compatible address
is printed at startup. DORA_BIN overrides the path of the dora binary.

Long-term memory is Hindsight (github.com/hindsightai/hindsight), installed in
~/dora-memory with its own Postgres. Everything stays on this Mac. To set it up:

    uv venv --python 3.12 ~/dora-memory/venv
    uv pip install --python ~/dora-memory/venv/bin/python hindsight-api==1.4.1
"""

import argparse
import collections
import ctypes
import http.client
import json
import math
import os
import re
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# The binary built in this repository when the script sits in its tools/ folder
BUILT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "dora")
DORA = os.environ.get("DORA_BIN") or (
    BUILT if os.path.exists(BUILT) else os.path.expanduser("~/Projects/dora/build/dora")
)

MODES = {
    "draft": [],
    "mtp": ["--dflash", "none"],
    "plain": ["--dflash", "none", "--spec", "0"],
}
MODE_NAMES = {
    "draft": "KFlash (draft model)",
    "mtp": "MTP (built-in head)",
    "plain": "None, one token at a time",
}

# Short names for --model that need more than Dora's own. Qwen4-35B-A3B drafts with its
# built-in head. The first folder found is used: tools/qwen4_mtp_update.py makes the
# faster one, with Qwen's newer head, from the second
DORA_HOME = (
    os.environ.get("DORA_HOME") or os.environ.get("KAPITSA_HOME") or "~/.cache/dora"
)
QWEN4 = {
    "name": "Qwen4-35B-A3B",
    "folders": ["qwen4-35b-a3b-4bit-mtp1207", "nace-ai--Qwen4-35B-A3B-MLX-4bit"],
    "repo": "nace-ai/Qwen4-35B-A3B-MLX-4bit",
    "memory": int(21.5 * 2**30),  # Measured with the default context
    # 40 layers x 256 routed experts of 1,769,472 bytes: what --experts keeps a share of
    "experts": 40 * 256 * 1769472,
    # With a share: one layer's experts as scratch for reading prompts, and its buffers
    "streaming": int(0.9e9),
}

SYSTEM_PROMPT = (
    "You are DORA, a warm, playful and curious companion. "
    "Answer in the language of the user's latest message."
)

CHOOSE_FACTS = """
You choose background facts for an assistant. You get numbered facts about the user and the user's new message. Reply with the numbers of the facts the assistant needs to answer that message well, separated by commas, or with 0 if it needs none.

A fact is needed when the user asks about it, or when ignoring it would make the answer wrong or unsuitable: an allergy whenever food, cooking or eating out is involved, tastes when something is recommended, the home town when places nearby are discussed. General knowledge, maths, coding, writing tasks, greetings and thanks need 0.
""".strip()


# ---------------------------------------------------------------- memory


class RUsage(ctypes.Structure):
    """struct rusage_info_v0 from <sys/resource.h>"""

    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64)
        for name in (
            "user_time",
            "system_time",
            "idle_wakeups",
            "interrupt_wakeups",
            "pageins",
            "wired",
            "resident",
            "footprint",
            "start",
            "exit",
        )
    ]


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


libproc = ctypes.CDLL("/usr/lib/libproc.dylib")


def process_memory(pid):
    """Bytes used by a process, GPU buffers included: Activity Monitor's figure."""
    usage = RUsage()
    if libproc.proc_pid_rusage(pid, 0, ctypes.byref(usage)):
        return None
    return usage.footprint


def sysctl(name):
    return subprocess.check_output(["sysctl", "-n", name], text=True).strip()


def mac_memory():
    """(used, swapped_in) in bytes. Used is app + wired + compressed memory, as Activity
    Monitor's "Memory Used"; swapped_in is what was read back from swap since startup."""
    text = subprocess.check_output(["vm_stat"], text=True)
    page = int(re.search(r"page size of (\d+)", text)[1])
    pages = {k: int(v) for k, v in re.findall(r'^"?([^:"]+)"?:\s+(\d+)', text, re.M)}
    used = (
        pages["Anonymous pages"]
        - pages["Pages purgeable"]
        + pages["Pages wired down"]
        + pages["Pages occupied by compressor"]
    )
    return page * used, page * pages["Swapins"]


def memory_pressure():
    """Whether macOS reports memory pressure (yellow or red in Activity Monitor)."""
    return int(sysctl("kern.memorystatus_vm_pressure_level")) > 1


def low_memory_warning(name, needed):
    """What to print before loading a model of `needed` bytes, or None if it fits."""
    available = max(0, int(sysctl("hw.memsize")) - mac_memory()[0])
    if available < needed:
        reason = f"{available / 2**30:.0f} GB is available"
    elif memory_pressure():
        reason = "macOS reports memory pressure"
    else:
        return None
    return (
        f"Low memory: {name} takes about {needed / 2**30:.0f} GB and {reason}.\n"
        "Replies may stall while macOS swaps. Quit large apps, such as virtual machines and\n"
        "browsers, or press Ctrl+C and run the smaller default model."
    )


# ---------------------------------------------------------------- model


def find_qwen4():
    """The folder of a downloaded Qwen4-35B-A3B."""
    models = os.path.join(os.path.expanduser(DORA_HOME), "models")
    for name in QWEN4["folders"]:
        if os.path.exists(os.path.join(models, name, "config.json")):
            return os.path.join(models, name)
    sys.exit(
        "Qwen4-35B-A3B is not downloaded (35 GB). Get it with:\n"
        f"  {os.path.normpath(DORA)} pull {QWEN4['repo']}"
    )


def count_parameters(path, quant):
    """Parameters of the language model, read from the safetensors header."""
    with open(path, "rb") as file:
        header = json.loads(file.read(struct.unpack("<Q", file.read(8))[0]))
    total = 0
    for name, tensor in header.items():
        # Scales and biases belong to the quantization, not to the model
        if name == "__metadata__" or "vis" in name:
            continue
        if name.endswith((".scales", ".biases")):
            continue
        # Quantized weights are packed into 32-bit words. A layer may have its own format
        module = quant.get(name.removesuffix(".weight"))
        bits = (module if isinstance(module, dict) else quant).get("bits") or 4
        per_item = 32 // bits if tensor["dtype"] == "U32" else 1
        total += math.prod(tensor["shape"]) * per_item
    return total


def describe_model(folder):
    """What the page shows about the architecture, from the model's own files."""
    with open(os.path.join(folder, "config.json")) as file:
        config = json.load(file)
    text = config.get("text_config", config)
    quant = config.get("quantization") or {}
    info = {
        "class": config["architectures"][0],
        "layers": text.get("layer_types") or [],
        "hidden": text["hidden_size"],
        "ffn": text.get("intermediate_size") or text.get("moe_intermediate_size"),
        "experts": text.get("num_experts"),
        "active_experts": text.get("num_experts_per_tok"),
        "heads": text["num_attention_heads"],
        "kv_heads": text.get("num_key_value_heads"),
        "vocab": text["vocab_size"],
        "max_context": text.get("max_position_embeddings"),
        "vision": "vision_config" in config,
        "bits": quant.get("bits"),
        "group": quant.get("group_size"),
    }
    formats = [quant, *(q for q in quant.values() if isinstance(q, dict))]
    if info["experts"]:  # The experts often have fewer bits than the rest
        info["expert_bits"] = min((q["bits"] for q in formats if q.get("bits")), default=None)
    # One file, or numbered parts
    weights = [f for f in os.listdir(folder) if re.fullmatch(r"model(-\d+-of-\d+)?\.safetensors", f)]
    if weights:
        info["parameters"] = sum(
            count_parameters(os.path.join(folder, name), quant) for name in weights
        )
    return info


# ---------------------------------------------------------------- engine


class Dora:
    """Runs `dora serve` as a child process on a private port."""

    def __init__(self, model, mode, context, slots, name=None, experts=None, port=None):
        self.mode, self.context, self.name = mode, context, name
        self.model, self.slots, self.experts = model, slots, experts
        self.swap = time.monotonic(), mac_memory()[1]
        self.port = port or free_port()
        env = dict(
            os.environ,
            KAPITSA_NO_AUTO_UPDATE="1",
            KAPITSA_NO_PROMPT="1",
            # Dora exits with this script, even if the script is killed
            KAPITSA_PARENT_PID=str(os.getpid()),
        )
        if experts is not None:
            # The size of the expert store in GB. The GPU is kept clocked up across the
            # store's waits, which measured 16% faster on an M1 Pro at half the experts
            env["NI_EXPERT_STORE"] = f"{experts / 1e9:.3f}"
            env.setdefault("NI_GPU_HEAT", "1")
        self.process = subprocess.Popen(
            [DORA, "serve", "--model", model, "--private", "--local"]
            + ["--port", str(self.port), "--slots", str(slots)]
            + ["--context", str(context), "--disk-cache", "0"]
            + MODES[mode],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        self.log = collections.deque(maxlen=400)
        threading.Thread(target=self._read_log, daemon=True).start()

    def _read_log(self):
        # The pipe must be emptied all the time, or Dora would block on it
        for line in self.process.stdout:
            self.log.append(line.rstrip())

    def connect(self, timeout=None):
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)

    def _get(self, path):
        connection = self.connect(timeout=5)
        try:
            connection.request("GET", path)
            return json.load(connection.getresponse())
        finally:
            connection.close()

    def restarted(self, experts):
        """The same model on the same port with another share of its experts in RAM.
        This one must be stopped first."""
        return Dora(
            self.model, self.mode, self.context, self.slots, self.name, experts, self.port
        )

    def wait_until_ready(self, fatal=True):
        while True:
            if self.process.poll() is not None:
                time.sleep(0.2)  # Let the last lines arrive
                lines = [*self.log][-15:] + ["Dora stopped while starting."]
                if fatal:
                    sys.exit("\n".join(lines))
                raise RuntimeError(" ".join(lines[-3:]))
            try:
                models = self._get("/v1/models")["data"]
                break
            except (OSError, ValueError, http.client.HTTPException):
                time.sleep(0.2)
        active = next(m for m in models if m.get("active"))
        self.model_id = active["id"]
        self.info = self._describe(active)
        # The first request is slower, so it is not left to the user
        warmup = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Hi"},
        ]
        for _ in self.chat(warmup, 0, 16):
            pass

    def _describe(self, active):
        log = "\n".join(self.log)
        info = {
            "name": self.name or active["display_name"],
            "quant": active.get("quant"),
            "context": active.get("context_length") or self.context,
            "mode": MODE_NAMES[self.mode],
            "engine": subprocess.check_output([DORA, "--version"], text=True).strip(),
            "chip": sysctl("machdep.cpu.brand_string"),
            "memory_total": int(sysctl("hw.memsize")),
        }
        if self.name == QWEN4["name"]:
            # The page offers the share of experts kept in RAM; None is all, as loaded
            # without the expert store
            info["experts_choice"] = True
            info["experts"] = self.experts and round(100 * self.experts / QWEN4["experts"])
        if gpu := re.search(r"GPU: .*?, (\d+) cores", log):
            info["gpu_cores"] = int(gpu[1])
        if drafter := re.search(r"(DFlash\d*) drafter .*?: (\d+) layers.*?([\d.]+ GB)", log):
            info["drafter"] = f"{drafter[1]}, {drafter[2]} layers, {drafter[3]}"
        if loaded := re.search(
            r"loaded (/.+?): (?:[^,\n]+, )?\d+ layers.*?([\d.]+ GB) (?:of weights|mapped)", log
        ):
            info["weights"] = loaded[2]
            try:
                info["architecture"] = describe_model(loaded[1])
            except (OSError, KeyError, ValueError) as error:
                print(f"No architecture details: {error!r}")
        return info

    def status(self):
        used, swapped_in = mac_memory()
        now, (before, last) = time.monotonic(), self.swap
        self.swap = now, swapped_in
        # Under pressure macOS swaps an idle model out. Reading it back can outlast the
        # pressure, so more than 50 MB/s from swap counts too
        swapping = swapped_in - last > 50e6 * max(now - before, 0.5)
        return {
            "running": self.process.poll() is None,
            "dora": process_memory(self.process.pid),
            "used": used,
            "low_memory": memory_pressure() or swapping,
        }

    def chat(self, messages, temperature, max_tokens):
        """Yields {"text"}, {"stats"} and finally {"finish"} for one reply."""
        body = {
            "model": self.model_id,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            # Recommended by Qwen; temperature 0 ignores them
            "top_p": 0.8,
            "top_k": 20,
            "prompt_cache_key": "chat",
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        }
        # Asks Dora to report its token count once a second while it writes
        headers = {
            "Content-Type": "application/json",
            "X-Kapitsa-Bench-Telemetry": "1",
        }
        connection = self.connect()
        start = time.perf_counter()
        first = last = finish = None

        def stats(tokens, cycles, at):
            # The first token comes from reading the prompt, so it is left out,
            # as in kap_test.py, mlx_lm_test.py and ollama_test.py
            seconds = at - first
            return {
                "tokens": tokens,
                "tps": (tokens - 1) / seconds if tokens > 1 and seconds > 0 else None,
                "ttft_ms": (first - start) * 1000,
                "per_cycle": tokens / cycles if cycles else None,
            }

        try:
            connection.request("POST", "/v1/chat/completions", json.dumps(body), headers)
            response = connection.getresponse()
            if response.status != 200:
                raise RuntimeError(error_text(response.read()))
            for line in response:
                if not line.startswith(b"data: {"):
                    continue
                event, now = json.loads(line[6:]), time.perf_counter()
                if "error" in event:
                    raise RuntimeError(error_text(line[6:]))
                if live := event.get("kapitsa_progress"):
                    if first and not live["final"]:
                        yield {
                            "stats": stats(live["completion_tokens"], live["cycles"], now)
                        }
                    continue
                for choice in event.get("choices", []):
                    if text := choice["delta"].get("content"):
                        first, last = first or now, now
                        yield {"text": text}
                    finish = choice.get("finish_reason") or finish
                if (usage := event.get("usage")) and first:
                    details = usage.get("kapitsa") or {}
                    cycles = (details.get("kflash") or {}).get("cycles")
                    final = stats(usage["completion_tokens"], cycles, last)
                    final["prompt_tokens"] = usage["prompt_tokens"]
                    final["cached_tokens"] = (
                        usage.get("prompt_tokens_details") or {}
                    ).get("cached_tokens", 0)
                    final["prefill_ms"] = details.get("prefill_ms")
                    yield {"stats": final}
            if not finish:
                raise RuntimeError("Dora closed the connection.")
            yield {"finish": finish}
        finally:
            connection.close()  # Also stops Dora if the reply is unfinished

    def choose_facts(self, messages, facts):
        """The facts that matter for the newest message, picked by the model itself.

        Without this step it drags unrelated facts into most answers. Scores from
        embeddings or a reranker did not separate the useful facts from the others.
        """
        if not facts:
            return []
        numbered = "\n".join(f"{i}. {fact}" for i, fact in enumerate(facts, 1))
        question = f"Facts:\n{numbered}\n\n"
        if len(messages) > 3:
            # Follow-ups such as "and for dessert?" need the message before
            question += f"Previous message: {messages[-3]['content'][-300:]}\n"
        question += f"Message: {messages[-1]['content'][-1500:]}"
        body = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": CHOOSE_FACTS},
                {"role": "user", "content": question},
            ],
            "max_tokens": 24,
            "temperature": 0,
            "prompt_cache_key": "facts",
            "chat_template_kwargs": {"enable_thinking": False},
        }
        connection = self.connect(timeout=15)
        try:
            headers = {"Content-Type": "application/json"}
            connection.request("POST", "/v1/chat/completions", json.dumps(body), headers)
            response = connection.getresponse()
            if response.status != 200:
                raise ValueError(error_text(response.read()))
            reply = json.load(response)["choices"][0]["message"]["content"]
        finally:
            connection.close()
        chosen = {int(number) for number in re.findall(r"\d+", reply)}
        return [fact for i, fact in enumerate(facts, 1) if i in chosen]

    def stop(self):
        self.process.terminate()
        try:
            self.process.wait(10)
        except subprocess.TimeoutExpired:
            self.process.kill()


class Turns:
    """Lets Hindsight use Dora only while nobody is chatting.

    Hindsight sends its requests here instead of to Dora. A chat message stops the
    one in progress, which is sent again later, so memory work does not slow a reply.
    """

    IDLE_SECONDS = 2

    def __init__(self, dora):
        self.dora = dora
        self.changed = threading.Condition()
        self.chats, self.last_chat, self.background = 0, 0.0, None

    def __enter__(self):
        with self.changed:
            self.chats += 1
            if self.background:
                # Dora drops a request whose client has gone
                self.background.shutdown(socket.SHUT_RDWR)

    def __exit__(self, *_):
        with self.changed:
            self.chats -= 1
            self.last_chat = time.monotonic()
            self.changed.notify_all()

    def _idle_for(self):
        return 0 if self.chats else time.monotonic() - self.last_chat

    def forward(self, body):
        """One request from Hindsight at a time; returns Dora's status and reply."""
        body = json.dumps({**json.loads(body), "prompt_cache_key": "hindsight"})
        while True:
            connection = self.dora.connect(timeout=600)
            with self.changed:
                while self.background or self._idle_for() < self.IDLE_SECONDS:
                    self.changed.wait(0.5)
                connection.connect()
                self.background = connection.sock
            try:
                connection.request(
                    "POST",
                    "/v1/chat/completions",
                    body,
                    {"Content-Type": "application/json"},
                )
                response = connection.getresponse()
                return response.status, response.read()
            except (OSError, http.client.HTTPException):
                with self.changed:
                    interrupted = self.chats or self._idle_for() < self.IDLE_SECONDS
                if not interrupted:
                    raise
            finally:
                with self.changed:
                    self.background = None
                    self.changed.notify_all()
                connection.close()


# ---------------------------------------------------------------- long-term memory

MEMORY_FOLDER = os.path.expanduser("~/dora-memory")
MEMORY_DATABASE = os.environ.get("DORA_MEMORY_DB") or (
    f"pg0://dora-chat?data_dir={MEMORY_FOLDER}/data"
)
MEMORY_PYTHON = os.path.join(MEMORY_FOLDER, "venv", "bin", "python")

# How facts are extracted. Hindsight's own rules merge related details and skip
# small ones, which made it forget most of a sentence like the first example.
MEMORY_RULES = """
Extract what the user reveals about their own life: name, home, family, friends, pets, work, studies, health, tastes, plans, and how they want to be answered.

Go through the message detail by detail. Write one short, separate fact for EACH detail and never merge two details. Small details matter as much as big ones: a pet's name or a favourite drink is a fact.

Return an empty list when the user only greets, thanks, or asks a question or gives a task that reveals nothing about their life. Asking about a topic is not a fact about the user, and neither is what they asked for.

Example: "I'm Ana, I live in Oslo with my dog Rex and I love tea" gives 4 facts:
1. what="User's name is Ana"
2. what="User lives in Oslo"
3. what="User has a dog named Rex"
4. what="User loves tea"
Example: "How do magnets work?" gives no facts.
""".strip()

# Runs the server, and stops it (with its Postgres) if this script disappears
MEMORY_SERVER = """
import os, signal, sys, threading, time
def watch(parent):
    while os.getppid() == parent:
        time.sleep(1)
    os.kill(os.getpid(), signal.SIGTERM)
threading.Thread(target=watch, args=(os.getppid(),), daemon=True).start()
sys.argv = ["hindsight-api"]
from hindsight_api.main import main
main()
"""


class Memory:
    """Runs a Hindsight server that remembers what the user says between chats."""

    def __init__(self, dora, llm_url):
        self.ready = False
        self.saving = 0  # Messages not yet handed to Hindsight
        self.port = free_port()
        self.bank = f"http://127.0.0.1:{self.port}/v1/default/banks/dora-chat"
        env = dict(
            os.environ,
            HINDSIGHT_API_HOST="127.0.0.1",
            HINDSIGHT_API_PORT=str(self.port),
            HINDSIGHT_API_DATABASE_URL=MEMORY_DATABASE,
            HINDSIGHT_API_LLM_PROVIDER="openai",
            HINDSIGHT_API_LLM_BASE_URL=llm_url,
            HINDSIGHT_API_LLM_API_KEY="local",
            HINDSIGHT_API_LLM_MODEL=dora.model_id,
            HINDSIGHT_API_LLM_EXTRA_BODY=json.dumps(
                {"chat_template_kwargs": {"enable_thinking": False}}
            ),
            # Dora then guarantees valid JSON, which a small model needs
            HINDSIGHT_API_LLM_STRICT_SCHEMA="true",
            HINDSIGHT_API_LLM_MAX_CONCURRENT="1",
            # Includes the time a request waits for a pause in the chat
            HINDSIGHT_API_LLM_TIMEOUT="3600",
            HINDSIGHT_API_SKIP_LLM_VERIFICATION="true",
            # Unfinished work goes back to the queue and continues at the next start
            HINDSIGHT_API_WORKER_SHUTDOWN_DRAIN_SECONDS="1",
            HINDSIGHT_API_RETAIN_EXTRACTION_MODE="custom",
            HINDSIGHT_API_RETAIN_CUSTOM_INSTRUCTIONS=MEMORY_RULES,
            HINDSIGHT_API_RETAIN_CHUNK_SIZE="3000",
            HINDSIGHT_API_RETAIN_MAX_COMPLETION_TOKENS="4000",
            HINDSIGHT_API_MCP_ENABLED="false",
            # Finds related facts on the CPU. English only, like the default model,
            # but without PyTorch
            HINDSIGHT_API_EMBEDDINGS_PROVIDER="onnx",
            HINDSIGHT_API_EMBEDDINGS_ONNX_MODEL_ID="BAAI/bge-small-en-v1.5",
            HINDSIGHT_API_EMBEDDINGS_ONNX_POOLING="cls",
            HINDSIGHT_API_EMBEDDINGS_ONNX_QUERY_PREFIX="",
            HINDSIGHT_API_EMBEDDINGS_ONNX_PASSAGE_PREFIX="",
        )
        self.log = open(os.path.join(MEMORY_FOLDER, "hindsight.log"), "w")
        self.process = subprocess.Popen(
            [MEMORY_PYTHON, "-c", MEMORY_SERVER],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=self.log,
            stderr=subprocess.STDOUT,
        )
        threading.Thread(target=self._wait_until_ready, args=(dora,), daemon=True).start()

    def _call(self, method, path, body=None, timeout=10):
        request = urllib.request.Request(
            self.bank + path,
            json.dumps(body).encode() if body is not None else None,
            {"Content-Type": "application/json"},
            method=method,
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)

    def _wait_until_ready(self, dora):
        while self.process.poll() is None:
            try:
                url = f"http://127.0.0.1:{self.port}/health"
                urllib.request.urlopen(url, timeout=2).close()
                break
            except OSError:
                time.sleep(0.5)
        else:
            return
        try:
            self.recall("warm up", timeout=60)
            dora.choose_facts([{"role": "user", "content": "Hi"}], ["The user is new."])
        except (OSError, ValueError, http.client.HTTPException):
            pass  # Only a warm-up
        self.ready = True

    def recall(self, text, timeout=3):
        """Facts about the user that fit this message, most relevant first."""
        body = {
            "query": text[:1500],
            "max_tokens": 400,
            "budget": "low",
            "prefer_observations": True,
        }
        try:
            results = self._call("POST", "/memories/recall", body, timeout)["results"]
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return []  # Nothing has been stored yet
            raise
        return [tidy(result["text"]) for result in results[:10]]

    def retain(self, text, previous_reply):
        """Hands a message to Hindsight, which extracts the facts in the background."""
        context = "A chat between the user and Dora, an AI assistant."
        if previous_reply:
            context += f" Dora had just said: {previous_reply[-300:]}"
        item = {"content": f"The user said: {text}", "context": context}
        self.saving += 1
        try:
            self._call("POST", "/memories", {"async": True, "items": [item]}, 30)
        except (OSError, ValueError) as error:
            print(f"Memory: this message was not saved: {error}")
        finally:
            self.saving -= 1

    def facts(self):
        """Stored facts, grouped by the message they came from."""
        try:
            items = self._call("GET", "/memories/list?limit=500")["items"]
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return []
            raise
        messages = {}
        for item in items:
            # Observations are derived from the facts and are deleted with them
            if item["document_id"] and item["fact_type"] != "observation":
                messages.setdefault(item["document_id"], []).append(tidy(item["text"]))
        return [{"id": key, "facts": facts} for key, facts in messages.items()]

    def forget(self, message_id):
        path = urllib.parse.quote(message_id, safe="")
        self._call("DELETE", f"/documents/{path}", timeout=30)

    def status(self):
        if self.process.poll() is not None:
            return {"state": "stopped"}
        if not self.ready:
            return {"state": "starting"}
        status = {"state": "ready", "facts": 0, "pending": self.saving}
        try:
            # Not /stats: its numbers can be a minute old
            for kind in ("world", "experience"):
                path = f"/memories/list?limit=1&type={kind}"
                status["facts"] += self._call("GET", path, timeout=5)["total"]
            for state in ("pending", "processing"):
                path = f"/operations?limit=1&status={state}"
                status["pending"] += self._call("GET", path, timeout=5)["total"]
            path = "/operations?limit=1&status=failed"
            status["failed"] = self._call("GET", path, timeout=5)["total"]
        except (OSError, ValueError, KeyError):
            pass  # Nothing has been stored yet
        return status

    def memory(self):
        """Bytes used by Hindsight and its Postgres."""
        pids = [self.process.pid]
        try:
            with open(os.path.join(MEMORY_FOLDER, "data", "postmaster.pid")) as file:
                postgres = file.readline().strip()
            children = subprocess.run(
                ["pgrep", "-P", postgres], capture_output=True, text=True
            )
            pids += [int(pid) for pid in [postgres, *children.stdout.split()]]
        except (OSError, ValueError):
            pass
        return sum(process_memory(pid) or 0 for pid in pids)

    def stop(self):
        self.process.terminate()
        try:
            self.process.wait(30)
        except subprocess.TimeoutExpired:
            self.process.kill()
        self.log.close()


def tidy(fact):
    """Hindsight appends details, as in "... | When: March | Involving: Lan"."""
    text, *details = fact.split(" | ")
    when = [d[6:] for d in details if d.startswith("When: ") and "=" not in d]
    return f"{text.strip().rstrip('.')} ({when[0]})" if when else text.strip()


# Allergies are too important to leave to a small model's choice, which missed one in
# a follow-up question. When food comes up, these facts are always looked up and kept.
FOOD = re.compile(
    r"\b(food|eat\w*|ate|meals?|dinner|lunch|breakfast|brunch|supper|snacks?|cook\w*|"
    r"bak(e|ed|ing)|recipes?|dish(es)?|menu|restaurants?|cafe|café|starters?|appeti[sz]ers?|"
    r"desserts?|main course|drinks?|ingredients?|hungry|soup|salad|sauce|sandwich|pizza|"
    r"pasta|noodles?|rice|curry|sushi|seafood|fish|meat|cake|picnic|barbecue|bbq|buffet|"
    r"takeaway|takeout|grocer\w*|cuisine|street food|order(ing)?)\b",
    re.I,
)
DIET = re.compile(
    r"allerg|intoleran|anaphyla|c(o)?eliac|vegetarian|vegan|halal|kosher|diabet|gluten|"
    r"lactose|diet|(can't|cannot|can not|doesn't|does not|must not|avoids?|never) (eat|drink|have)",
    re.I,
)


def relevant_facts(dora, memory, messages):
    """Facts to show the model for the newest message."""
    recent = " ".join(m["content"][-1500:] for m in messages[1:][-3:] if m["role"] == "user")
    facts = dora.choose_facts(messages, memory.recall(messages[-1]["content"]))
    if FOOD.search(recent):
        diet = memory.recall("The user's food allergies, intolerances and diet")
        facts += [f for f in diet if DIET.search(f) and f not in facts]
    return facts


def with_memories(messages, facts):
    """Adds the facts to the newest message only: a changing system prompt would
    make Dora read the whole conversation again for every reply."""
    if not facts:
        return messages
    note = (
        "[Background about the user, from earlier chats:\n"
        + "\n".join(f"- {fact}" for fact in facts)
        + "\nMost messages have nothing to do with it. Use only a fact that changes the "
        "answer to this message, and say nothing about the others.]\n\n"
    )
    last = messages[-1]
    return [*messages[:-1], {**last, "content": note + last["content"]}]


def error_text(raw):
    try:
        error = json.loads(raw)["error"]
        return error["message"] if isinstance(error, dict) else str(error)
    except (ValueError, KeyError, TypeError):
        return raw.decode(errors="replace")[:300] or "Dora returned an error."


# ---------------------------------------------------------------- web server


def parse_request(body):
    messages = body["messages"]
    if not isinstance(messages, list) or not messages:
        raise ValueError("'messages' must be a non-empty list")
    for m in messages:
        if m["role"] not in ("user", "assistant") or not isinstance(m["content"], str):
            raise ValueError("each message needs a valid role and text content")
    temperature = float(body.get("temperature", 0.7))
    if not 0 <= temperature <= 2:
        raise ValueError("temperature must be between 0 and 2")
    history = [{"role": m["role"], "content": m["content"]} for m in messages]
    return [{"role": "system", "content": SYSTEM_PROMPT}, *history], temperature


class Handler(BaseHTTPRequestHandler):
    dora = turns = memory = None
    max_tokens = 2048
    reloading = threading.Lock()  # held while /experts restarts Dora
    disable_nagle_algorithm = True

    def log_message(self, *args):
        pass

    def _send(self, status, content, content_type="application/json"):
        if not isinstance(content, bytes):
            content = json.dumps(content).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        if self.path == "/":
            self._send(200, PAGE.encode(), "text/html; charset=utf-8")
        elif self.path == "/info":
            self._send(200, self.dora.info)
        elif self.path == "/status":
            if self.reloading.locked():
                return self._send(200, {"loading": True})
            status = self.dora.status()
            if self.memory:
                status["memory"] = self.memory.status()
                status["hindsight"] = self.memory.memory()
            self._send(200, status)
        elif self.path == "/memories" and self.memory:
            self._memories(self.memory.facts)
        else:
            self._send(404, {"error": "not found"})

    def _memories(self, action, *args):
        try:
            self._send(200, {"messages": action(*args)})
        except (OSError, ValueError) as error:
            self._send(502, {"error": f"Hindsight: {error}"})

    def do_POST(self):
        if self.path == "/memory-llm/v1/chat/completions" and self.memory:
            return self._memory_llm()
        if self.path not in ("/chat", "/forget", "/experts"):
            return self._send(404, {"error": "not found"})
        # Requiring JSON makes browsers block cross-site requests
        if self.headers.get_content_type() != "application/json":
            return self._send(415, {"error": "expected JSON"})
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/forget":
                if not self.memory:
                    raise ValueError("memory is off")
                return self._memories(self.memory.forget, str(body["id"]))
            if self.path == "/experts":
                return self._experts(body["percent"])
            messages, temperature = parse_request(body)
        except (ValueError, TypeError, KeyError, AttributeError) as error:
            return self._send(400, {"error": f"bad request: {error}"})
        if self.reloading.locked():
            return self._send(503, {"error": "The model is reloading. Try again in a moment."})

        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        memory = self.memory if self.memory and self.memory.ready else None
        try:
            with self.turns:
                self._reply(messages, temperature, memory)
        except (BrokenPipeError, ConnectionResetError):
            pass  # The user pressed Stop or closed the page
        finally:
            if memory:
                previous = messages[-2]["content"] if len(messages) > 2 else ""
                memory.retain(messages[-1]["content"], previous)

    def _experts(self, percent):
        """Restarts Dora with `percent` of Qwen4's experts in RAM (None: all of them, as
        without the expert store) and answers with the new /info."""
        if percent is not None and not (type(percent) in (int, float) and 5 <= percent <= 100):
            raise ValueError("percent is a number from 5 to 100, or null")
        if not self.dora.info.get("experts_choice"):
            return self._send(400, {"error": "Only Qwen4-35B-A3B has this choice."})
        if self.memory:
            return self._send(409, {"error": "Not while long-term memory is on: restart with --no-memory."})
        if self.turns.chats or not self.reloading.acquire(blocking=False):
            return self._send(409, {"error": "Wait for the reply or the reload in progress to finish."})
        try:
            old = self.dora
            experts = percent and int(QWEN4["experts"] * percent / 100)
            print(f"Reloading with {'all' if percent is None else f'{percent:g}% of'} experts in RAM ...", flush=True)
            old.stop()
            error = None
            for choice in (experts, old.experts):
                new = old.restarted(choice)
                try:
                    new.wait_until_ready(fatal=False)
                    break
                except RuntimeError as failure:
                    # Back to what was running
                    new.stop()
                    error = error or str(failure)
            else:
                return self._send(500, {"error": f"Dora did not start again: {error}"})
            Handler.dora = self.turns.dora = new
            if error:
                return self._send(500, {"error": f"Kept the previous setting: {error}"})
            self._send(200, new.info)
        finally:
            self.reloading.release()

    def _reply(self, messages, temperature, memory):
        if memory:
            start = time.perf_counter()
            try:
                facts = relevant_facts(self.dora, memory, messages)
                messages = with_memories(messages, facts)
                milliseconds = (time.perf_counter() - start) * 1000
                self._write({"recalled": facts, "recall_ms": milliseconds})
            except (BrokenPipeError, ConnectionResetError):
                raise
            except (OSError, ValueError, KeyError, http.client.HTTPException) as error:
                print(f"Memory: answering without it: {error}")
        events = self.dora.chat(messages, temperature, self.max_tokens)
        try:
            for event in events:
                self._write(event)
        except (BrokenPipeError, ConnectionResetError):
            raise
        except (OSError, RuntimeError, ValueError, http.client.HTTPException) as error:
            self._write({"error": str(error) or type(error).__name__})
        finally:
            events.close()

    def _memory_llm(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        try:
            status, reply = self.turns.forward(body)
        except (OSError, ValueError, http.client.HTTPException) as error:
            status, reply = 503, {"error": {"message": str(error)}}
        try:
            self._send(status, reply)
        except (BrokenPipeError, ConnectionResetError):
            pass  # Hindsight gave up or is shutting down

    def _write(self, event):
        self.wfile.write(json.dumps(event).encode() + b"\n")


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dora chat</title>
<link rel="icon" href="data:,">
<style>
:root { color-scheme: light dark;
  --bg: light-dark(#fbfbfa, #18191b); --panel: light-dark(#fff, #191919);
  --text: light-dark(#1d1f21, #e6e6e4); --muted: light-dark(#63676c, #9a9fa5);
  --line: light-dark(#dfe0e0, #36393d); --accent: light-dark(#0b6b57, #5cc9ad);
  --user: light-dark(#e6f0ed, #263631); --error: light-dark(#a92c20, #ff9b8e);
  --linear: light-dark(#257de0, #338ced); --full: light-dark(#f47230, #e76624);
  --memory: light-dark(#00b894, #00a888);
  --other: light-dark(#a9adb2, #6d7278); }
* { box-sizing: border-box; }
body { margin: 0; height: 100dvh; display: grid; grid-template-columns: 1fr 320px;
  background: var(--bg); color: var(--text); font: 16px/1.6 system-ui, sans-serif; }
#chat { display: flex; flex-direction: column; min-width: 0; min-height: 0; }
main { flex: 1; overflow-y: auto; padding: 24px 20px; }
#log { max-width: 760px; margin: 0 auto; }
#empty { color: var(--muted); }
.user { width: fit-content; max-width: 85%; margin: 0 0 20px auto; padding: 8px 14px;
  background: var(--user); border-radius: 12px; white-space: pre-wrap; overflow-wrap: anywhere; }
.bot { margin-bottom: 28px; overflow-wrap: anywhere; }
.bot h3 { font-size: 1.08em; margin: 1.1em 0 .4em; } .bot p { margin: .5em 0; }
.bot .li { padding-left: 1.4em; text-indent: -1.1em; margin: .2em 0; }
.bot hr { border: 0; border-top: 1px solid var(--line); margin: 1em 0; }
code { font: .88em ui-monospace, monospace; background: var(--line); padding: 1px 5px; border-radius: 4px; }
pre { overflow-x: auto; padding: 12px; background: var(--panel); border: 1px solid var(--line); border-radius: 8px; }
pre code { background: none; padding: 0; }
.stats { font-size: 13px; color: var(--muted); font-variant-numeric: tabular-nums; }
.error { color: var(--error); }
form { display: flex; gap: 10px; align-items: flex-end; width: 100%; max-width: 800px;
  margin: 0 auto; padding: 12px 20px 20px; }
textarea { flex: 1; min-width: 0; resize: none; max-height: 200px; padding: 10px 12px; font: inherit; color: inherit;
  background: var(--panel); border: 1px solid var(--line); border-radius: 10px; }
button { font: inherit; padding: 10px 16px; color: inherit; background: var(--panel);
  border: 1px solid var(--line); border-radius: 10px; cursor: pointer; white-space: nowrap; }
select { font: inherit; height: 46px; padding: 0 8px; color: inherit; background: var(--panel);
  border: 1px solid var(--line); border-radius: 10px; }
#mic { display: grid; place-items: center; width: 46px; height: 46px; padding: 0; border-radius: 50%; }
#mic[aria-pressed=true] { background: var(--error); border-color: var(--error); color: var(--bg); }
#voice { min-height: 24px; margin: -14px auto 10px; padding: 0 20px; font-size: 13px; color: var(--muted); text-align: center; }
#send { background: var(--accent); border-color: var(--accent); color: var(--bg); font-weight: 600; }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }

aside { overflow-y: auto; padding: 20px; background: var(--panel); border-left: 1px solid var(--line);
  font-size: 14px; line-height: 1.5; }
#title { display: flex; gap: 12px; align-items: flex-start; justify-content: space-between; }
#new { padding: 4px 12px; border-radius: 8px; }
#experts-row { display: flex; gap: 10px; align-items: center; justify-content: space-between; margin-top: 12px; }
#experts { height: 32px; border-radius: 8px; }
aside h1 { margin: 0; min-width: 0; font-size: 19px; overflow-wrap: anywhere; }
aside h2 { margin: 26px 0 8px; padding-top: 14px; border-top: 1px solid var(--line); font-size: 14px; }
.sub { color: var(--muted); }
.big { font-size: 44px; font-weight: 650; line-height: 1.1; }
.big small { font-size: 16px; font-weight: 400; color: var(--muted); }
dl { display: grid; grid-template-columns: auto 1fr; gap: 3px 14px; margin: 8px 0 0; }
dt { color: var(--muted); } dd { margin: 0; text-align: right; font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
#bar { display: flex; gap: 2px; height: 10px; margin: 10px 0; border-radius: 4px; overflow: hidden; background: var(--line); }
#bar i { flex: none; } #bar-dora { background: var(--linear); } #bar-memory { background: var(--memory); } #bar-other { background: var(--other); }
details { margin-top: 8px; } summary { cursor: pointer; }
.fact { display: flex; gap: 10px; align-items: flex-start; justify-content: space-between; padding: 8px 0; border-top: 1px solid var(--line); }
#facts { margin-top: 8px; } .fact button { padding: 1px 9px; border-radius: 6px; font-size: 13px; }
.used { font-size: 13px; color: var(--muted); } .used li { margin: 2px 0; } .used ul { margin: 4px 0 0; padding-left: 20px; }
#layers { display: grid; grid-template-columns: repeat(16, 1fr); gap: 2px; margin: 10px 0 8px; }
#layers i { height: 18px; border-radius: 3px; background: var(--linear); }
#layers i.full { background: var(--full); }
.key::before { content: ""; display: inline-block; width: 10px; height: 10px; margin-right: 7px;
  border-radius: 3px; background: var(--key); }
@media (max-width: 560px) { form { flex-wrap: wrap; } textarea { flex-basis: 100%; } #send { margin-left: auto; } }
@media (max-width: 860px) {
  body { grid-template: auto minmax(0, 1fr) / 1fr; }
  aside { grid-row: 1; max-height: 38dvh; border-left: 0; border-bottom: 1px solid var(--line); }
}
</style>
</head>
<body>
<div id="chat">
  <main><div id="log"></div></main>
  <form>
    <textarea id="input" rows="1" placeholder="Message" aria-label="Message" autofocus></textarea>
    <select id="lang" aria-label="Speech language">
      <option value="vi-VN">Tiếng Việt</option>
      <option value="en-US">English</option>
    </select>
    <button id="mic" type="button" aria-pressed="false" aria-label="Microphone">
      <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true">
        <rect x="9" y="2.5" width="6" height="12" rx="3"/><path d="M5 11.5a7 7 0 0 0 14 0M12 18.5v3M8.5 21.5h7"/>
      </svg>
    </button>
    <button id="send">Send</button>
  </form>
  <div id="voice" role="status"></div>
</div>
<aside aria-label="Model and performance">
  <div id="title"><h1 id="name">Dora</h1><button id="new" type="button">New chat</button></div>
  <div class="sub" id="class"></div>

  <h2>Decode speed</h2>
  <div class="big"><span id="tps">–</span> <small>tok/s</small></div>
  <dl id="speed"></dl>

  <h2>RAM</h2>
  <div class="big"><span id="ram">–</span> <small>GB used by Dora</small></div>
  <div id="bar" aria-hidden="true"><i id="bar-dora"></i><i id="bar-memory"></i><i id="bar-other"></i></div>
  <dl id="memory"></dl>
  <label id="experts-row" hidden>Experts kept in RAM
    <select id="experts">
      <option value="">All (fastest)</option>
      <option value="75">75%</option>
      <option value="50">50%</option>
      <option value="25">25%</option>
      <option value="10">10%</option>
    </select>
  </label>
  <div class="sub" id="experts-note"></div>

  <section id="remember" hidden>
    <h2>Long-term memory</h2>
    <dl id="recall"></dl>
    <details><summary>What Dora remembers</summary><div id="facts"></div></details>
  </section>

  <h2>Architecture</h2>
  <div id="layers" aria-hidden="true"></div>
  <dl id="architecture"></dl>

  <h2>Engine</h2>
  <dl id="engine"></dl>
</aside>
<script>
const $ = id => document.getElementById(id), main = document.querySelector("main");
let messages = [], active = null, info = null, replies = [], waiting = null;

const esc = s => s.replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const inline = s => esc(s).split(/(`[^`]+`)/).map(p => p.length > 2 && p[0] === "`"
  ? `<code>${p.slice(1, -1)}</code>` : p.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|[^*\w])\*([^*\s][^*]*)\*(?!\w)/g, "$1<em>$2</em>")).join("");

// Small Markdown subset. Everything is escaped before any tag is added.
function render(text) {
  return text.split(/^\s*```/m).map((part, i) => {
    if (i % 2) return `<pre><code>${esc(part.replace(/^[^\n]*\n?/, ""))}</code></pre>`;
    if (i) part = part.replace(/^[^\n]*\n/, "");
    return part.split("\n").map(line => {
      let m;
      if (!line.trim()) return "";
      if (/^\s*(-{3,}|\*{3,})\s*$/.test(line)) return "<hr>";
      if (m = line.match(/^#{1,6}\s+(.*)/)) return `<h3>${inline(m[1])}</h3>`;
      if (m = line.match(/^(\s*)([-*]|\d+\.)\s+(.*)/))
        return `<div class="li" style="margin-left:${m[1].length * .5}em">${m[2].length > 1 ? m[2] : "•"} ${inline(m[3])}</div>`;
      return `<p>${inline(line)}</p>`;
    }).join("");
  }).join("");
}

function add(cls, parent = $("log")) {
  const el = document.createElement("div");
  el.className = cls;
  return parent.appendChild(el);
}

// Rows are [label, value, colour of its key]; those without a value are left out
function rows(id, list) {
  $(id).innerHTML = list.filter(r => r[1] != null && r[1] !== "").map(([label, value, key]) =>
    `<dt${key ? ` class="key" style="--key:var(${key})"` : ""}>${esc(label)}</dt><dd>${esc(String(value))}</dd>`).join("");
}
const num = n => n?.toLocaleString("en-US");
const gb = bytes => (bytes / 2 ** 30).toFixed(1);

function showSpeed(s) {
  $("tps").textContent = s?.tps ? s.tps.toFixed(1) : "–";
  const done = replies.filter(r => r.tps);
  // Weighted by length, so a one-line reply does not count as much as a long one
  const tokens = done.reduce((sum, r) => sum + r.tokens - 1, 0);
  const seconds = done.reduce((sum, r) => sum + (r.tokens - 1) / r.tps, 0);
  const read = s?.prompt_tokens - s?.cached_tokens;
  rows("speed", [
    ["First token", s && `${Math.round(s.ttft_ms)} ms`],
    ["Reply", s && `${num(s.tokens)} tokens`],
    ["Tokens per step", s?.per_cycle?.toFixed(2)],
    ["Prompt read", s?.prompt_tokens && `${num(read)} new, ${num(s.cached_tokens)} cached`],
    ["Context used", s?.prompt_tokens && info && `${num(s.prompt_tokens + s.tokens)} of ${num(info.context)}`],
    ["Session average", done.length ? `${(tokens / seconds).toFixed(1)} tok/s` : "No replies yet"],
  ]);
}

async function showInfo() {
  info = await (await fetch("/info")).json();
  const a = info.architecture;
  $("name").textContent = info.name;
  $("class").textContent = a ? a.class : "";
  $("experts-row").hidden = !info.experts_choice;
  const share = info.experts ? String(info.experts) : "";
  if (![...$("experts").options].some(o => o.value === share)) $("experts").add(new Option(`${share}%`, share));
  $("experts").value = share;
  $("experts-note").textContent = share
    ? "The rest are read from the SSD when a token needs them: less RAM, slower, the same replies." : "";
  if (a) {
    const full = a.layers.filter(t => t === "full_attention").length;
    $("layers").innerHTML = a.layers.map(t => `<i class="${t === "full_attention" ? "full" : ""}"></i>`).join("");
    rows("architecture", [
      ["Linear attention", a.layers.length && `${a.layers.length - full} layers`, "--linear"],
      ["Full attention", full && `${full} layers`, "--full"],
      ["Parameters", a.parameters && `${(a.parameters / 1e9).toFixed(2)} billion`],
      ["Hidden size", num(a.hidden)],
      ["Feed-forward size", a.ffn && num(a.ffn)],
      ["Experts", a.experts && `${a.experts}, ${a.active_experts} active`],
      ["Attention heads", `${a.heads}` + (a.kv_heads ? ` (${a.kv_heads} key/value)` : "")],
      ["Vocabulary", num(a.vocab)],
      ["Longest context", a.max_context && `${num(a.max_context)} tokens`],
      ["Weights", a.expert_bits && a.expert_bits !== a.bits
        ? `${a.expert_bits}-bit experts, ${a.bits}-bit rest` : a.bits ? `${a.bits}-bit, groups of ${a.group}` : info.quant],
      ["Vision encoder", a.vision ? "Included" : null],
    ]);
  }
  rows("engine", [
    ["Version", info.engine],
    ["Chip", info.chip + (info.gpu_cores ? `, ${info.gpu_cores} GPU cores` : "")],
    ["Speculation", info.mode],
    ["Draft model", info.drafter],
    ["Context limit", `${num(info.context)} tokens`],
  ]);
  showSpeed(null);
}

let remembered = "", recallTime = null;
function showRemembered(m) {
  $("remember").hidden = !m;
  if (!m) return;
  rows("recall", [
    ["Status", {starting: "Starting…", stopped: "Stopped. See ~/dora-memory/hindsight.log"}[m.state]
      ?? (m.pending ? "Learning between replies" : "Up to date")],
    ["Facts stored", m.facts],
    ["Failed", m.failed || null],
    ["Lookup before last reply", recallTime && `${Math.round(recallTime)} ms`],
  ]);
  const now = `${m.state} ${m.facts} ${m.pending}`;
  if (m.state === "ready" && now !== remembered) { remembered = now; showFacts(); }
}

async function showFacts() {
  const {messages, error} = await (await fetch("/memories")).json();
  $("facts").textContent = error ?? (messages.length ? "" : "Nothing yet. Tell Dora something about yourself.");
  for (const m of messages ?? []) {
    const row = add("fact", $("facts")), text = add("", row), button = document.createElement("button");
    text.textContent = m.facts.join(". ");
    button.textContent = "Forget";
    button.onclick = async () => {
      button.disabled = true;
      const response = await fetch("/forget", {method: "POST",
        headers: {"Content-Type": "application/json"}, body: JSON.stringify({id: m.id})});
      if (response.ok) row.remove();
      else { button.disabled = false; button.textContent = "Try again"; }
    };
    row.append(button);
  }
}

async function showMemory() {
  try {
    const s = await (await fetch("/status")).json();
    if (s.loading) {
      $("ram").textContent = "–";
      rows("memory", [["Dora", "Reloading the model…"]]);
      return setTimeout(showMemory, 1000);
    }
    if (!s.running || !s.dora) throw new Error();
    if (waiting) waiting.textContent = s.low_memory ? "Low memory, reloading the model…" : "Reading prompt…";
    const total = info.memory_total, mem = s.hindsight ?? 0, other = Math.max(0, s.used - s.dora - mem);
    $("ram").textContent = gb(s.dora);
    $("bar-dora").style.width = `${s.dora / total * 100}%`;
    $("bar-memory").style.width = `${mem / total * 100}%`;
    $("bar-other").style.width = `${other / total * 100}%`;
    rows("memory", [
      ["Dora", `${gb(s.dora)} GB`, "--linear"],
      ["Hindsight", mem ? `${gb(mem)} GB` : null, "--memory"],
      ["Everything else", `${gb(other)} GB`, "--other"],
      ["Available", `${gb(Math.max(0, total - s.dora - mem - other))} of ${gb(total)} GB`, "--line"],
      ["Model weights", info.weights],
    ]);
    showRemembered(s.memory);
  } catch {
    $("ram").textContent = "–";
    for (const part of $("bar").children) part.style.width = 0;
    rows("memory", [["Dora", "Not running. Restart dora_chat.py."]]);
  }
  setTimeout(showMemory, 2000);
}

function reset() {
  active?.abort();
  messages = [];
  $("log").innerHTML = '<p id="empty">The model runs on this Mac. Send a message to measure its speed. While the microphone is on, your browser may send audio to its own speech service.</p>';
  $("input").focus();
}

async function send(text) {
  $("empty")?.remove();
  const history = messages;
  history.push({role: "user", content: text});
  const question = add("user");
  question.textContent = text;
  const bot = add("bot"), body = add("", bot), line = add("stats", bot);
  line.textContent = "Reading prompt…";
  waiting = line;  // Until the first text, showMemory keeps this line up to date
  main.scrollTop = main.scrollHeight;

  const control = active = new AbortController();
  $("send").textContent = "Stop";
  let reply = "", stats = null, finish = null, frame = 0;

  const recalled = facts => {
    if (!facts.length) return;
    const used = document.createElement("details");
    used.className = "used";
    used.innerHTML = `<summary>Recalled ${facts.length} ${facts.length === 1 ? "memory" : "memories"}</summary>
      <ul>${facts.map(f => `<li>${esc(f)}</li>`).join("")}</ul>`;
    bot.append(used);
  };

  const draw = () => {
    frame = 0;
    const follow = main.scrollHeight - main.scrollTop - main.clientHeight < 80;
    body.innerHTML = render(reply);
    if (waiting === line && (reply || stats || finish)) waiting = null;
    if (stats) {
      line.textContent = `${stats.tps?.toFixed(1) ?? "–"} tok/s · ${stats.tokens} tokens · first token ${Math.round(stats.ttft_ms)} ms`
        + (finish === "length" ? " · stopped at the length limit" : finish === "stopped" ? " · stopped" : "");
      showSpeed(stats);
    } else if (reply) line.textContent = "Measuring…";
    if (follow) main.scrollTop = main.scrollHeight;
  };

  try {
    const response = await fetch("/chat", {
      method: "POST", signal: control.signal,
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({messages: history}),
    });
    if (!response.ok) throw new Error((await response.json()).error);
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      buffer += value;
      const lines = buffer.split("\n");
      buffer = lines.pop();
      for (const item of lines) {
        const event = JSON.parse(item);
        if (event.error) throw new Error(event.error);
        if (event.recalled) {
          recallTime = event.recall_ms;
          recalled(event.recalled);
        }
        reply += event.text ?? "";
        stats = event.stats ?? stats;
        finish = event.finish ?? finish;
      }
      frame ||= requestAnimationFrame(draw);
    }
    if (!finish) throw new Error("The connection closed early.");
  } catch (error) {
    if (error.name === "AbortError") finish = "stopped";
    else add("error", bot).textContent = `Reply failed: ${error.message}`;
  }
  cancelAnimationFrame(frame);
  if (waiting === line) waiting = null;
  if (stats) replies.push(stats);
  draw();
  if (!stats) line.textContent = finish === "stopped" ? "Stopped" : "";
  // Keep the history valid: drop the question if nothing came back
  if (reply) history.push({role: "assistant", content: reply}); else history.pop();
  if (active === control) {
    active = null;
    $("send").textContent = "Send";
  }
  return {text, reply, question, bot};
}

document.querySelector("form").onsubmit = event => {
  event.preventDefault();
  if (active) return active.abort();
  const text = $("input").value.trim();
  if (!text) return;
  $("input").value = "";
  $("input").style.height = "";
  turn = send(text);
};
$("input").oninput = event => {
  event.target.style.height = "";
  event.target.style.height = event.target.scrollHeight + 2 + "px";
};
$("input").onkeydown = event => {
  // isComposing: Enter may be confirming an input-method composition
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!active) document.querySelector("form").requestSubmit();
  }
};
$("new").onclick = reset;

// Speech to text through the browser's own recognizer, for one language at a
// time. The microphone stays on until it is turned off: each finished sentence
// is sent, and speaking during a reply interrupts it.
const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
const speechErrors = {
  "not-allowed": "Microphone access is blocked. Allow it for this page in the browser's site settings.",
  "service-not-allowed": "Speech recognition is turned off in this browser or in macOS settings.",
  "audio-capture": "No microphone was found.",
  "network": "The browser could not reach its speech service. Check the connection, or try Chrome or Safari.",
  "language-not-supported": "This browser can't recognize the selected language.",
};
const listeningText = "Listening. Click the microphone to turn it off.";
let micOn = false, recognition = null, onDevice = false;
let turn = Promise.resolve(), spoken = Promise.resolve();

// Prefer recognition on this Mac when the browser already has the language
async function checkOnDevice() {
  const lang = $("lang").value;
  let ready = false;
  try {
    ready = await Recognition.available({langs: [lang], processLocally: true}) === "available";
  } catch {}  // Not offered by this browser
  if (lang === $("lang").value) onDevice = ready;
}

function sendSpoken(text) {
  // One at a time, so quick sentences cannot overlap
  spoken = spoken.then(async () => {
    const interrupted = !!active;
    active?.abort();
    const last = await turn;
    if (interrupted && last && !last.reply && last.question.isConnected) {
      // No answer had started: treat both parts as one message
      text = `${last.text} ${text}`;
      last.question.remove();
      last.bot.remove();
    }
    turn = send(text);
  });
}

function setMic(on, message = "") {
  micOn = on;
  $("mic").setAttribute("aria-pressed", on);
  $("mic").title = on ? "Turn microphone off" : "Turn microphone on";
  $("voice").textContent = message;
  if (on && !recognition) listen();
  else if (!on) recognition?.abort();
}

function listen() {
  const session = recognition = new Recognition();
  session.lang = $("lang").value;
  session.continuous = true;
  session.interimResults = true;
  if (onDevice) session.processLocally = true;
  session.onstart = () => { if (micOn) $("voice").textContent = listeningText; };
  session.onresult = event => {
    if (!micOn) return;
    let interim = "";
    for (const result of [...event.results].slice(event.resultIndex)) {
      const text = result[0].transcript.trim();
      if (!result.isFinal) interim += ` ${text}`;
      else if (text) sendSpoken(text);
    }
    $("voice").textContent = interim.trim() || listeningText;
  };
  session.onerror = event => {
    // Silence is normal while the microphone stays on
    if (event.error === "no-speech" || event.error === "aborted") return;
    setMic(false, speechErrors[event.error] || `Speech recognition failed (${event.error}).`);
  };
  // Browsers end a session after a while, so start the next one
  session.onend = () => setTimeout(() => {
    recognition = null;
    if (micOn) listen();
  }, 250);
  session.start();
}

$("mic").onclick = () => setMic(!micOn, micOn ? "" : "Starting the microphone…");
$("lang").onchange = async () => {
  localStorage.speechLanguage = $("lang").value;
  await checkOnDevice();
  recognition?.abort();  // Restarts in the new language if the microphone is on
};
addEventListener("keydown", event => { if (event.key === "Escape" && micOn) setMic(false); });
if (localStorage.speechLanguage) $("lang").value = localStorage.speechLanguage;
if (Recognition) { setMic(false); checkOnDevice(); }
else {
  $("mic").disabled = $("lang").disabled = true;
  $("voice").textContent = "This browser has no speech recognition. Use Chrome, Edge or Safari to speak.";
}
reset();
$("experts").addEventListener("change", async () => {
  const select = $("experts");
  select.disabled = true;
  $("experts-note").textContent = "Reloading the model. This takes up to a minute…";
  let problem = "";
  try {
    const response = await fetch("/experts", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({percent: select.value ? Number(select.value) : null}),
    });
    if (!response.ok) problem = (await response.json()).error;
  } catch (error) {
    problem = "The reload did not finish: " + error.message;
  }
  await showInfo();
  if (problem) $("experts-note").textContent = problem;
  select.disabled = false;
});
showInfo().then(showMemory);
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description="Chat with a model running on Dora")
    parser.add_argument(
        "--model",
        default="qwen3.5-4b",
        help="qwen4 for Qwen4-35B-A3B, or any model Dora can run",
    )
    parser.add_argument("--mode", choices=MODES, help="default: draft, or mtp for qwen4")
    parser.add_argument("--context", type=int, default=16384)
    parser.add_argument(
        "--memory",
        action=argparse.BooleanOptionalAction,
        help="long-term memory with Hindsight (default: on, but off for qwen4)",
    )
    parser.add_argument(
        "--experts",
        type=float,
        metavar="PERCENT",
        help="qwen4: the share of its experts kept in RAM, 5 to 100. The rest are read "
        "from the SSD when a token needs them: less RAM, slower, the same replies "
        "(default: all of them, without the expert store)",
    )
    parser.add_argument(
        "--fast-experts",
        action="store_true",
        help="with --experts: an experiment that swaps up to 3 of a token's 8 experts for "
        "ones already in RAM. Faster, but the replies change a little and are not repeatable",
    )
    parser.add_argument("--max-tokens", type=int, default=2048, help="per reply")
    parser.add_argument("--port", type=int, default=8091)
    args = parser.parse_args()
    qwen4 = args.model.lower() == "qwen4"
    if qwen4 and args.mode == "draft":
        parser.error("qwen4 has no draft model: use --mode mtp or plain")
    args.mode = args.mode or ("mtp" if qwen4 else "draft")
    if args.experts is not None and not qwen4:
        parser.error("--experts is for --model qwen4")
    if args.experts is not None and not 5 <= args.experts <= 100:
        parser.error("--experts takes a percentage from 5 to 100")
    if args.fast_experts and args.experts is None:
        parser.error("--fast-experts needs --experts")
    if args.fast_experts:
        os.environ.setdefault("NI_STORE_NEAR", "0.2")  # Dora's children inherit it
    if not os.path.exists(DORA):
        sys.exit(f"{DORA} not found. Build Dora, or set DORA_BIN to its path.")

    model, title = (find_qwen4(), QWEN4["name"]) if qwen4 else (args.model, None)

    # Bind first, so a busy port fails before the model is loaded
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError as error:
        sys.exit(f"Port {args.port}: {error.strerror}. Choose another with --port.")
    server.daemon_threads = True

    # Stop Dora too when the terminal is closed or this script is terminated
    for name in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(name, lambda *_: sys.exit())

    # Qwen4 leaves little of a 32 GB Mac's RAM for Hindsight, so there it has to be asked for
    want_memory = not qwen4 if args.memory is None else args.memory
    use_memory = want_memory and os.path.exists(MEMORY_PYTHON)
    if qwen4 and args.memory is None:
        print("Long-term memory is off to save RAM. Turn it on with --memory.")
    elif want_memory and not use_memory:
        print("Long-term memory is off: Hindsight is not installed in ~/dora-memory.")

    experts, needed = None, QWEN4["memory"]
    if qwen4 and args.experts is not None:
        experts = int(QWEN4["experts"] * args.experts / 100)
        needed += experts + QWEN4["streaming"] - QWEN4["experts"]
        print(
            f"Experts: {args.experts:g}% in RAM ({experts / 1e9:.1f} GB), the rest read from "
            f"the SSD. About {needed / 2**30:.0f} GB of RAM in all."
        )
    if qwen4 and (warning := low_memory_warning(title, needed)):
        print(warning)
    print(f"Loading {args.model} ({args.mode}) ...", flush=True)
    # One slot each for the chat, the choice of facts and Hindsight's requests. With
    # their prompt_cache_key none pushes another out of Dora's cache
    dora = Dora(
        model, args.mode, args.context, slots=3 if use_memory else 1, name=title, experts=experts
    )
    memory = None
    try:
        dora.wait_until_ready()
        Handler.dora, Handler.max_tokens = dora, args.max_tokens
        Handler.turns = Turns(dora)
        if use_memory:
            memory = Memory(dora, f"http://127.0.0.1:{args.port}/memory-llm/v1")
            Handler.memory = memory
        print(f"Chat is ready: http://127.0.0.1:{args.port}  (Ctrl+C to stop)")
        print(f"OpenAI-compatible API: http://127.0.0.1:{dora.port}/v1", flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        if memory:
            memory.stop()
        (Handler.dora or dora).stop()


if __name__ == "__main__":
    main()
