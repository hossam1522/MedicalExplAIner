"""
llm - LLM wrapper supporting vLLM and Ollama backends.

Provides a single :class:`Llm` class that talks to either:

* **vLLM** (default) through its OpenAI-compatible HTTP API
  (``/v1/chat/completions``).  The model name must match what the server was
  launched with (``vllm serve <model>``).
* **Ollama** through its native HTTP API (``/api/chat``).  Ollama models are
  auto-pulled if not present locally.

The backend is chosen per :class:`Llm` instance via the ``backend`` argument
(default ``"vllm"``, or the ``LLM_BACKEND`` env var).

Google API models (Gemini, Gemma) are also supported via explicit
registration in :data:`API_MODELS`; they bypass the backend selection.
"""

import logging
import math
import os
import re
import subprocess
import warnings

import requests
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from openai import OpenAI

from medicalexplainer.logger import configure_logger
from medicalexplainer.paths import LOG_PATH

warnings.filterwarnings("ignore", category=DeprecationWarning)

logger = logging.getLogger("llm")

BACKENDS = ("vllm", "ollama")


def default_backend() -> str:
    """Backend used when none is passed explicitly (``LLM_BACKEND`` or vllm)."""
    b = os.environ.get("LLM_BACKEND", "").strip().lower()
    return b if b in BACKENDS else "vllm"


def _vllm_prefill_suffix() -> str:
    """Answer-channel prefill appended after the rendered chat template.

    ChatML-style reasoning templates (e.g. Muse Glimmer) generate channel
    header tokens before any content; a plain chat call with ``max_tokens=2``
    then never reaches the digit token and all digit logprobs collapse to
    ``-inf``.  Set ``VLLM_PREFILL_SUFFIX`` to the template's answer-channel
    header (e.g. ``<|start|>assistant to=user<|message|>``) so the digit is
    the first generated token again.
    """
    return os.environ.get("VLLM_PREFILL_SUFFIX", "")


_TOKENIZER_CACHE: dict[str, object] = {}


def _load_hf_tokenizer(path: str):
    """Load and cache a HuggingFace tokenizer from a local snapshot dir."""
    if path not in _TOKENIZER_CACHE:
        from transformers import AutoTokenizer

        _TOKENIZER_CACHE[path] = AutoTokenizer.from_pretrained(
            path, local_files_only=True
        )
    return _TOKENIZER_CACHE[path]


# ------------------------------------------------------------------
# Google API model definitions (these require API keys)
# ------------------------------------------------------------------

API_MODELS: dict[str, dict] = {
    "gemini-2.5-flash": {
        "backend": "google",
        "model_id": "gemini-2.5-flash-preview-04-17",
        "temperature": 0,
    },
    "gemini-2.0-flash": {
        "backend": "google",
        "model_id": "gemini-2.0-flash",
        "temperature": 0,
    },
    "gemma-3-27b": {
        "backend": "google",
        "model_id": "gemma-3-27b-it",
        "temperature": 0.1,
        "top_p": 0.95,
        "top_k": 64,
    },
}


# ------------------------------------------------------------------
# vLLM endpoint resolution
# ------------------------------------------------------------------

_VLLM_DEFAULT_BASE_URL = "http://localhost:8000/v1"


def _vllm_base_url() -> str:
    """Return the vLLM OpenAI-compatible base URL.

    Honours ``VLLM_BASE_URL`` (e.g. ``http://gpu-server:8000/v1``).  If the
    value omits the ``/v1`` suffix it is appended, so ``http://host:8000`` and
    ``http://host:8000/v1`` are both accepted.
    """
    raw = os.environ.get("VLLM_BASE_URL", "").strip()
    if not raw:
        raw = _VLLM_DEFAULT_BASE_URL
    if not raw.startswith(("http://", "https://")):
        raw = f"http://{raw}"
    raw = raw.rstrip("/")
    if not raw.endswith("/v1"):
        raw = f"{raw}/v1"
    return raw


def _vllm_api_key() -> str:
    """API key for the vLLM server (vLLM ignores it unless started with one)."""
    return os.environ.get("VLLM_API_KEY", "EMPTY") or "EMPTY"


# ------------------------------------------------------------------
# Ollama host resolution + helpers
# ------------------------------------------------------------------

_OLLAMA_DEFAULT_HOST = "localhost:11434"


def _ollama_base_url() -> str:
    """Return the Ollama base URL, honouring the ``OLLAMA_HOST`` env var.

    The value may or may not include a scheme; we always normalise to
    ``http://host:port`` (Ollama does not support HTTPS natively).
    """
    raw = os.environ.get("OLLAMA_HOST", "").strip()
    if not raw:
        raw = _OLLAMA_DEFAULT_HOST
    for prefix in ("http://", "https://"):
        if raw.startswith(prefix):
            raw = raw[len(prefix):]
    return f"http://{raw}"


def is_ollama_available() -> bool:
    """Check whether the Ollama service is reachable."""
    try:
        resp = requests.get(f"{_ollama_base_url()}/api/tags", timeout=5)
        return resp.status_code == 200
    except requests.ConnectionError:
        return False


def ollama_model_exists(model_name: str) -> bool:
    """Check whether *model_name* is already pulled in Ollama."""
    try:
        resp = requests.get(f"{_ollama_base_url()}/api/tags", timeout=5)
        if resp.status_code == 200:
            for m in resp.json().get("models", []):
                name = m.get("name", "")
                if name == model_name or name.startswith(f"{model_name}:"):
                    return True
        return False
    except requests.ConnectionError:
        return False


_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\r|\x1b\[[0-9]+[GK]")


def _strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences and carriage returns from *text*."""
    return _ANSI_ESCAPE.sub("", text).strip()


def ollama_pull(model_name: str) -> None:
    """Pull a model into Ollama (blocking)."""
    logger.info("Pulling Ollama model '%s' (this may take a while)...", model_name)
    result = subprocess.run(
        ["ollama", "pull", model_name],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "OLLAMA_HOST": _ollama_base_url().removeprefix("http://")},
    )
    if result.returncode != 0:
        clean_err = _strip_ansi(result.stderr + result.stdout)
        error_line = next(
            (ln for ln in clean_err.splitlines() if ln.startswith("Error:")),
            clean_err,
        )
        raise RuntimeError(
            f"Failed to pull Ollama model '{model_name}': {error_line}"
        )
    logger.info("Successfully pulled model '%s'", model_name)


def ensure_ollama_model(model_name: str) -> None:
    """Make sure *model_name* is available in Ollama, pulling it if necessary."""
    host = _ollama_base_url()
    logger.debug("Using Ollama host: %s", host)
    if not is_ollama_available():
        raise RuntimeError(
            f"Ollama is not reachable at {host}.  "
            "Start it with 'ollama serve' or 'systemctl start ollama', "
            "or set OLLAMA_HOST to the correct address."
        )
    if not ollama_model_exists(model_name):
        ollama_pull(model_name)


# ------------------------------------------------------------------
# Main LLM class
# ------------------------------------------------------------------


class Llm:
    """Unified LLM wrapper for vLLM, Ollama, and Google API models.

    Any model name present in :data:`API_MODELS` is a Google API model.
    Otherwise the *backend* argument selects between ``"vllm"`` (default) and
    ``"ollama"``.
    """

    def __init__(
        self,
        model_name: str,
        *,
        use_subtasks: bool = False,
        think: bool = True,
        backend: str | None = None,
    ) -> None:
        configure_logger(name="llm", filepath=LOG_PATH)
        load_dotenv()

        self.model = model_name
        self.use_subtasks = use_subtasks
        self.is_api_model = model_name in API_MODELS
        self.backend = "google" if self.is_api_model else (backend or default_backend())
        if self.backend not in ("google", *BACKENDS):
            raise ValueError(
                f"Unknown backend {self.backend!r}; choose one of {BACKENDS}."
            )
        # think=True → let the model reason (default); False → disable thinking.
        self.think = think

        if self.is_api_model:
            self._init_api_model(model_name)
        elif self.backend == "ollama":
            self._init_ollama_model(model_name)
        else:
            self._init_vllm_model(model_name)

    # ---- initialisers ------------------------------------------------

    def _init_api_model(self, name: str) -> None:
        cfg = API_MODELS[name]
        api_key = os.getenv("GOOGLE_API_KEY") or ""
        os.environ["GOOGLE_API_KEY"] = api_key

        kwargs: dict = {
            "model": cfg["model_id"],
            "temperature": cfg.get("temperature", 0),
            "max_tokens": None,
            "timeout": None,
        }
        if "top_p" in cfg:
            kwargs["top_p"] = cfg["top_p"]
        if "top_k" in cfg:
            kwargs["top_k"] = cfg["top_k"]

        self.llm = ChatGoogleGenerativeAI(**kwargs)
        self.is_reasoning_model = False
        logger.debug("Initialised Google API model: %s", name)

    def _init_vllm_model(self, name: str) -> None:
        base_url = _vllm_base_url()
        self.client = OpenAI(base_url=base_url, api_key=_vllm_api_key())
        self._check_served(name, base_url)
        # vLLM reasoning is a server-side config (--reasoning-parser); the
        # per-request enable_thinking flag is all we control from here.
        self.is_reasoning_model = False
        logger.debug(
            "Initialised vLLM model: %s (think=%s, base_url: %s)",
            name, self.think, base_url,
        )

    def _check_served(self, name: str, base_url: str) -> None:
        """Verify the vLLM server is reachable and serving *name*."""
        try:
            served = [m.id for m in self.client.models.list().data]
        except Exception as exc:
            raise RuntimeError(
                f"vLLM server not reachable at {base_url}. "
                "Start it with 'vllm serve <model>', or set VLLM_BASE_URL "
                f"to the correct address. ({exc})"
            ) from exc
        if served and name not in served:
            logger.warning(
                "Model %r is not in the vLLM served list %s. "
                "Requests will fail unless the server was launched with this "
                "model (or an alias for it).",
                name, served,
            )

    def _init_ollama_model(self, name: str) -> None:
        ensure_ollama_model(name)
        base_url = _ollama_base_url()
        self.is_reasoning_model = self._probe_reasoning(name)
        if self.is_reasoning_model and not self.think:
            logger.info(
                "Model %s: thinking disabled (think=False). "
                "Responses will be faster but less deliberate.",
                name,
            )
        kind = "reasoning" if self.is_reasoning_model else "standard"
        logger.debug("Initialised Ollama model: %s (%s, host: %s)", name, kind, base_url)

    def _probe_reasoning(self, model_name: str) -> bool:
        """Detect whether an Ollama *model_name* declares the thinking capability."""
        try:
            resp = requests.post(
                f"{_ollama_base_url()}/api/show",
                json={"model": model_name},
                timeout=10,
            )
            resp.raise_for_status()
            capabilities: list[str] = resp.json().get("capabilities", [])
            return "thinking" in capabilities
        except Exception as exc:
            logger.warning(
                "Could not query capabilities for %s: %s. Assuming standard model.",
                model_name, exc,
            )
            return False

    # ---- message conversion -----------------------------------------

    @staticmethod
    def _to_openai_messages(messages: list[BaseMessage]) -> list[dict]:
        """Convert LangChain messages to OpenAI/Ollama chat message dicts."""
        role_map = {"system": "system", "ai": "assistant"}
        return [
            {"role": role_map.get(m.type, "user"), "content": m.content}
            for m in messages
        ]

    def _extra_body(self) -> dict:
        """vLLM-specific request extras.

        The ``enable_thinking`` flag is sent explicitly (True or False) so that
        the reasoning chain is toggled deterministically on hybrid-thinking chat
        templates (Qwen3, Gemma 4). Sending it in both directions is required for
        a controlled thinking-on/off ablation on the same model; templates that
        do not recognise the kwarg simply ignore it.
        """
        return {"chat_template_kwargs": {"enable_thinking": self.think}}

    # ---- LLM calling -------------------------------------------------

    def call_llm(self, messages: list[BaseMessage], max_tokens: int = -1) -> str:
        """Invoke the LLM and return the text response.

        Args:
            messages: The conversation messages to send.
            max_tokens: Maximum tokens to generate.  ``-1`` means unlimited.
                Pass a positive value to cap short free-text responses
                (e.g. subquestions, answers).
        """
        if self.is_api_model:
            return self.llm.invoke(messages).content

        if self.backend == "ollama":
            data = self._ollama_post(self._to_openai_messages(messages), num_predict=max_tokens)
            return data.get("message", {}).get("content", "").strip()

        if _vllm_prefill_suffix():
            return self._vllm_prefill_text(messages, max_tokens)
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=self._to_openai_messages(messages),
            temperature=0,
            max_tokens=None if max_tokens < 0 else max_tokens,
            extra_body=self._extra_body(),
        )
        return (resp.choices[0].message.content or "").strip()

    def _vllm_prefill_prompt(self, messages: list[BaseMessage]) -> str:
        """Render the local chat template and append the answer-channel prefill.

        Without this suffix, channel-header templates (e.g. Muse Glimmer)
        start free-text generation inside the reasoning channel, echoing the
        prompt and eventually hitting the token cap before answering.
        """
        tok_dir = os.environ.get("VLLM_TOKENIZER_DIR", "").strip()
        if not tok_dir:
            raise RuntimeError(
                "VLLM_PREFILL_SUFFIX is set but VLLM_TOKENIZER_DIR is missing; "
                "point it at the local HF snapshot containing the tokenizer."
            )
        tokenizer = _load_hf_tokenizer(tok_dir)
        return tokenizer.apply_chat_template(
            self._to_openai_messages(messages),
            tokenize=False,
            add_generation_prompt=False,
        ) + _vllm_prefill_suffix()

    def _vllm_prefill_text(
        self, messages: list[BaseMessage], max_tokens: int = -1
    ) -> str:
        """Free-text completion through the same answer-channel prefill path."""
        resp = self.client.completions.create(
            model=self.model,
            prompt=self._vllm_prefill_prompt(messages),
            temperature=0,
            max_tokens=None if max_tokens < 0 else max_tokens,
        )
        return (resp.choices[0].text or "").strip()

    def call_llm_with_logprobs(
        self, messages: list[BaseMessage]
    ) -> tuple[str, dict[str, float]]:
        """Invoke the LLM and return (text, logprobs_dict).

        vLLM and Ollama both return per-token logprobs (via the OpenAI-compatible
        response and ``/api/chat`` respectively).  API models return an empty
        logprobs dict.  The dict maps each token (``"1"``-``"5"``) to its
        log-probability; missing tokens get ``-inf``.
        """
        if self.is_api_model:
            return self.call_llm(messages), {}

        if self.backend == "ollama":
            text, logprobs_dict = self._ollama_logprobs(messages)
        else:
            text, logprobs_dict = self._vllm_logprobs(messages)

        prob_dict = {
            k: math.exp(v) if v != float("-inf") else 0.0
            for k, v in logprobs_dict.items()
        }
        logger.debug(
            "Model %s logprobs: %s, probabilities: %s",
            self.model, logprobs_dict, prob_dict,
        )
        return text, logprobs_dict

    # ---- vLLM path ---------------------------------------------------

    def _vllm_logprobs(
        self, messages: list[BaseMessage]
    ) -> tuple[str, dict[str, float]]:
        if _vllm_prefill_suffix():
            return self._vllm_prefill_logprobs(messages)
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=self._to_openai_messages(messages),
            temperature=0,
            max_tokens=2,  # digit + EOS; reasoning chains made parse/extraction diverge
            logprobs=True,
            top_logprobs=20,  # 20 captures all of 1-5 as alternatives
            extra_body=self._extra_body(),
        )
        choice = resp.choices[0]
        text = (choice.message.content or "").strip()

        # OpenAI logprobs come back as pydantic objects; normalise to dicts so
        # _extract_logprobs is a pure, easily-tested function.
        content = []
        lp = getattr(choice, "logprobs", None)
        for tok in (getattr(lp, "content", None) or []):
            content.append(
                {
                    "token": tok.token,
                    "logprob": tok.logprob,
                    "top_logprobs": [
                        {"token": a.token, "logprob": a.logprob}
                        for a in (tok.top_logprobs or [])
                    ],
                }
            )
        return text, self._extract_logprobs(content)

    def _vllm_prefill_logprobs(
        self, messages: list[BaseMessage]
    ) -> tuple[str, dict[str, float]]:
        """Digit-forced completion for templates with an assistant channel header.

        Renders the chat template without a generation prompt, appends the
        answer-channel header from ``VLLM_PREFILL_SUFFIX`` and calls
        ``/v1/completions`` so the first generated token is the acuity digit.
        Logprobs come from that exact token (``logprobs=20``).
        """
        prompt = self._vllm_prefill_prompt(messages)
        resp = self.client.completions.create(
            model=self.model,
            prompt=prompt,
            temperature=0,
            max_tokens=2,  # digit + EOS
            logprobs=20,
        )
        choice = resp.choices[0]
        text = (choice.text or "").strip()
        lp = getattr(choice, "logprobs", None)
        tokens = list(getattr(lp, "tokens", None) or [])
        token_logprobs = list(getattr(lp, "token_logprobs", None) or [])
        top_logprobs = list(getattr(lp, "top_logprobs", None) or [])
        content = []
        for i, token in enumerate(tokens):
            top = top_logprobs[i] if i < len(top_logprobs) else {}
            content.append(
                {
                    "token": token,
                    "logprob": token_logprobs[i] if i < len(token_logprobs) else float("-inf"),
                    "top_logprobs": [
                        {"token": tok, "logprob": val}
                        for tok, val in (top or {}).items()
                    ],
                }
            )
        return text, self._extract_logprobs(content)

    @staticmethod
    def _extract_logprobs(content: list[dict]) -> dict[str, float]:
        """Extract per-acuity-level logprobs from OpenAI ``logprobs.content``.

        *content* is the list of per-token objects::

            [{"token": "3", "logprob": -0.01, "top_logprobs": [...]}, ...]

        The acuity digit is the *last* token in the list that is a bare digit
        1-5.  For a standard model that emits only the digit this is the single
        token; for a reasoning model that emits a chain ending in the answer it
        is the final answer digit.  Its ``top_logprobs`` supply the alternatives
        for the other acuity levels.
        """
        logprobs_dict: dict[str, float] = {
            str(i): float("-inf") for i in range(1, 6)
        }
        acuity_tokens = set(logprobs_dict.keys())

        if not content:
            return logprobs_dict

        answer = content[0]  # digit-forced: first generated token is the prediction
        chosen = answer.get("token", "").strip()
        if chosen in acuity_tokens:
            logprobs_dict[chosen] = answer.get("logprob", float("-inf"))
        for alt in answer.get("top_logprobs", []):
            alt_tok = alt.get("token", "").strip()
            if alt_tok in acuity_tokens:
                logprobs_dict[alt_tok] = alt.get("logprob", float("-inf"))
        return logprobs_dict

    # ---- Ollama path -------------------------------------------------

    def _ollama_logprobs(
        self, messages: list[BaseMessage]
    ) -> tuple[str, dict[str, float]]:
        # Reasoning models need full generation (thinking chain or verbose
        # free-text answer); standard models stop at the single digit token.
        num_predict = -1 if self.is_reasoning_model else 1
        data = self._ollama_post(self._to_openai_messages(messages), num_predict=num_predict)
        text = data.get("message", {}).get("content", "").strip()
        return text, self._extract_logprobs_ollama(data, reasoning=self.is_reasoning_model)

    def _ollama_post(self, ollama_messages: list[dict], *, num_predict: int) -> dict:
        """Send a single request to Ollama's ``/api/chat`` and return the JSON."""
        payload: dict = {
            "model": self.model,
            "messages": ollama_messages,
            "stream": False,
            "keep_alive": "1h",  # keep model in VRAM for the full evaluation run
            "options": {
                "temperature": 0,
                "num_ctx": 4096,  # patient context is ~500 chars; 4096 is ample
                "num_predict": num_predict,
            },
            "logprobs": True,
            "top_logprobs": 20,  # 20 to capture all digit alternatives 1-5
        }
        if self.is_reasoning_model:
            payload["think"] = self.think
        resp = requests.post(f"{_ollama_base_url()}/api/chat", json=payload, timeout=300)
        resp.raise_for_status()
        return resp.json()

    @staticmethod
    def _extract_logprobs_ollama(data: dict, *, reasoning: bool) -> dict[str, float]:
        """Extract per-acuity-level logprobs from an Ollama ``/api/chat`` response.

        Ollama's ``logprobs`` field is a list of per-token objects.  For
        reasoning models the acuity digit is the *last* token; for standard
        models it is the first (and only significant) token.
        """
        logprobs_dict: dict[str, float] = {
            str(i): float("-inf") for i in range(1, 6)
        }
        acuity_tokens = set(logprobs_dict.keys())

        token_list: list[dict] = data.get("logprobs", [])
        if not token_list:
            # Legacy format: top_logprobs is a list of {token: logprob}
            legacy = data.get("top_logprobs", [])
            if legacy:
                entry = legacy[-1] if reasoning else legacy[0]
                for token, lp in entry.items():
                    if token.strip() in acuity_tokens:
                        logprobs_dict[token.strip()] = lp
            return logprobs_dict

        answer_obj = token_list[-1] if reasoning else token_list[0]
        chosen = answer_obj.get("token", "").strip()
        if chosen in acuity_tokens:
            logprobs_dict[chosen] = answer_obj.get("logprob", float("-inf"))
        for alt in answer_obj.get("top_logprobs", []):
            alt_tok = alt.get("token", "").strip()
            if alt_tok in acuity_tokens:
                logprobs_dict[alt_tok] = alt.get("logprob", float("-inf"))
        return logprobs_dict

    # ---- Prompt methods ----------------------------------------------

    # ESI v4 decision algorithm embedded in all prompts.  Defined once here
    # so every method uses identical, authoritative wording.
    _ESI_ALGORITHM = """\
Apply the ESI v4 algorithm in strict order:

STEP 1 — ESI 1 (Immediate): Does the patient require immediate life-saving intervention RIGHT NOW?
  Yes → ESI 1.  Indicators: cardiac/respiratory arrest, apnea, unresponsiveness, no palpable pulse,
  severe respiratory distress, SpO2 < 80%, BP < 70 mmHg systolic with signs of shock,
  active seizure with no recovery, uncontrolled major haemorrhage.

STEP 2 — ESI 2 (Emergent): Is this a high-risk situation, or does the patient have altered mental
  status or severe pain/distress?
  Yes → ESI 2.  Indicators (any ONE suffices):
  • High-risk chief complaint: chest pain (possible ACS), stroke symptoms, severe dyspnoea,
    anaphylaxis, sepsis (suspected), altered mental status / confusion / lethargy / agitation,
    major trauma.
  • Severe pain: pain score ≥ 7/10.
  • Dangerous vital signs (even if not yet ESI 1): HR > 120 or < 50, RR > 24 or < 8,
    SpO2 < 92%, SBP < 90 mmHg, temperature > 40 °C or < 35 °C.

STEP 3 — ESI 3, 4, or 5 (Stable): How many DISTINCT resource categories will this patient need?
  Resources = labs, IV/IM medications, imaging (X-ray, CT, US, MRI), IV fluids, specialist consult,
  simple procedure (sutures, splint, catheter).
  NOT resources = oral medications, prescriptions, phone referrals, simple wound dressings.
  • ≥ 2 resource categories needed → ESI 3
  •   1 resource category needed → ESI 4
  •   0 resources needed         → ESI 5"""

    def predict_acuity(self, context: str) -> tuple[str, dict[str, float]]:
        """Ask the LLM to predict the triage acuity level (1-5).

        Returns:
            (predicted_acuity, logprobs_dict) where predicted_acuity is a
            string "1"-"5" and logprobs_dict maps "1"-"5" to log-probabilities.
        """
        template = """You are a board-certified emergency medicine physician performing triage applying the ESI v4 algorithm. Do NOT reason or explain. Output exactly one digit (1, 2, 3, 4 or 5) and nothing else.

{esi_algorithm}

Patient information:
{{context}}""".format(
            esi_algorithm=self._ESI_ALGORITHM
        )

        prompt = ChatPromptTemplate.from_template(template)
        messages = prompt.format_messages(context=context)

        text, logprobs = self.call_llm_with_logprobs(messages)
        best = max(logprobs, key=logprobs.get) if logprobs else text.strip()
        return (best if best in {"1", "2", "3", "4", "5"} else text.strip()), logprobs

    def get_subquestions(self, context: str) -> list[str]:
        """Generate sub-questions to gather information before predicting acuity.

        Args:
            context: The patient context string.

        Returns:
            A list of up to 3 sub-questions.
        """
        template = """You are a board-certified emergency medicine physician performing triage using the ESI v4 algorithm.

{esi_algorithm}

Given the patient information below, generate up to 3 focused questions whose answers would help you decide between ESI levels (e.g. is this ESI 1 vs 2? ESI 2 vs 3? How many resources will be needed?).
Target the decision points in the algorithm that are most uncertain given what you already know.

Patient information:
{{context}}

Output ONLY the questions, one per line. No numbering, no explanations.""".format(
            esi_algorithm=self._ESI_ALGORITHM
        )

        prompt = ChatPromptTemplate.from_template(template)
        messages = prompt.format_messages(context=context)

        raw = self.call_llm(messages, max_tokens=128)
        subquestions = [q.strip() for q in raw.split("\n") if q.strip()]
        logger.debug("Generated %d subquestions", len(subquestions))
        return subquestions[:3]

    def answer_subquestion(self, question: str, context: str) -> str:
        """Answer a sub-question given the patient context.

        Args:
            question: The sub-question to answer.
            context: The patient context string.

        Returns:
            The answer string.
        """
        template = """You are an emergency medicine specialist. Answer the following question based ONLY on the patient information provided. Be concise and specific.

Patient information:
{context}

Question: {question}

Answer:"""

        prompt = ChatPromptTemplate.from_template(template)
        messages = prompt.format_messages(context=context, question=question)
        return self.call_llm(messages, max_tokens=256)

    def predict_acuity_with_subanswers(
        self, context: str, subquestions: list[str], answers: list[str]
    ) -> tuple[str, dict[str, float]]:
        """Predict acuity given sub-question analysis.

        Args:
            context: The patient context string.
            subquestions: List of sub-questions previously generated.
            answers: List of answers to those sub-questions.

        Returns:
            (predicted_acuity, logprobs_dict)
        """
        qa_pairs = "\n".join(
            f"Q: {q}\nA: {a}" for q, a in zip(subquestions, answers)
        )

        template = """You are a board-certified emergency medicine physician performing triage.

{esi_algorithm}

Patient information:
{{context}}

Clinical analysis (answers to targeted ESI decision-point questions):
{{qa_pairs}}

Applying the ESI v4 algorithm to the patient information and the clinical analysis above,
what is the triage acuity level?
Respond with ONLY a single digit: 1, 2, 3, 4, or 5.""".format(
            esi_algorithm=self._ESI_ALGORITHM
        )

        prompt = ChatPromptTemplate.from_template(template)
        messages = prompt.format_messages(context=context, qa_pairs=qa_pairs)

        text, logprobs = self.call_llm_with_logprobs(messages)
        best = max(logprobs, key=logprobs.get) if logprobs else text.strip()
        return (best if best in {"1", "2", "3", "4", "5"} else text.strip()), logprobs
