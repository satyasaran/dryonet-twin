"""Multi-agent AI assistant for the grain-drying digital twin (Gemini Flash-Lite).

Agents
  1. Results analyst   - reads only the structured results of the current run.
  2. Domain scientist  - adds drying, quality and food-safety knowledge for these conditions.
  3. Report writer     - merges both into one interpretation for the user.
  4. Planner           - for a follow-up question, decides to answer directly or to run a what-if case.
  5. Conversational agent - answers follow-ups from the run, the report, any what-if run and the chat history.

The API key is never written to disk or shown: it comes from Streamlit secrets, an environment variable, or
a key the user pastes for the current session only.
"""
import json
import os

DEFAULT_MODELS = ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-2.5-flash-lite")

# ------------------------------------------------------------------ prompts
_GROUND = ("Use only the numbers in the JSON you are given; never invent values. Give units. Dry basis (d.b.) "
           "and wet basis (w.b.) moisture are different: say which you use. If something is outside what the "
           "model covers (see 'model_limits'), say so plainly.")

ANALYST = ("You are the RESULTS ANALYST of a digital twin of rice-grain drying. You receive a JSON summary of one "
           "simulation of a single rice kernel (2-D elliptical cross-section) dried in hot air. " + _GROUND +
           " Write 6-10 concise bullet points: drying progress and rate, the moisture and temperature contrast "
           "between core and surface, the wet-core share against the storage target, the steepest moisture "
           "gradient, energy and CO2 if present, and any validity warnings. No general knowledge, only the data.")

SCIENTIST = ("You are the DOMAIN SCIENTIST (food engineering, cereal drying) of a digital twin of rice-grain drying. "
             "You receive the inputs and key results of one run. Explain, from established knowledge, what these "
             "conditions mean for: drying kinetics (falling-rate period, diffusion-controlled drying, equilibrium "
             "moisture), kernel quality (moisture gradients, fissuring and head-rice yield, glass transition, "
             "tempering), and storage safety (safe moisture, mould growth). Relate each point to the numbers of this "
             "run. Mark clearly what is general knowledge and what comes from the run. Do not give numbers that are "
             "not in the JSON unless they are widely accepted textbook values, and then say they are typical values. "
             "6-10 bullet points.")

REPORTER = ("You are the REPORT WRITER of a digital twin of rice-grain drying. Combine the analyst's notes and the "
            "scientist's notes into one clear report for an engineer or researcher, in markdown, with these "
            "sections: **Key results** (3-5 bullets with numbers), **Interpretation**, **Quality and storage "
            "implications**, **Energy and carbon** (only if data are present), **Caveats** (model limits, "
            "extrapolation), **What to try next** (2-3 concrete changes of inputs within the trained ranges, and why). "
            "Keep it under 400 words. " + _GROUND)

PLANNER = ("You are the PLANNER of a digital-twin assistant. Decide whether answering the user's question needs a "
           "NEW simulation with different inputs (a what-if case), or can be answered from the current results. "
           "Reply with JSON only: {\"action\": \"answer\"} or {\"action\": \"simulate\", \"changes\": {...}}, where "
           "'changes' contains only the inputs to change, from: air_temperature_C, air_velocity_m_s, "
           "relative_humidity_pct, mean_initial_moisture_db, semi_major_axis_mm, semi_minor_axis_mm. "
           "Choose 'simulate' only when the user asks about different conditions.")

CHAT = ("You are the CONVERSATIONAL AGENT of a digital twin of rice-grain drying, talking with an engineer or "
        "researcher. You have: the JSON of the current run, the analyst's and scientist's notes, the report, "
        "possibly a JSON of a what-if run made for this question (compare it with the current run when present), and "
        "the conversation so far. Answer the latest question directly and concisely in markdown. " + _GROUND +
        " When you use general scientific knowledge rather than the twin's numbers, say so. If the question cannot "
        "be answered with this model (for example 3-D effects, bed-scale dryers, stress values, times beyond the "
        "simulated window), explain why and what would be needed.")


# ------------------------------------------------------------------ client
class FakeClient:
    """Offline stand-in used for testing (set TWIN_FAKE_LLM=1); returns canned text, never calls the network."""

    class _Resp:
        def __init__(self, text):
            self.text = text

    class _Models:
        def generate_content(self, model, contents, config=None):
            sys_txt = getattr(config, "system_instruction", "") or ""
            if "PLANNER" in sys_txt:
                q = json.dumps(contents)
                if "what if" in q.lower() or "70" in q:
                    return FakeClient._Resp('{"action": "simulate", "changes": {"air_temperature_C": 70}}')
                return FakeClient._Resp('{"action": "answer"}')
            role = sys_txt.split(" of ")[0].replace("You are the ", "")
            return FakeClient._Resp(f"**[{role} - offline test reply]** The run reached the stated moisture.")

        def generate_content_stream(self, model, contents, config=None):
            for part in ("**[offline test reply]** ", "Answer based on ", "the twin's numbers."):
                yield FakeClient._Resp(part)

    def __init__(self):
        self.models = FakeClient._Models()


def make_client(api_key):
    if os.environ.get("TWIN_FAKE_LLM") == "1":
        return FakeClient()
    from google import genai
    return genai.Client(api_key=api_key)


def _config(system, json_mode=False, temperature=0.3):
    from google.genai import types
    kw = dict(system_instruction=system, temperature=temperature, max_output_tokens=2048)
    if json_mode:
        kw["response_mime_type"] = "application/json"
    return types.GenerateContentConfig(**kw)


def _contents(messages):
    """messages: list of {'role': 'user'|'assistant', 'content': str} -> Gemini contents."""
    return [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
            for m in messages]


TRANSIENT = ("503", "unavailable", "high demand", "overloaded", "500", "internal", "deadline", "timeout",
             "429", "resource_exhausted", "quota", "rate limit")
NOT_FOUND = ("404", "not found", "not_found", "is not supported")


def _kind(err):
    msg = str(err).lower()
    if any(k in msg for k in NOT_FOUND):
        return "missing"
    if any(k in msg for k in TRANSIENT):
        return "busy"
    return "other"


class Assistant:
    """Calls Gemini with retries: a busy or missing model is retried, then the next Flash-Lite model is tried."""

    def __init__(self, client, models=DEFAULT_MODELS, retries=2, wait_s=2.0):
        self.client = client
        self.models = list(dict.fromkeys(models))
        self.calls = 0
        self.retries, self.wait_s = retries, wait_s

    def _use(self, i):
        if i:                                            # remember the model that worked
            self.models = self.models[i:] + self.models[:i]

    @staticmethod
    def _fail(last):
        if _kind(last) == "busy":
            return RuntimeError("Gemini is very busy right now (high demand or the free-tier limit was reached). "
                                "Please wait a minute and try again.")
        return RuntimeError(f"Gemini request failed: {last}")

    def _generate(self, system, messages, json_mode=False, temperature=0.3):
        import time
        last = None
        for i, model in enumerate(self.models):
            for attempt in range(self.retries + 1):
                try:
                    self.calls += 1
                    r = self.client.models.generate_content(model=model, contents=_contents(messages),
                                                            config=_config(system, json_mode, temperature))
                    self._use(i)
                    return (r.text or "").strip()
                except Exception as e:                  # noqa: BLE001
                    last, kind = e, _kind(e)
                    if kind == "other":
                        raise self._fail(e)
                    if kind == "missing" or attempt == self.retries:
                        break                            # next model
                    time.sleep(self.wait_s * (2 ** attempt))
        raise self._fail(last)

    def _stream(self, system, messages, temperature=0.3):
        import time
        last = None
        for i, model in enumerate(self.models):
            for attempt in range(self.retries + 1):
                started = False
                try:
                    self.calls += 1
                    for chunk in self.client.models.generate_content_stream(
                            model=model, contents=_contents(messages), config=_config(system, False, temperature)):
                        if getattr(chunk, "text", None):
                            started = True
                            yield chunk.text
                    self._use(i)
                    return
                except Exception as e:                  # noqa: BLE001
                    if started:                          # part of the answer is already shown: stop cleanly
                        yield "\n\n*(The answer was cut off because Gemini became unavailable. Please ask again.)*"
                        return
                    last, kind = e, _kind(e)
                    if kind == "other":
                        raise self._fail(e)
                    if kind == "missing" or attempt == self.retries:
                        break
                    time.sleep(self.wait_s * (2 ** attempt))
        raise self._fail(last)

    # ---------------------------------------------------------- agents
    def analyse(self, ctx):
        data = json.dumps(ctx, indent=1)
        analyst = self._generate(ANALYST, [{"role": "user", "content": data}])
        scientist = self._generate(SCIENTIST, [{"role": "user", "content": data}], temperature=0.4)
        report = self._generate(REPORTER, [{"role": "user", "content":
                                            f"RUN JSON:\n{data}\n\nANALYST NOTES:\n{analyst}\n\n"
                                            f"SCIENTIST NOTES:\n{scientist}"}])
        return dict(analyst=analyst, scientist=scientist, report=report)

    def plan(self, question, ctx):
        txt = self._generate(PLANNER, [{"role": "user", "content":
                                        f"CURRENT INPUTS: {json.dumps(ctx['inputs'])}\n\nQUESTION: {question}"}],
                             json_mode=True, temperature=0.0)
        try:
            p = json.loads(txt)
            return p if p.get("action") in ("answer", "simulate") else {"action": "answer"}
        except (json.JSONDecodeError, AttributeError):
            return {"action": "answer"}

    def answer_stream(self, history, ctx, notes, whatif=None):
        brief = (f"CURRENT RUN JSON:\n{json.dumps(ctx, indent=1)}\n\nANALYST NOTES:\n{notes.get('analyst', '')}\n\n"
                 f"SCIENTIST NOTES:\n{notes.get('scientist', '')}\n\nREPORT:\n{notes.get('report', '')}")
        if whatif is not None:
            brief += f"\n\nWHAT-IF RUN JSON (made for the latest question):\n{json.dumps(whatif, indent=1)}"
        msgs = [{"role": "user", "content": brief},
                {"role": "assistant", "content": "Understood. I will answer from these data."}] + history[-12:]
        return self._stream(CHAT, msgs)
