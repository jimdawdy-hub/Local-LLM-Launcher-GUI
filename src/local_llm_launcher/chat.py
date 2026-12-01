"""Forward a local engine's OpenAI event stream to the built-in model chat."""
import json

import httpx
from fastapi.responses import StreamingResponse

from .timing import CallTiming


def _line(event):
    return json.dumps(event, ensure_ascii=False) + "\n"


def stream_reply(endpoint, headers, payload, engine, server_id):
    async def events():
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(600, connect=5), trust_env=False) as client:
                if "model" not in payload and engine != "exllamav3":
                    models = await client.get(f"{endpoint}/models", headers=headers)
                    models.raise_for_status()
                    payload["model"] = models.json()["data"][0]["id"]
                timing = CallTiming(payload.get("model") or engine, server_id)
                if engine in ("llamacpp", "ikllama"):
                    payload.update(timings_per_token=True, return_progress=True)
                async with client.stream("POST", f"{endpoint}/chat/completions",
                                         json=payload, headers=headers) as response:
                    response.raise_for_status()
                    finished = False
                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            finished = True
                            break
                        chunk = json.loads(data)
                        if chunk.get("error"):
                            raise ValueError("The engine returned an error while generating.")
                        timing.observe(chunk)
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        choice = choices[0]
                        delta = choice.get("delta") or {}
                        event = {k: delta[k] for k in ("content", "reasoning_content", "reasoning")
                                 if isinstance(delta.get(k), str) and delta[k]}
                        if event:
                            yield _line(event)
                        if choice.get("finish_reason"):
                            finished = True
                    if not finished:
                        raise ValueError("The model connection closed before the answer finished.")
                    timing.finish()
                    yield _line({"done": True})
        except httpx.HTTPStatusError as exc:
            yield _line({"error": f"The engine returned HTTP {exc.response.status_code}."})
        except httpx.HTTPError:
            yield _line({"error": "The model connection failed. Check the server status."})
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            yield _line({"error": str(exc) if type(exc) is ValueError else "Unexpected response from the model."})

    return StreamingResponse(events(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
