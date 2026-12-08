"""Minimal Server-Sent Events parser (the subset the API sends).

The format: lines of ``field: value``; a blank line ends an event; lines starting with
``:`` are comments (the server's keep-alive pings). ``data`` is JSON in this API.
"""

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SseEvent:
    event: str
    data: Any


def parse_sse(lines: Iterable[str]) -> Iterator[SseEvent]:
    event = "message"  # the SSE default when no `event:` field is sent
    data: list[str] = []
    for raw in lines:
        line = raw.rstrip("\r")
        if not line:  # end of an event
            if data:
                yield SseEvent(event, json.loads("\n".join(data)))
            event, data = "message", []
        elif line.startswith(":"):
            continue  # comment / keep-alive
        else:
            field, _, value = line.partition(":")
            value = value.removeprefix(" ")
            if field == "event":
                event = value
            elif field == "data":
                data.append(value)
    if data:  # stream ended without the final blank line
        yield SseEvent(event, json.loads("\n".join(data)))
