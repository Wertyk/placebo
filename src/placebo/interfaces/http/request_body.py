"""Stream and bound JSON before validation."""

from fastapi import HTTPException, Request

from placebo.interfaces import strict_json


async def read_json(request: Request, *, limit: int, too_large: str) -> object:
    return strict_json.loads(await read_body(request, limit=limit, too_large=too_large))


async def read_body(request: Request, *, limit: int, too_large: str) -> bytes:
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            length = int(content_length)
        except ValueError:
            raise HTTPException(400, "Invalid Content-Length.") from None
        if length < 0:
            raise HTTPException(400, "Invalid Content-Length.")
        if length > limit:
            raise HTTPException(413, too_large)

    content_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if content_type != "application/json":
        raise HTTPException(415, "Expected application/json.")

    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > limit:
            raise HTTPException(413, too_large)
        body.extend(chunk)
    return bytes(body)
