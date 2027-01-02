"""Terra's direct macOS actions. No foreground fallback."""
import asyncio
import json
import time

from ..types import ActionCommand, ActionResult


def window_targets() -> str:
    """On-demand list in front-to-back order, using macOS points."""
    from ..script_lib.window_hands import windows

    return json.dumps([
        [w["id"], w["app"], w["title"][:80], *(w["bounds"][k] for k in ("X", "Y", "Width", "Height"))]
        for w in windows()
    ], ensure_ascii=False)


def _dispatch(args: dict) -> None:
    from ..script_lib.window_hands import window

    # JSON commands can bypass the line parser. Never resolve a name here.
    if type(args.get("id")) is not int or args["id"] <= 0:
        raise ValueError("Expected a positive window ID")
    target = window(args["id"])
    if args["op"] == "click" and all(type(args.get(k)) is int for k in ("x", "y")):
        target.click(args["x"], args["y"])
    elif args["op"] == "key" and isinstance(args.get("combo"), str):
        target.key(args["combo"])
    else:
        raise ValueError("Expected window ID click X Y or window ID key COMBO")


async def execute_window(cmd: ActionCommand, *, dry_run: bool = False) -> ActionResult:
    if dry_run:
        return ActionResult(cmd, simulated=True)
    start = time.monotonic()
    error = None
    try:
        await asyncio.to_thread(_dispatch, cmd.args)
    except Exception as exc:
        error = str(exc) or type(exc).__name__
    return ActionResult(cmd, ok=error is None, error=error, elapsed_ms=(time.monotonic() - start) * 1000)
