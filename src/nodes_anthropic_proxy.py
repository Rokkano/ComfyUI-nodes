"""
ComfyUI node: Claude via the Claude Code CLI (subscription), no ComfyUI proxy or API key.

Variant of nodes_anthropic.py: ClaudeProxyNode inherits from ClaudeNode
 and only overrides what differs (CLI backend instead of the proxy API).
"""

import asyncio
import dataclasses
import json
import os
import shutil
import tempfile

import numpy as np
from comfy_api.latest import IO, ComfyExtension
from comfy_api_nodes.nodes_anthropic import (
    ANTHROPIC_IMAGE_MAX_PIXELS,
    CLAUDE_MAX_IMAGES,
    ClaudeNode,
    get_number_of_images,
    validate_string,
)
from PIL import Image
from typing_extensions import override

CLAUDE_CODE_MODELS = [
    "opus",
    "sonnet",
    "haiku",
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-5",
    "claude-sonnet-5",
    "claude-sonnet-4-6",
    "claude-haiku-4-5-20251001",
]


def _save_images(image_tensors: list, directory: str) -> list[str]:
    """Write ComfyUI [B,H,W,C] tensors as PNG files and return their paths."""
    paths = []
    for t in image_tensors:
        if t.dim() == 3:
            t = t.unsqueeze(0)
        for frame in t:
            arr = (frame.cpu().numpy().clip(0.0, 1.0) * 255).astype(np.uint8)
            img = Image.fromarray(arr[..., :3])
            if img.width * img.height > ANTHROPIC_IMAGE_MAX_PIXELS:
                scale = (ANTHROPIC_IMAGE_MAX_PIXELS / (img.width * img.height)) ** 0.5
                img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
            path = os.path.join(directory, f"image_{len(paths) + 1}.png")
            img.save(path, format="PNG")
            paths.append(path)
    return paths


class ClaudeProxyNode(ClaudeNode):
    """Generate text via the Claude Code CLI (uses your Claude subscription)."""

    @classmethod
    def define_schema(cls):
        """Define schema for ClaudeProxyNode."""
        parent = super().define_schema()

        inputs = [i for i in parent.inputs if i.id != "model"]
        inputs.insert(1, IO.Combo.Input("model", options=CLAUDE_CODE_MODELS, default="opus"))
        inputs += [
            IO.String.Input(
                "claude_path",
                default="claude",
                optional=True,
                advanced=True,
                tooltip="Path of claude executable (if not in PATH).",
            ),
            IO.Int.Input(
                "timeout_s",
                default=600,
                min=10,
                max=3600,
                optional=True,
                advanced=True,
                tooltip="Timeout in seconds.",
            ),
        ]

        return dataclasses.replace(
            parent,
            node_id="ClaudeProxyNode",
            display_name="Anthropic Claude (Claude Code Proxy)",
            category="partner/text/Anthropic",
            essentials_category=None,
            description="Call the Claude code CLI `claude -p` installed locally. ",
            inputs=inputs,
            # No more ComfyUI proxy call: no auth, no price badge.
            hidden=[],
            is_api_node=False,
            price_badge=None,
        )

    @classmethod
    async def execute(
        cls,
        prompt: str,
        model: str,
        seed: int,
        images: dict | None = None,
        system_prompt: str = "",
        claude_path: str = "claude",
        timeout_s: int = 600,
    ) -> IO.NodeOutput:
        """Execute the node."""
        validate_string(prompt, strip_whitespace=True, min_length=1)

        exe = shutil.which(claude_path or "claude")
        if exe is None:
            raise FileNotFoundError(
                f"Executable '{claude_path}' not found. Install Claude code or add the claude_path."
            )

        image_tensors = [t for t in (images or {}).values() if t is not None]
        if sum(get_number_of_images(t) for t in image_tensors) > CLAUDE_MAX_IMAGES:
            raise ValueError(f"Maximum {CLAUDE_MAX_IMAGES} images reached.")

        # Drop the API key to force subscription auth.
        env = os.environ.copy()
        env.pop("ANTHROPIC_API_KEY", None)
        env.pop("ANTHROPIC_AUTH_TOKEN", None)

        with tempfile.TemporaryDirectory(prefix="comfy_claude_") as workdir:
            full_prompt = prompt
            args = [exe, "-p", "--output-format", "json", "--model", model]

            if image_tensors:
                listing = "\n".join(_save_images(image_tensors, workdir))
                full_prompt = (
                    "The following images are given as context. "
                    f"Open them with the Read tool before answering :\n{listing}\n\n{prompt}"
                )
                args += ["--allowedTools", "Read", "--add-dir", workdir]

            # No shell/write/web access: we only want a plain text call.
            args += ["--disallowedTools", "Bash", "Edit", "Write", "WebFetch", "WebSearch"]

            if system_prompt.strip():
                args += ["--append-system-prompt", system_prompt]

            proc = await asyncio.create_subprocess_exec(
                *args,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=workdir,
                env=env,
            )
            try:
                stdout, stderr = await asyncio.wait_for(
                    proc.communicate(full_prompt.encode("utf-8")), timeout=timeout_s
                )
            except TimeoutError as exc:
                proc.kill()
                await proc.wait()
                raise TimeoutError(f"Claude code timed out in {timeout_s}s.") from exc

        out = stdout.decode("utf-8", errors="replace").strip()
        err = stderr.decode("utf-8", errors="replace").strip()

        if proc.returncode != 0 and not out:
            raise RuntimeError(f"Claude Code returned an error (code {proc.returncode}) : {err or 'no output'}")

        try:
            data = json.loads(out)
        except json.JSONDecodeError:
            return IO.NodeOutput(out or "Empty response from Claude Code.")  # fallback: raw text

        if data.get("is_error"):
            raise RuntimeError(f"Claude Code returned an error : {data.get('result') or err}")

        return IO.NodeOutput(data.get("result") or "Empty response from Claude Code.")


class ClaudeCodeExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [ClaudeProxyNode]


async def comfy_entrypoint() -> ClaudeCodeExtension:  # ruff: ignore[unused-async] (ComfyUI awaits this entrypoint)
    """Comfy entrypoint."""
    return ClaudeCodeExtension()
