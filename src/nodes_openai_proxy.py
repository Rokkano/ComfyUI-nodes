"""
ComfyUI node: ChatGPT via the OpenAI Codex CLI (subscription), no ComfyUI proxy or API key.

Variant of nodes_openai.py: OpenAIChatProxyNode inherits from OpenAIChatNode
 and only overrides what differs (CLI backend instead of the proxy API).
"""

import asyncio
import base64
import binascii
import dataclasses
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
from comfy_api.latest import IO, ComfyExtension
from comfy_api_nodes.apis.openai import InputFileContent, ModelResponseProperties
from comfy_api_nodes.nodes_openai import (
    SUPPORTED_REASONING_EFFORTS,
    OpenAIChatNode,
    SupportedOpenAIModel,
    get_number_of_images,
    validate_string,
)
from PIL import Image
from typing_extensions import override

CODEX_MODELS = [m.value for m in SupportedOpenAIModel]
OPENAI_MAX_IMAGES = 16


def _save_images(image_tensors: list, directory: str) -> list[str]:
    """Write ComfyUI [B,H,W,C] tensors as PNG files and return their paths."""
    paths = []
    for t in image_tensors:
        if t.dim() == 3:
            t = t.unsqueeze(0)
        for frame in t:
            arr = (frame.cpu().numpy().clip(0.0, 1.0) * 255).astype(np.uint8)
            path = os.path.join(directory, f"image_{len(paths) + 1}.png")
            Image.fromarray(arr[..., :3]).save(path, format="PNG")
            paths.append(path)
    return paths


def _save_files(files: list[InputFileContent], directory: str) -> list[str]:
    """Decode the `data:` URIs of OpenAIInputFiles outputs into real files and return their paths."""
    paths = []
    for i, f in enumerate(files):
        header, sep, payload = (f.file_data or "").partition(",")
        if not sep:
            continue
        try:
            raw = base64.b64decode(payload) if header.endswith(";base64") else payload.encode("utf-8")
        except (binascii.Error, ValueError):
            continue
        path = os.path.join(directory, f"{i + 1}_{os.path.basename(f.filename or 'file')}")
        with open(path, "wb") as fh:
            fh.write(raw)
        paths.append(path)
    return paths


class OpenAIChatProxyNode(OpenAIChatNode):
    """Generate text via the OpenAI Codex CLI (uses your ChatGPT subscription)."""

    @classmethod
    def define_schema(cls):
        """Define schema for OpenAIChatProxyNode."""
        parent = super().define_schema()

        inputs = [i for i in parent.inputs if i.id != "model"]
        inputs.insert(2, IO.Combo.Input("model", options=CODEX_MODELS, default="gpt-5"))
        inputs += [
            IO.String.Input(
                "codex_path",
                default="codex",
                optional=True,
                advanced=True,
                tooltip="Path of codex executable (if not in PATH).",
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
            node_id="OpenAIChatProxyNode",
            display_name="OpenAI ChatGPT (Codex CLI Proxy)",
            category="partner/text/OpenAI",
            essentials_category=None,
            description="Call the OpenAI Codex CLI `codex exec` installed locally.",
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
        persist_context: bool = False,
        model: str = "gpt-5",
        images: object | None = None,
        files: list[InputFileContent] | None = None,
        advanced_options: ModelResponseProperties | None = None,
        codex_path: str = "codex",
        timeout_s: int = 600,
    ) -> IO.NodeOutput:
        """Execute the node."""
        validate_string(prompt, strip_whitespace=True, min_length=1)

        exe = shutil.which(codex_path or "codex")
        if exe is None:
            raise FileNotFoundError(f"Executable '{codex_path}' not found. Install Codex CLI or set codex_path.")

        effort = None
        instructions = ""
        if advanced_options is not None:
            instructions = (advanced_options.instructions or "").strip()
            if advanced_options.reasoning is not None:
                effort = advanced_options.reasoning.effort
                supported = SUPPORTED_REASONING_EFFORTS.get(model)
                if supported is not None and effort not in supported:
                    if not supported:
                        raise ValueError(f"{model} is not a reasoning model; set reasoning_effort to 'default'.")
                    raise ValueError(
                        f"{model} does not support reasoning_effort '{effort}'. "
                        f"Supported: {', '.join(supported)} or 'default'."
                    )

        image_tensors = [images] if images is not None else []
        if sum(get_number_of_images(t) for t in image_tensors) > OPENAI_MAX_IMAGES:
            raise ValueError(f"Maximum {OPENAI_MAX_IMAGES} images reached.")

        # Drop the API keys to force subscription auth.
        env = os.environ.copy()
        env.pop("OPENAI_API_KEY", None)
        env.pop("CODEX_API_KEY", None)

        with tempfile.TemporaryDirectory(prefix="comfy_codex_") as workdir:
            output_file = os.path.join(workdir, "last_message.txt")
            # Read-only sandbox: we only want a plain text call. The prompt is read from stdin.
            args = [
                exe,
                "exec",
                "--model",
                model,
                "--sandbox",
                "read-only",
                "--skip-git-repo-check",
                "--ephemeral",
                "--color",
                "never",
                "--cd",
                workdir,
                "--output-last-message",
                output_file,
            ]
            if effort:
                args += ["-c", f'model_reasoning_effort="{effort}"']

            full_prompt = prompt
            if instructions:
                full_prompt = f"{instructions}\n\n{full_prompt}"

            if image_tensors:
                img_dir = os.path.join(workdir, "images")
                os.mkdir(img_dir)
                # `=` form so the variadic --image option does not swallow other arguments.
                args += [f"--image={p}" for p in _save_images(image_tensors, img_dir)]

            if files:
                files_dir = os.path.join(workdir, "files")
                os.mkdir(files_dir)
                listing = "\n".join(_save_files(files, files_dir))
                if listing:
                    full_prompt = "The following files are given as context. "
                    "Read them before answering:\n{listing}\n\n{full_prompt}"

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
                raise TimeoutError(f"Codex CLI timed out in {timeout_s}s.") from exc

            result = ""
            if await asyncio.to_thread(os.path.exists, output_file):
                result = (await asyncio.to_thread(Path(output_file).read_text, encoding="utf-8")).strip()

        out = stdout.decode("utf-8", errors="replace").strip()
        err = stderr.decode("utf-8", errors="replace").strip()

        if proc.returncode != 0:
            raise RuntimeError(f"Codex CLI returned an error (code {proc.returncode}) : {err or out or 'no output'}")

        return IO.NodeOutput(result or out or "Empty response from Codex CLI.")


class CodexExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [OpenAIChatProxyNode]


async def comfy_entrypoint() -> CodexExtension:  # ruff: ignore[unused-async] (ComfyUI awaits this entrypoint)
    """Comfy entrypoint."""
    return CodexExtension()
