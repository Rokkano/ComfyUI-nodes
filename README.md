[![security: bandit](https://img.shields.io/badge/security-bandit-yellow.svg)](https://github.com/PyCQA/bandit)
[![license](https://img.shields.io/pypi/l/ruff.svg)](https://github.com/astral-sh/ruff/blob/main/LICENSE)


# ComfyUI-nodes
A small library containing custom ComfyUI nodes.

### Anthropic Claude (Claude Code Proxy)

`nodes_anthropic_proxy` adds a ComfyUI node that generates text with Claude by calling the locally installed Claude Code CLI (`claude -p`) instead of ComfyUI's partner API proxy. It extends the built-in `ClaudeNode` and reuses its inputs (prompt, images, system prompt, seed). It adds a model selector (`opus`, `sonnet`, `haiku`, or a specific model ID), an optional path to the `claude` executable, and a timeout. Because requests go through your Claude subscription, no API key or ComfyUI credits are needed. Any `ANTHROPIC_API_KEY` or `ANTHROPIC_AUTH_TOKEN` in the environment is ignored. Input images are saved as temporary PNGs, downscaled if they are too large, and read by Claude through the `Read` tool. The CLI runs in a throwaway working directory with shell, file-editing and web tools disabled, so the node only returns plain text.
