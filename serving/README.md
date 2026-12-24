# Local Serving (`serving/`)

Provides local OpenAI-compatible vLLM serving helpers for `PocketRUA` (`Qwen3.5-0.8B / 2B`) checkpoints in non-thinking tool-calling mode.

## Scripts
- `serve_vllm.sh`: Local vLLM serving (`qwen3_xml` parser, `enable_thinking=false`); pass `SPEC_METHOD=none` for standard vLLM serving of `0.8B / 2B / 4B` checkpoints (with `VLLM_USE_FLASHINFER_SAMPLER=0` if system `nvcc` is older than the venv CUDA toolkit).
- `local_gateway.py`: Lightweight local HTTP capture gateway forwarding harness episode requests with deterministic `chat_template_kwargs={"enable_thinking": false}`, `stream=false`, and configurable `temperature` / `top_p`.
