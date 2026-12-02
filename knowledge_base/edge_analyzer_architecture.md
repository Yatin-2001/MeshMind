# EdgeAnalyzer Architecture Specification

## Overview
EdgeAnalyzer is an external OpenAI-compatible inference and embedding gateway (`http://<gateway-ip>:8080/v1`) that pools heterogeneous local compute into a single resilient inference mesh. It separates orchestration (owned by MeshMind) from model execution (owned by EdgeAnalyzer).

## Hardware Topology
1. **Desktop Supernode (RTX 3060, 6 GB VRAM)**:
   - Primary role: `mesh/supervisor` and `mesh/analysis` roles.
   - Context window budget: `n_ctx = 8192` tokens using 4-bit quantized GGUF weights (e.g., Qwen2.5-7B-Instruct-Q4_K_M or Llama-3.1-8B-Q4_K_M).
   - Also hosts the locked embedding service at `/v1/embeddings` (`BAAI/bge-small-en-v1.5`) when running in `edge_gateway` mode.
2. **Mobile Worker Node (OnePlus 15, 12 GB unified RAM)**:
   - Primary role: `mesh/worker` for parallel fan-out subagents (`research_agent`, `knowledge_agent`).
   - Context window budget: `n_ctx = 4096` tokens.
   - Hardware-safe turn limit: Every mobile worker turn must remain strictly under 2,200 total tokens (system prompt < 250 tokens, retrieved context <= 3 chunks of 350 chars, web snippets <= 1,200 chars).

## Routing & Privacy Headers
EdgeAnalyzer inspects standard HTTP headers on `/v1/chat/completions`:
- `x-edge-privacy`: `local_only` forces execution strictly on local nodes without cloud fallback.
- `x-edge-agent-role`: `supervisor` routes to the RTX 3060 Supernode; `worker` routes to the Mobile Worker or idle Desktop work-stealing queue.

## Current Limitations & Known Gaps
1. **No Speculative Decoding**: Sequential token generation on the mobile worker limits throughput for structured JSON outputs.
2. **Static Work-Stealing Queue**: Idle desktop GPU capacity is only reclaimed after a fixed 15-second worker timeout rather than dynamic queue-depth telemetry.
3. **Lack of Prefix Caching**: Repeated system prompts across parallel `Send()` branches re-evaluate KV cache from scratch on every turn.
4. **No Adaptive Context Compression**: Long web pages must be hard-truncated at 1,200 characters instead of being distilled by a lightweight extractive filter.
5. **Single-Gateway SPOF**: The gateway process runs as a single FastAPI/uvicorn instance without health-check failover or mDNS service discovery.
