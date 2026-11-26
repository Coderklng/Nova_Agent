# Coding Agent API (FastAPI + Pydantic AI)

Containerized FastAPI backend for running **CodingAgent** with multi-modal asset generation (images, video, audio, PPTX), SSE streaming, voice tools (`edge-tts` and `speech_recognition`), and direct file downloads from `generated_assets/`.

## Features

- **Agent Execution & Streaming:** Executes tasks via `CodingAgent` (Pydantic AI + cloud fallback chain) with Server-Sent Events (SSE) streaming support.
- **Automatic Asset Download Links:** Detects files saved under `generated_assets/` and appends download links (`/api/v1/agents/download/<filename>`) to agent responses.
- **Asset Download Endpoints:** Serves generated files safely using FastAPI `FileResponse`, including a `/download/latest` helper and path-validated `/download/{filename}` access.
- **Voice & Media Tooling:** Supports speech synthesis (`edge-tts`), speech input (`speech_recognition` / `PyAudio`), Gradio Spaces integration, `python-pptx`, and `ffmpeg` media handling.
- **Dockerized Deployment:** Ready to run locally or in a container using `Dockerfile` and `docker-compose.yaml` with persistent volume mounting for `generated_assets/`.

## Project Structure

```text
.
├── main.py                  # FastAPI application entry point & router mounting
├── coding_agents.py         # CodingAgent implementation, tools registry & link extractor
├── Dockerfile               # Container image with system & Python dependencies
├── docker-compose.yaml      # Service definition, ports, env_file & volume mount
├── requirements.txt         # Python dependencies
├── .dockerignore            # Build context exclusions
└── generated_assets/        # Output directory for generated media & files