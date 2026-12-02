"""Docker-only execution with bounded IO and no host mounts or credentials."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from pathlib import Path
from time import monotonic
from uuid import uuid4

from src.experiments.schemas import FitPredictOutput, PredictionOutput
from src.services.observability import log_external

logger = logging.getLogger(__name__)


WRAPPER_SINGLE = (Path(__file__).parent / "sandbox" / "predict_single.py").read_text()


WRAPPER_SPLIT = (Path(__file__).parent / "sandbox" / "fit_predict_split.py").read_text()

WRAPPER = WRAPPER_SINGLE

MAX_OUTPUT = 256_000

# Image config

SANDBOX_IMAGES_BY_PROFILE = {
    "cpu_stdlib": "python:3.12-slim",
    "cpu_ml": "axiom-ml-sandbox:latest",
}


class SandboxError(RuntimeError):
    pass


class DockerRunner:
    def __init__(self, image: str | None = None, runtime_profile: str = "cpu_stdlib"):
        self.image = image or SANDBOX_IMAGES_BY_PROFILE[runtime_profile]
        self.runtime_profile = runtime_profile

    async def resolve_image(self) -> str:
        process = await asyncio.create_subprocess_exec(
            "docker",
            "image",
            "inspect",
            "--format",
            "{{.Id}}",
            self.image,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, _ = await asyncio.wait_for(process.communicate(), 15)
        except BaseException:
            if process.returncode is None:
                process.kill()
            await process.wait()
            raise
        resolved = stdout.decode().strip()
        if process.returncode or not re.fullmatch(r"sha256:[a-f0-9]{64}", resolved):
            raise SandboxError("Configured Docker image is unavailable; pull it before starting the worker")
        return resolved

    def command(self, name: str, image_id: str, seconds: int) -> list[str]:
        if not re.fullmatch(r"sha256:[a-f0-9]{64}", image_id):
            raise ValueError("Runner requires an immutable Docker image ID")
        mem = "512m" if self.runtime_profile == "cpu_ml" else "256m"
        return [
            "docker",
            "run",
            "--rm",
            "--pull=never",
            "--name",
            name,
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--user=65534:65534",
            "--env=OMP_NUM_THREADS=1",
            "--env=OPENBLAS_NUM_THREADS=1",
            "--env=MKL_NUM_THREADS=1",
            "--env=NUMEXPR_NUM_THREADS=1",
            "--cpus=1",
            f"--memory={mem}",
            f"--memory-swap={mem}",
            "--pids-limit=32",
            "--ulimit",
            "nofile=64:64",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=16m",
            "--log-driver=none",
            "--entrypoint=timeout",
            "-i",
            image_id,
            "--signal=KILL",
            str(seconds),
            "python",
            "-I",
            "-B",
            "-c",
            WRAPPER_SPLIT if self.runtime_profile == "cpu_ml" else WRAPPER_SINGLE,
        ]

    async def run(
        self,
        *,
        code: str,
        train_x: list,
        train_y: list,
        eval_x: list,
        seed: int,
        image_id: str,
        timeout_seconds: int,
        fit_timeout: int | None = None,
        predict_timeout: int | None = None,
        probe_budget: float | None = None,
    ) -> dict:
        started = monotonic()
        name = f"axiom-experiment-{uuid4().hex}"
        is_split_runner = self.runtime_profile == "cpu_ml"

        if is_split_runner:
            fit_timeout_seconds = fit_timeout or 60
            predict_timeout_seconds = predict_timeout or 30
            probe_timeout_seconds = probe_budget or 15.0
            container_timeout = int(fit_timeout_seconds + predict_timeout_seconds + probe_timeout_seconds + 10)
            payload_dict = {
                "code": code,
                "train_x": train_x,
                "train_y": train_y,
                "eval_x": eval_x,
                "seed": seed,
                "fit_timeout": fit_timeout_seconds,
                "predict_timeout": predict_timeout_seconds,
                "probe_budget": probe_timeout_seconds,
            }
        else:
            probe_timeout_seconds = probe_budget or min(15.0, max(5.0, float(timeout_seconds) / 2.0))
            container_timeout = int(timeout_seconds + probe_timeout_seconds + 5)
            payload_dict = {
                "code": code,
                "train_x": train_x,
                "train_y": train_y,
                "eval_x": eval_x,
                "seed": seed,
                "timeout_seconds": timeout_seconds,
                "probe_budget": probe_timeout_seconds,
            }

        payload = json.dumps(payload_dict, allow_nan=False).encode()
        process = await asyncio.create_subprocess_exec(
            *self.command(name, image_id, container_timeout),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        async def read_bounded(stream):
            chunks, size = [], 0
            while chunk := await stream.read(8192):
                size += len(chunk)
                if size > MAX_OUTPUT:
                    raise SandboxError("Container output exceeded the limit")
                chunks.append(chunk)
            return b"".join(chunks)

        async def send():
            try:
                process.stdin.write(payload)
                await process.stdin.drain()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                process.stdin.close()

        tasks = [
            asyncio.create_task(send()),
            asyncio.create_task(read_bounded(process.stdout)),
            asyncio.create_task(read_bounded(process.stderr)),
            asyncio.create_task(process.wait()),
        ]
        try:
            _, stdout, stderr, returncode = await asyncio.wait_for(
                asyncio.gather(*tasks),
                container_timeout + 10,
            )
            if returncode:
                err_text = stderr.decode(errors="replace")[-4000:]
                if "Protocol violation" in err_text:
                    return {
                        "predictions": [],
                        "stderr": err_text,
                        "duration_seconds": round(monotonic() - started, 3),
                        "protocol_status": "violated",
                        "protocol_reason": err_text.strip(),
                    }
                raise SandboxError(f"Container exit {returncode}: {err_text}")
            output_cls = FitPredictOutput if is_split_runner else PredictionOutput
            parsed = output_cls.model_validate_json(stdout)
            duration = (
                parsed.duration_seconds if parsed.duration_seconds is not None else round(monotonic() - started, 3)
            )
            log_external("docker", "run", status="ok", latency_ms=duration * 1000, seed=seed)
            result = {
                "predictions": parsed.predictions,
                "stderr": stderr.decode(errors="replace")[-4000:],
                "duration_seconds": duration,
                "protocol_status": parsed.protocol_status,
                "protocol_reason": parsed.protocol_reason,
            }
            if is_split_runner:
                result["fit_seconds"] = parsed.fit_seconds
                result["predict_seconds"] = parsed.predict_seconds
                result["fitted_model_classes"] = list(parsed.fitted_model_classes)
            return result
        except TimeoutError as exc:
            latency_ms = (monotonic() - started) * 1000
            log_external("docker", "run", status="timeout", latency_ms=latency_ms, seed=seed)
            logger.warning("Docker execution timed out seed=%s timeout=%ds", seed, timeout_seconds)
            raise SandboxError("Container exceeded the execution deadline") from exc
        except Exception as exc:
            latency_ms = (monotonic() - started) * 1000
            log_external(
                "docker", "run", status="error", latency_ms=latency_ms, seed=seed, error_type=type(exc).__name__
            )
            logger.warning("Docker execution failed seed=%s error=%s", seed, type(exc).__name__)
            raise
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            if process.returncode is None:
                process.kill()
            await asyncio.gather(*tasks, return_exceptions=True)
            # Drain residual pipe buffers after killing the CLI. wait() alone
            # can deadlock when a flood filled the StreamReader buffers.
            await process.communicate()
            # Killing the Docker CLI alone does not kill its container.
            cleanup = await asyncio.create_subprocess_exec(
                "docker", "rm", "-f", name, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL
            )
            try:
                await asyncio.wait_for(cleanup.wait(), 10)
            except TimeoutError:
                cleanup.kill()
                await cleanup.wait()
