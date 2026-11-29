# -*- coding: utf-8 -*-
"""批量图生视频流水线：并发提交、轮询、自动下载。"""

from __future__ import annotations

import tempfile
import threading
import time
import uuid
import sys
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from api_client import ApiError, Cancelled, VideoApi, ZhipuClient

WAITING = "等待中"
UPLOADING = "上传中"
SUBMITTING = "提交中"
GENERATING = "生成中"
DOWNLOADING = "下载中"
COMPLETED = "已完成"
SKIPPED = "已跳过"
FAILED = "失败"
STOPPED = "已停止"
READY = "待下载"

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
ACTIVE_STATUSES = (UPLOADING, SUBMITTING, GENERATING, DOWNLOADING)
MAX_WAIT_SECONDS = 45 * 60


@dataclass
class Job:
    index: int
    path: Path
    status: str = WAITING
    progress: int = 0
    task_id: str = ""
    output: str = ""
    note: str = ""
    video_url: str = ""


@dataclass
class Options:
    output_dir: Path
    prompt_template: str
    size: str = "9:16"
    seconds: int = 11
    model: str = "kling-v4.0-flash"
    concurrency: int = 10
    poll_interval: float = 4.0
    skip_existing: bool = True
    delete_source: bool = True
    title_api_key: str = ""
    title_prompt: str = ""
    blur_faces: bool = False  # 上传前自动检测并模糊人脸
    auto_download: bool = True  # 生成完成后是否自动下载；False 时标记「待下载」由用户手动触发


class BatchRunner:
    """线程池式的批量执行器，通过 emit 回调把状态推给 UI。"""

    def __init__(
        self,
        api: VideoApi,
        jobs: list[Job],
        options: Options,
        emit: Callable[[dict], None],
    ):
        self.api = api
        self.jobs = jobs
        self.options = options
        self.emit = emit
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self._cooldown_until = 0.0
        self._lock = threading.Lock()
        self._output_lock = threading.Lock()
        self._reserved_outputs: set[str] = set()
        self._finished = False
        self._threads: list[threading.Thread] = []
        self._claimed_ids: set[int] = set()  # 已被工作线程认领的任务 id，避免重复领取
        if options.title_api_key.strip() and options.title_prompt.strip():
            self.titles = ZhipuClient(options.title_api_key)
        else:
            self.titles = None

    # ---------- 控制 ----------

    def start(self) -> None:
        pending = [job for job in self.jobs if job.status == WAITING]
        count = max(1, min(self.options.concurrency, len(pending)))
        self._threads = [
            threading.Thread(target=self._worker, name=f"i2v-{i}", daemon=True)
            for i in range(count)
        ]
        for thread in self._threads:
            thread.start()
        threading.Thread(target=self._join, name="i2v-join", daemon=True).start()

    def pause(self) -> None:
        self.pause_event.set()

    def resume(self) -> None:
        self.pause_event.clear()

    def is_paused(self) -> bool:
        return self.pause_event.is_set()

    def stop(self) -> None:
        self.stop_event.set()
        self.pause_event.clear()

    def is_running(self) -> bool:
        return not self._finished

    def add_jobs(self, new_jobs: list["Job"]) -> None:
        """运行中追加任务：加入队列并补足工作线程。"""
        if not new_jobs:
            return
        with self._lock:
            self.jobs.extend(new_jobs)
            alive = sum(1 for t in self._threads if t.is_alive())
        need = min(self.options.concurrency, len(new_jobs) + alive) - alive
        for i in range(max(0, need)):
            thread = threading.Thread(
                target=self._worker, name=f"i2v-add{i}", daemon=True
            )
            self._threads.append(thread)
            thread.start()

    # ---------- 调度 ----------

    def _join(self) -> None:
        for thread in self._threads:
            thread.join()
        for job in self.jobs:
            if job.status == WAITING:
                self._update(job, STOPPED)
        self._finished = True
        self.emit({"type": "finished"})

    def _worker(self) -> None:
        while not self.stop_event.is_set():
            self._wait_if_paused()
            with self._lock:
                job = None
                for j in self.jobs:
                    if id(j) in self._claimed_ids:
                        continue
                    # 等待中的新任务，或已提交云端、服务重启后需要接回的任务
                    if j.status == WAITING or (
                        j.task_id and j.status in (SUBMITTING, GENERATING, DOWNLOADING)
                    ):
                        job = j
                        break
                if job is not None:
                    self._claimed_ids.add(id(job))  # 用对象 id 认领，不改动任务状态
            if job is None:
                return
            self._run_job(job)

    def _wait_if_paused(self) -> None:
        while self.pause_event.is_set() and not self.stop_event.is_set():
            time.sleep(0.2)

    # ---------- 单个任务 ----------

    def _resume_inflight(self, job: Job) -> None:
        """接回已提交到云端的任务（服务重启后续传）：轮询到完成，再下载或标记待下载。"""
        try:
            detail = self._poll(job, job.task_id)
            self._check_stop()
            try:
                refreshed = self.api.get_video(job.task_id)
                if refreshed.get("url"):
                    detail = refreshed
            except ApiError:
                pass
            out = Path(job.output) if job.output else self._output_path(job.path)
            if not self.options.auto_download:
                self._update(
                    job,
                    READY,
                    progress=100,
                    output=str(out),
                    video_url=detail.get("url", ""),
                    note="生成完成，点击下载",
                )
                self._log("success", f"{job.path.name} 生成完成（重启后自动接回），待下载")
                return
            self._update(job, DOWNLOADING, progress=100, note="服务重启后续传中")
            url = detail.get("url", "")
            try:
                self.api.download_video(
                    job.task_id, out, url, self.stop_event.is_set
                )
            except ApiError as exc:
                if exc.status != 404:
                    raise
                refreshed = self.api.get_video(job.task_id)
                self.api.download_video(
                    job.task_id, out, refreshed.get("url", ""), self.stop_event.is_set
                )
            self._update(
                job, COMPLETED, progress=100, output=str(out),
                note="已保存到输出文件夹（重启后续传）",
            )
            self._log("success", f"{job.path.name} 重启后续传完成 → {out.name}")
        except Cancelled:
            self._update(job, STOPPED, note="已停止")
        except ApiError as exc:
            self._update(job, FAILED, note=exc.message)
            self._log("error", f"{job.path.name} 续传失败：{exc.message}")
        except Exception as exc:  # noqa: BLE001
            self._update(job, FAILED, note=str(exc))
            self._log("error", f"{job.path.name} 续传异常：{exc}")

    def _run_job(self, job: Job) -> None:
        try:
            self._check_stop()
            # 服务重启续传：该任务已提交到云端，直接接回轮询，不重复提交
            if job.task_id and job.status in (SUBMITTING, GENERATING, DOWNLOADING):
                self._resume_inflight(job)
                return
            prompt = build_prompt(job.path, self.options.prompt_template)

            self._wait_if_paused()
            self._update(job, UPLOADING, progress=0, note="")
            prepared, cleanup = job.path, None

            # 人脸模糊：规避肖像权与审核风险
            if self.options.blur_faces:
                blurred = apply_face_blur(prepared)
                if blurred is not None:
                    if cleanup is not None:
                        cleanup.unlink(missing_ok=True)
                    prepared = blurred
                    cleanup = blurred
                    self._log("info", f"{job.path.name} 已自动模糊人脸区域")

            try:
                self._check_stop()
                file_id = self.api.upload_image(prepared)
            finally:
                if cleanup is not None:
                    cleanup.unlink(missing_ok=True)

            # 上传完成后按文件名「编号-文字」生成标题，返回的标题用于命名成片
            self._check_stop()
            self._update(job, UPLOADING, progress=0, note="生成标题中")
            title = self._make_title(job)
            output = self._output_path(job.path, title)
            if self.options.skip_existing and output.exists():
                self._update(
                    job, SKIPPED, progress=100, output=str(output), note="成片已存在，已跳过"
                )
                self._log("info", f"{job.path.name} 已有成片，跳过")
                return

            self._check_stop()
            self._update(job, SUBMITTING, progress=1, note="")
            video_id = self._submit(prompt, file_id)
            self._log("info", f"{job.path.name} 已提交，任务号：{video_id}")
            self._update(job, GENERATING, task_id=video_id, progress=2)

            detail = self._poll(job, video_id)
            self._check_stop()

            try:
                refreshed = self.api.get_video(video_id)
                if refreshed.get("url"):
                    detail = refreshed
            except ApiError:
                pass

            # 手动下载模式：不自动落盘，标记为「待下载」，等用户在界面点击下载
            if not self.options.auto_download:
                self._update(
                    job, READY, progress=100,
                    output=str(output),
                    video_url=detail.get("url", ""),
                    note="生成完成，点击下载",
                )
                self._log("success", f"{job.path.name} 生成完成，待手动下载")
                return

            self._update(job, DOWNLOADING, progress=100, note="")
            try:
                self.api.download_video(
                    video_id,
                    output,
                    detail.get("url", ""),
                    self.stop_event.is_set,
                )
            except ApiError as exc:
                if exc.status != 404:
                    raise
                # 下载地址偶尔失效，重新查一次最新地址再下
                refreshed = self.api.get_video(video_id)
                self.api.download_video(
                    video_id,
                    output,
                    refreshed.get("url", ""),
                    self.stop_event.is_set,
                )
            note = "已保存到输出文件夹"
            if self.options.delete_source:
                try:
                    job.path.unlink()
                    note = "已保存，原图已删除"
                except OSError as exc:
                    note = "已保存，原图删除失败"
                    self._log("warn", f"{job.path.name} 已生成，但原图删除失败：{exc}")
            self._update(
                job, COMPLETED, progress=100, output=str(output), note=note
            )
            self._log("success", f"{job.path.name} 生成完成 → {output.name}")

        except Cancelled:
            self._update(job, STOPPED, note="已停止")
        except ApiError as exc:
            note = exc.message
            tid = getattr(job, "task_id", "") or ""
            if tid and str(exc.status) in ("401", "403"):
                note = f"{note}（任务号 {tid}）"
            if _is_moderation_error(exc.message):
                note = self._drop_rejected(job)
            self._update(job, FAILED, note=note)
            self._log("error", f"{job.path.name} 失败：{exc.message}")

        except Exception as exc:  # noqa: BLE001
            self._update(job, FAILED, note=str(exc))
            self._log("error", f"{job.path.name} 异常：{exc}")

    def _submit(self, prompt: str, file_id: str) -> str:
        attempts = 0
        while True:
            self._check_stop()
            self._respect_cooldown()
            try:
                data = self.api.create_video(
                    prompt=prompt,
                    size=self.options.size,
                    seconds=self.options.seconds,
                    image_ids=[file_id],
                    model=self.options.model,
                )
                return str(data["id"])
            except ApiError as exc:
                attempts += 1
                message = exc.message
                lower_message = message.lower()
                queue_full = (
                    "队列已满" in message
                    or "queue full" in lower_message
                    or "queue is full" in lower_message
                )
                if queue_full:
                    wait = min(120, max(5, (exc.retry_after_ms or 60000) / 1000.0))
                    self._set_cooldown(wait)
                    self._log("warn", f"视频队列已满，{int(wait)} 秒后继续重试，任务不会判失败")
                    self._sleep(wait)
                    continue
                if exc.status == 409 and exc.retryable:
                    wait = (exc.retry_after_ms or 60000) / 1000.0
                    self._log("warn", f"生成名额已满，{int(wait)} 秒后重新提交")
                    self._sleep(wait)
                    continue
                if exc.status == 429:
                    if "额度" in message and "用完" in message:
                        raise
                    wait = min(120, max(15, (exc.retry_after_ms or 15000) / 1000.0))
                    self._set_cooldown(wait)
                    self._log("warn", f"触发并发限制，{int(wait)} 秒后继续重试")
                    self._sleep(wait)
                    continue
                if 500 <= exc.status < 600 and attempts <= 3:
                    self._sleep(5 * attempts)
                    continue
                raise

    def _poll(self, job: Job, video_id: str) -> dict:
        deadline = time.time() + MAX_WAIT_SECONDS
        not_found = 0
        while True:
            self._check_stop()
            try:
                detail = self.api.get_video(video_id)
            except ApiError as exc:
                # 刚提交的任务偶尔会短暂 404，重试几次再判定失败
                if exc.status == 404 and not_found < 6:
                    not_found += 1
                    self._sleep(self.options.poll_interval)
                    continue
                if exc.status == 429 or 500 <= exc.status < 600:
                    self._sleep(self.options.poll_interval)
                    continue
                raise
            status = str(detail.get("status", "")).lower()
            progress = detail.get("progress")
            if isinstance(progress, (int, float)):
                value = int(max(0, min(100, progress)))
                if value != job.progress:
                    self._update(job, progress=value)
            if status == "completed":
                return detail
            if status == "failed":
                error = detail.get("error") or {}
                message = (
                    error.get("message") if isinstance(error, dict) else None
                ) or "任务生成失败"
                self._log(
                    "error",
                    f"{job.path.name} 云端返回失败详情：{json.dumps(detail, ensure_ascii=False)[:600]}",
                )
                raise ApiError(0, str(message))
            if status in ("queued", "pending"):
                if job.note != "云端排队中":
                    self._update(job, note="云端排队中")
            elif status == "in_progress" and job.note == "云端排队中":
                self._update(job, note="")
            if status not in ("queued", "pending", "in_progress", ""):
                self._log("warn", f"未知状态 {status}，继续等待")
            if time.time() > deadline:
                raise ApiError(0, "等待超时（45 分钟）")
            self._sleep(self.options.poll_interval)

    def _make_title(self, job: Job) -> str:
        """文件名拆出「编号-文字」，交给智谱生成标题；没有编号则跳过。"""
        if self.titles is None:
            return ""
        number, text, composed = split_image_title(job.path.stem)
        if not composed:
            self._log("info", f"{job.path.name} 文件名没有“编号-文字”，跳过标题生成")
            return ""
        try:
            raw = self.titles.make_title(self.options.title_prompt, composed)
        except ApiError as exc:
            self._log("warn", f"{job.path.name} 标题生成失败，改用文件名：{exc.message}")
            return f"{number}-{text}"
        title = sanitize_filename(raw)
        if not title:
            self._log("warn", f"{job.path.name} 标题为空，改用文件名")
            return f"{number}-{text}"
        if title.startswith(f"{number}-"):
            self._log("info", f"{job.path.name} 标题：{title}")
            return title
        final = f"{number}-{title}"
        self._log("info", f"{job.path.name} 标题：{final}")
        return final

    def _drop_rejected(self, job: Job) -> str:
        """内容未通过审核：删除该商品图，队列自动继续下一张。"""
        try:
            job.path.unlink()
        except OSError as exc:
            self._log("warn", f"{job.path.name} 未通过审核，原图删除失败：{exc}")
            return "内容未通过审核，原图删除失败"
        self._log("warn", f"{job.path.name} 未通过审核，已删除原图")
        return "内容未通过审核，已删除原图"

    def _output_path(self, image: Path, title: str = "") -> Path:
        folder = Path(self.options.output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        stem = title or image.stem
        base = folder / f"{stem}.mp4"
        with self._output_lock:
            if self.options.skip_existing and base.exists():
                return base
            candidate = base
            index = 2
            while candidate.exists() or str(candidate) in self._reserved_outputs:
                candidate = folder / f"{stem}_{index}.mp4"
                index += 1
            self._reserved_outputs.add(str(candidate))
            return candidate

    # ---------- 小工具 ----------

    def _update(self, job: Job, status: Optional[str] = None, **fields) -> None:
        if status:
            job.status = status
        for key, value in fields.items():
            setattr(job, key, value)
        self.emit(
            {
                "type": "job",
                "index": job.index,
                "fields": {
                    "status": job.status,
                    "progress": job.progress,
                    "task_id": job.task_id,
                    "output": job.output,
                    "note": job.note,
                    "video_url": job.video_url,
                },
            }
        )

    def _log(self, level: str, message: str) -> None:
        self.emit({"type": "log", "level": level, "message": message})

    def _check_stop(self) -> None:
        if self.stop_event.is_set():
            raise Cancelled()

    def _sleep(self, seconds: float) -> None:
        end = time.time() + max(0.0, seconds)
        while time.time() < end:
            self._check_stop()
            time.sleep(0.2)

    def _set_cooldown(self, seconds: float) -> None:
        with self._lock:
            self._cooldown_until = max(self._cooldown_until, time.time() + seconds)

    def _respect_cooldown(self) -> None:
        while True:
            with self._lock:
                remaining = self._cooldown_until - time.time()
            if remaining <= 0:
                return
            self._sleep(min(remaining, 5))


def _is_moderation_error(message: str) -> bool:
    """接口返回的失败原因是否属于内容未通过审核。"""
    text = str(message or "")
    return any(word in text for word in ("审核", "违规", "敏感"))


def split_image_title(stem: str) -> tuple[str, str, str]:
    """拆文件名：返回（编号, 文字标题, 编号-文字）；没有“-”或编号时返回空。"""
    for sep in ("-", "－"):
        if sep in stem:
            left, right = stem.split(sep, 1)
            number = "".join(ch for ch in left if ch.isdigit())
            text = " ".join(right.split())
            if number and text:
                return number, text, f"{number}-{text}"
    return "", "", ""


def sanitize_filename(text: str, limit: int = 40) -> str:
    """把模型输出清理成可用的文件名：取第一行、去非法字符和首尾标点。"""
    line = next((item.strip() for item in str(text).splitlines() if item.strip()), "")
    cleaned = "".join(ch for ch in line if ch not in '\\/:*?"<>|')
    cleaned = cleaned.strip().strip("。．.!！?？,，、;；:：\"'“”‘’《》【】[]（）()")
    cleaned = " ".join(cleaned.split())
    return cleaned[:limit].strip()


def build_prompt(image: Path, template: str) -> str:
    """同名 .txt 优先作为该图的提示词；否则替换模板里的 {filename}。"""
    sidecar = image.with_suffix(".txt")
    if sidecar.is_file():
        try:
            text = sidecar.read_text(encoding="utf-8").strip()
        except OSError:
            text = ""
        if text:
            return text
    name = image.stem
    return template.replace("{filename}", name).replace("{文件名}", name)


def _find_face_model() -> Optional[Path]:
    """定位 YuNet 人脸检测模型文件。

    单文件 exe 模式下资源被解压到 sys._MEIPASS，优先从那里取；
    单目录 / 源码模式下从程序所在目录取。
    OpenCV DNN 加载器不支持含中文的路径，若路径含非 ASCII 字符，
    会把模型复制到系统临时目录（ASCII 路径）后再返回。
    """
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        candidates = []
        if meipass:
            candidates.append(Path(meipass) / "assets" / "face_detection_yunet.onnx")
        candidates.append(Path(sys.executable).resolve().parent / "assets" / "face_detection_yunet.onnx")
    else:
        candidates = [Path(__file__).resolve().parent / "assets" / "face_detection_yunet.onnx"]

    candidate = next((p for p in candidates if p.is_file()), None)
    if candidate is None:
        return None
    try:
        str(candidate).encode("ascii")
        return candidate
    except UnicodeEncodeError:
        cached = Path(tempfile.gettempdir()) / "i2v_yunet_model.onnx"
        if not cached.is_file() or cached.stat().st_size != candidate.stat().st_size:
            import shutil

            shutil.copy2(candidate, cached)
        return cached


def apply_face_blur(image_path: Path) -> Optional[Path]:
    """检测并模糊图片中的人脸，返回新临时文件路径；无人脸或失败返回 None。

    使用 OpenCV YuNet（DNN）人脸检测器，对检测到的人脸区域做强力高斯模糊。
    路径含中文时用 imdecode/imencode 处理，避免 cv2.imread 乱码。
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None

    model = _find_face_model()
    if model is None:
        return None

    try:
        data = np.fromfile(str(image_path), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None
    if img is None:
        return None

    height, width = img.shape[:2]
    try:
        detector = cv2.FaceDetectorYN_create(
            model=str(model),
            config="",
            input_size=(width, height),
            score_threshold=0.85,
            nms_threshold=0.3,
            top_k=5000,
            backend_id=cv2.dnn.DNN_BACKEND_OPENCV,
            target_id=cv2.dnn.DNN_TARGET_CPU,
        )
        _, faces = detector.detect(img)
    except Exception:
        return None

    if faces is None or len(faces) == 0:
        return None

    for face in faces:
        x, y, w, h = face[0], face[1], face[2], face[3]
        if w <= 0 or h <= 0:
            continue
        # 向外扩张边界，确保整个人脸（含头发边缘）都被覆盖
        pad = int(max(w, h) * 0.4)
        x1 = max(0, int(x) - pad)
        y1 = max(0, int(y) - pad)
        x2 = min(width, int(x + w) + pad)
        y2 = min(height, int(y + h) + pad)
        region = img[y1:y2, x1:x2]
        if region.size == 0:
            continue
        # 核大小取区域长边的 80% 以上，保证完全不可识别
        k = max(51, int(max(x2 - x1, y2 - y1) * 0.8))
        if k % 2 == 0:
            k += 1
        img[y1:y2, x1:x2] = cv2.GaussianBlur(region, (k, k), 0)

    out = Path(tempfile.gettempdir()) / f"i2v_face_{uuid.uuid4().hex}.jpg"
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        return None
    buf.tofile(str(out))
    return out

