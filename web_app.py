# -*- coding: utf-8 -*-
"""网页版后端：Flask，复用 api_client + pipeline（Kling 4.0 Flash / 11 秒 / 多图参考）。"""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import requests
from flask import Flask, Response, abort, jsonify, request, send_from_directory

import api_client
from pipeline import (
    ACTIVE_STATUSES,
    COMPLETED,
    DOWNLOADING,
    FAILED,
    GENERATING,
    IMAGE_EXTS,
    Job,
    Options,
    READY,
    SKIPPED,
    SUBMITTING,
    UPLOADING,
    WAITING,
    BatchRunner,
)

ROOT = Path(__file__).resolve().parent
CONFIG_FILE = ROOT / "web_config.json"


def _resolve_persist_dir() -> Path:
    """选一个真正可写的持久化目录。
    优先 /data/qindadi（Sealos 挂载的存储卷，重启后保留）；
    若卷没挂好/没写权限，自动降级到 /tmp，保证程序不会因此启动失败。
    降级后重启不保留数据，但至少服务能起来。可用 QINDADI_DATA_DIR 强制指定。"""
    candidates: list[Path] = []
    env = os.environ.get("QINDADI_DATA_DIR")
    if env:
        candidates.append(Path(env))
    candidates.append(Path("/data/qindadi"))
    candidates.append(Path("/tmp/qindadi"))
    for c in candidates:
        try:
            c.mkdir(parents=True, exist_ok=True)
            probe = c / ".writetest"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return c
        except Exception:
            continue
    return ROOT


# 持久化目录：放在 /app 外面。Sealos 每次启动都会 git clone 覆盖整个 /app，
# 如果任务状态/视频存在 /app 下，容器一重启就全没了 → 网页任务卡片消失。
PERSIST_DIR = _resolve_persist_dir()
print(f"[qindadi] persist dir = {PERSIST_DIR}", flush=True)


def _safe_mkdir(p: Path) -> Path:
    try:
        p.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return p


WORKSPACE = _safe_mkdir(PERSIST_DIR / "web_workspace")
DEFAULT_OUTPUT = _safe_mkdir(PERSIST_DIR / "web_output")


def _display_path(p: Path) -> str:
    """展示用路径：把项目根目录名替换为「秦大地AI模型」，避免暴露本地文件夹名。"""
    try:
        return str(Path("秦大地AI模型") / p.relative_to(ROOT))
    except ValueError:
        return str(p)

app = Flask(__name__, static_folder=str(ROOT / "web"), static_url_path="")


@app.after_request
def _no_cache_html(resp):
    """HTML 不缓存，避免浏览器还在用旧的页面布局。"""
    if resp.mimetype == "text/html":
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    return resp

# ---------- 运行时状态（线程安全） ----------
_lock = threading.Lock()
_runner: "BatchRunner | None" = None
_jobs: list[Job] = []
_logs: list[dict] = []
_run_id: str | None = None
_output_dir: Path | None = None
_api_key: str = ""
_paused = False
# 运行状态落盘文件：存到持久目录，容器/进程重启后恢复任务，避免网页上任务卡片消失
STATE_FILE = PERSIST_DIR / "runtime_state.json"
_options: "Options | None" = None


def _log(level: str, msg: str) -> None:
    with _lock:
        _logs.append({"t": datetime.now().strftime("%H:%M:%S"), "level": level, "msg": msg})
        del _logs[:-2000]


def _emit(event: dict) -> None:
    """pipeline 的状态回调。"""
    kind = event.get("type")
    with _lock:
        if kind == "job":
            idx = event.get("index")
            if isinstance(idx, int) and 0 <= idx < len(_jobs):
                job = _jobs[idx]
                for k, v in event.get("fields", {}).items():
                    setattr(job, k, v)
        elif kind == "log":
            _logs.append(
                {
                    "t": datetime.now().strftime("%H:%M:%S"),
                    "level": event.get("level", "info"),
                    "msg": event.get("message", ""),
                }
            )
            del _logs[:-2000]
        elif kind == "finished":
            global _runner
            _runner = None
    _save_state(force=(kind == "finished"))


def _scan_images(folder: Path, include_subdirs: bool) -> list[Path]:
    it = folder.rglob("*") if include_subdirs else folder.glob("*")
    files = [p for p in it if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    files.sort(key=lambda p: str(p).lower())
    return files


def _job_view(job: Job) -> dict:
    out = job.output
    fname = Path(out).name if out else ""
    media = f"/api/media/{_run_id}/{fname}" if (_run_id and fname) else ""
    stream = f"/api/stream/{_run_id}/{job.index}" if _run_id else ""
    return {
        "index": job.index,
        "name": job.path.name,
        "status": job.status,
        "progress": job.progress,
        "task_id": job.task_id or "",
        "note": job.note or "",
        "media": media,
        "stream": stream,
        "video_url": job.video_url or "",
    }


def _stats() -> dict:
    total = len(_jobs)
    done = sum(1 for j in _jobs if j.status in (COMPLETED, SKIPPED))
    failed = sum(1 for j in _jobs if j.status == FAILED)
    running = sum(1 for j in _jobs if j.status in ACTIVE_STATUSES)
    return {"total": total, "running": running, "done": done, "failed": failed}


# ---------- 运行状态持久化（容器重启后自动恢复，避免任务卡片消失） ----------
_RESUMABLE = (WAITING, UPLOADING, SUBMITTING, GENERATING, DOWNLOADING)


def _job_to_dict(job: Job) -> dict:
    return {
        "index": job.index,
        "path": str(job.path),
        "status": job.status,
        "progress": job.progress,
        "task_id": job.task_id,
        "output": job.output,
        "note": job.note,
        "video_url": job.video_url,
    }


def _job_from_dict(d: dict) -> Job:
    return Job(
        index=int(d.get("index", 0)),
        path=Path(d.get("path", "")),
        status=d.get("status", WAITING),
        progress=int(d.get("progress", 0)),
        task_id=d.get("task_id", "") or "",
        output=d.get("output", "") or "",
        note=d.get("note", "") or "",
        video_url=d.get("video_url", "") or "",
    )


def _options_to_dict(opt: "Options | None") -> dict:
    if opt is None:
        return {}
    return {
        "output_dir": str(opt.output_dir),
        "prompt_template": opt.prompt_template,
        "size": opt.size,
        "seconds": opt.seconds,
        "model": opt.model,
        "concurrency": opt.concurrency,
        "poll_interval": opt.poll_interval,
        "skip_existing": opt.skip_existing,
        "delete_source": opt.delete_source,
        "title_api_key": opt.title_api_key,
        "title_prompt": opt.title_prompt,
        "blur_faces": opt.blur_faces,
        "auto_download": opt.auto_download,
    }


def _options_from_dict(d: dict) -> "Options | None":
    if not d:
        return None
    return Options(
        output_dir=Path(d["output_dir"]) if d.get("output_dir") else DEFAULT_OUTPUT,
        prompt_template=d.get("prompt_template", ""),
        size=d.get("size", "9:16"),
        seconds=int(d.get("seconds", 11)),
        model=d.get("model", api_client.KLING_DEFAULT_MODEL),
        concurrency=int(d.get("concurrency", 3)),
        poll_interval=float(d.get("poll_interval", 5)),
        skip_existing=bool(d.get("skip_existing", True)),
        delete_source=bool(d.get("delete_source", True)),
        title_api_key=d.get("title_api_key", ""),
        title_prompt=d.get("title_prompt", ""),
        blur_faces=bool(d.get("blur_faces", False)),
        auto_download=bool(d.get("auto_download", True)),
    )


_last_save_ts = 0.0


def _save_state(force: bool = False) -> None:
    """把当前运行状态写到 runtime_state.json（限流写入，避免高频写盘）。"""
    global _last_save_ts
    now = time.time()
    if not force and now - _last_save_ts < 1.5:
        return
    _last_save_ts = now
    with _lock:
        payload = {
            "run_id": _run_id,
            "output_dir": str(_output_dir) if _output_dir else "",
            "api_key": _api_key,
            "paused": _paused,
            "options": _options_to_dict(_options),
            "jobs": [_job_to_dict(j) for j in _jobs],
        }
    tmp = STATE_FILE.with_suffix(".json.tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(STATE_FILE)
    except OSError:
        pass


def _migrate_legacy() -> None:
    """旧版本把状态/视频存在 /app 下（会被 git clone 清空）。首次启动迁移到持久目录，避免丢数据。"""
    if not STATE_FILE.exists():
        old_state = ROOT / "runtime_state.json"
        if old_state.exists():
            try:
                STATE_FILE.write_text(old_state.read_text(encoding="utf-8"), encoding="utf-8")
            except OSError:
                pass
    old_out = ROOT / "web_output"
    if old_out.is_dir():
        for f in old_out.iterdir():
            if f.is_file() and not (DEFAULT_OUTPUT / f.name).exists():
                try:
                    shutil.copy2(f, DEFAULT_OUTPUT / f.name)
                except OSError:
                    pass


def _load_state() -> None:
    """进程启动时从磁盘恢复上次的运行状态。"""
    _migrate_legacy()
    global _jobs, _run_id, _output_dir, _api_key, _paused, _options
    if not STATE_FILE.exists():
        return
    try:
        payload = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(payload, dict):
        return
    jobs = [_job_from_dict(d) for d in payload.get("jobs", []) if isinstance(d, dict)]
    with _lock:
        _jobs = jobs
        _run_id = payload.get("run_id") or None
        od = payload.get("output_dir") or ""
        _output_dir = Path(od) if od else None
        _api_key = payload.get("api_key", "") or ""
        _paused = bool(payload.get("paused", False))
        _options = _options_from_dict(payload.get("options") or {})
    if jobs:
        _log("info", f"服务重启过，已自动恢复 {len(jobs)} 个任务记录")


def _start_resume() -> None:
    """服务重启后，把未完成的任务接回去继续跑（后台线程，不阻塞 Web 服务）。"""
    global _runner
    with _lock:
        if _runner is not None or not _api_key or _options is None:
            return
        todo = [j for j in _jobs if j.status in _RESUMABLE]
        if not todo:
            return
        jobs_ref = _jobs
        options = _options
        key = _api_key
    api = api_client.VideoApi(token=key, model=options.model, channel="channel1")
    runner = BatchRunner(api, jobs_ref, options, _emit)
    with _lock:
        _runner = runner
    _log("info", f"服务重启过，正在自动接回 {len(todo)} 个未完成任务，继续生成")
    # 还没提交到云端的任务重置为等待中，让工作线程重新跑；
    # 已提交的（有 task_id）保留状态，由 _run_job 自动接回轮询，不重复提交
    for j in todo:
        if not (j.task_id and j.status in (SUBMITTING, GENERATING, DOWNLOADING)):
            runner._update(j, WAITING, progress=0, task_id="", note="服务重启，重新开始生成")
    runner.start()
    while runner.is_running():
        threading.Event().wait(0.5)
    with _lock:
        _runner = None
    _log("info", "恢复任务已结束")


def _kick_runner() -> None:
    """确保有运行中的执行器处理所有未完成任务（找回/追加任务后调用，不阻塞请求）。"""
    global _runner
    with _lock:
        if _runner is not None and _runner.is_running():
            return  # 已有运行中的执行器，其工作线程会自动扫描到新任务
        if not any(j.status in _RESUMABLE for j in _jobs):
            return
        _runner = None  # 清掉可能已结束但未清空的旧引用
    threading.Thread(target=_start_resume, name="resume-kick", daemon=True).start()


# ---------- 配置持久化 ----------
def load_config() -> dict:
    if CONFIG_FILE.exists():
        try:
            return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_config(cfg: dict) -> None:
    CONFIG_FILE.write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# ---------- 路由 ----------
VISIT_LOG = ROOT / "访问记录.log"


def _record_visit() -> None:
    """把每次打开首页的访问写入「访问记录.log」。"""
    try:
        ip = (request.headers.get("X-Forwarded-For") or request.remote_addr or "-")
        ip = ip.split(",")[0].strip()
        ua = request.headers.get("User-Agent", "-")
        with VISIT_LOG.open("a", encoding="utf-8") as f:
            f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S}\t{ip}\t{ua}\n")
    except Exception:  # noqa: BLE001
        pass


@app.get("/")
def index():
    _record_visit()
    return app.send_static_file("index.html")


@app.get("/api/config")
def get_config():
    return jsonify(load_config())


@app.post("/api/config")
def post_config():
    save_config(request.get_json(silent=True) or {})
    return jsonify({"ok": True})


@app.post("/api/test")
def api_test():
    data = request.get_json(silent=True) or {}
    key = (data.get("key") or "").strip()
    if not key:
        return jsonify({"ok": False, "message": "请填写 API Key"}), 400
    try:
        api = api_client.VideoApi(
            token=key, model=api_client.KLING_DEFAULT_MODEL, channel="channel1"
        )
        models = api.list_models()
        return jsonify({"ok": True, "models": models})
    except api_client.ApiError as e:
        return jsonify({"ok": False, "message": e.message}), 500
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "message": str(e)}), 500


@app.post("/api/start")
def api_start():
    global _runner, _jobs, _logs, _run_id, _output_dir, _api_key, _paused

    key = (request.form.get("key") or "").strip()
    prompt = request.form.get("prompt") or ""
    size = request.form.get("size") or "9:16"
    try:
        concurrency = max(1, int(float(request.form.get("concurrency") or 3)))
    except (TypeError, ValueError):
        concurrency = 3
    try:
        poll_interval = max(1.0, float(request.form.get("poll_interval") or 5))
    except (TypeError, ValueError):
        poll_interval = 5.0
    skip_existing = request.form.get("skip_existing") == "1"
    include_subdirs = request.form.get("include_subdirs") == "1"
    out = (request.form.get("output_dir") or "").strip()
    model = api_client.KLING_DEFAULT_MODEL

    if not key:
        return jsonify({"ok": False, "message": "请填写 API Key"}), 400
    if not prompt.strip():
        return jsonify({"ok": False, "message": "请填写提示词"}), 400

    # ---------- 运行中：把新加的图片追加到当前批次 ----------
    with _lock:
        running_runner = _runner
        rid_now = _run_id
        existing_names = {j.path.name for j in _jobs}
    if running_runner is not None and running_runner.is_running():
        inp_now = WORKSPACE / (rid_now or uuid.uuid4().hex[:8]) / "input"
        inp_now.mkdir(parents=True, exist_ok=True)
        added: list[Path] = []
        for f in request.files.getlist("images"):
            name = Path((f.filename or "").replace("\\", "/")).name
            if not name or name in existing_names:
                continue
            target = inp_now / name
            try:
                f.save(target)
            except Exception:
                continue
            existing_names.add(name)
            added.append(target)
        if not added:
            return jsonify({"ok": False, "message": "没有新的图片可追加"}), 400
        with _lock:
            # 再核一次，避免并发请求把同一张图追加两次
            existed = {j.path.name for j in _jobs}
            added = [p for p in added if p.name not in existed]
            if not added:
                return jsonify({"ok": False, "message": "没有新的图片可追加"}), 400
            base = len(_jobs)
            new_jobs = [Job(index=base + i, path=p) for i, p in enumerate(added)]
        # 只通过 runner 追加；_jobs 与 runner.jobs 是同一个列表，不能再 extend 一次
        running_runner.add_jobs(new_jobs)
        _log("info", f"已追加 {len(new_jobs)} 张素材到当前批次")
        _save_state(force=True)
        return jsonify(
            {"ok": True, "run_id": rid_now, "count": len(new_jobs), "appended": True}
        )

    rid = uuid.uuid4().hex[:8]
    run_dir = WORKSPACE / rid
    inp = run_dir / "input"
    inp.mkdir(parents=True, exist_ok=True)

    saved = 0
    for f in request.files.getlist("images"):
        rel = (f.filename or "").replace("\\", "/")
        if not rel or rel.endswith("/"):
            continue
        target = inp / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            f.save(target)
            saved += 1
        except Exception:
            pass
    if saved == 0:
        return jsonify({"ok": False, "message": "没有上传图片"}), 400

    images = _scan_images(inp, include_subdirs)
    if not images:
        return jsonify({"ok": False, "message": "所选素材里没有图片"}), 400

    output_dir = Path(out) if out else DEFAULT_OUTPUT
    output_dir.mkdir(parents=True, exist_ok=True)

    options = Options(
        output_dir=output_dir,
        prompt_template=prompt.strip(),
        size=size,
        seconds=11,
        model=model,
        concurrency=concurrency,
        poll_interval=poll_interval,
        skip_existing=skip_existing,
        delete_source=False,
        title_api_key="",
        title_prompt="",
        blur_faces=False,
        auto_download=False,
    )
    jobs = [Job(index=i, path=p) for i, p in enumerate(images)]

    with _lock:
        _jobs = jobs
        _logs = []
        _run_id = rid
        _output_dir = output_dir
        _api_key = key
        _paused = False
        _options = options
    _log("info", f"已载入 {len(images)} 张素材，开始批量生成 → {_display_path(output_dir)}")
    _save_state(force=True)

    def work() -> None:
        global _runner
        api = api_client.VideoApi(
            token=key, model=model, channel="channel1"
        )
        runner = BatchRunner(api, jobs, options, _emit)
        with _lock:
            _runner = runner
        try:
            runner.start()
            while runner.is_running():
                threading.Event().wait(0.5)
        except Exception as e:  # noqa: BLE001
            _log("error", f"批量任务异常：{e}")
        finally:
            with _lock:
                _runner = None
            _log("info", "批量任务已结束")

    threading.Thread(target=work, daemon=True).start()
    return jsonify({"ok": True, "run_id": rid, "count": len(images)})


@app.post("/api/job/delete")
def api_job_delete():
    """从生成结果里移除一个任务（不删除已输出的视频文件）。"""
    data = request.get_json(silent=True) or {}
    name = (data.get("name") or "").strip()
    if not name:
        return jsonify({"ok": False, "message": "缺少任务名称"}), 400
    with _lock:
        before = len(_jobs)
        _jobs[:] = [j for j in _jobs if j.path.name != name]
        removed = before - len(_jobs)
    if not removed:
        return jsonify({"ok": False, "message": "任务不存在"}), 404
    _log("info", f"已从生成结果移除：{name}")
    return jsonify({"ok": True, "removed": removed})


@app.get("/api/history")
def api_history():
    """扫描输出文件夹里的成片，作为历史生成记录（刷新/重启后依然可见）。"""
    with _lock:
        od = _output_dir or DEFAULT_OUTPUT
    items = []
    if od.exists():
        files = [p for p in od.rglob("*") if p.is_file() and p.suffix.lower() == ".mp4"]
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for p in files[:300]:
            st = p.stat()
            items.append(
                {
                    "name": p.name,
                    "rel": p.relative_to(od).as_posix(),
                    "size": st.st_size,
                    "mtime": int(st.st_mtime),
                }
            )
    return jsonify({"ok": True, "dir": _display_path(od), "items": items})


@app.post("/api/history/delete")
def api_history_delete():
    """删除一条历史成片（同时删除输出文件夹里的文件）。"""
    data = request.get_json(silent=True) or {}
    rel = (data.get("rel") or "").strip()
    if not rel:
        return jsonify({"ok": False, "message": "缺少文件名"}), 400
    with _lock:
        od = _output_dir or DEFAULT_OUTPUT
    target = (od / rel).resolve()
    try:
        target.relative_to(od.resolve())
    except ValueError:
        return jsonify({"ok": False, "message": "非法路径"}), 400
    if not target.is_file():
        return jsonify({"ok": False, "message": "文件不存在"}), 404
    try:
        target.unlink()
    except OSError as e:
        return jsonify({"ok": False, "message": f"删除失败：{e}"}), 500
    _log("info", f"已删除历史成片：{target.name}")
    return jsonify({"ok": True})


@app.get("/api/state")
def api_state():
    with _lock:
        running = _runner is not None
        paused = _paused
        seen_paths = set()
        jobs_view = []
        for j in _jobs:
            if j.path in seen_paths:
                continue
            seen_paths.add(j.path)
            jobs_view.append(_job_view(j))
        stats = _stats()
        logs = list(_logs[-300:])
        rid = _run_id
    return jsonify(
        {
            "running": running,
            "paused": paused,
            "run_id": rid,
            "stats": stats,
            "jobs": jobs_view,
            "logs": logs,
        }
    )


@app.post("/api/pause")
def api_pause():
    global _paused
    with _lock:
        if _runner:
            _runner.pause()
            _paused = True
    return jsonify({"ok": True})


@app.post("/api/resume")
def api_resume():
    global _paused
    with _lock:
        if _runner:
            _runner.resume()
            _paused = False
    return jsonify({"ok": True})


@app.post("/api/stop")
def api_stop():
    with _lock:
        if _runner:
            _runner.stop()
    _log("warn", "已请求停止，进行中的任务完成后结束")
    return jsonify({"ok": True})


@app.post("/api/recover")
def api_recover():
    """手动找回：用中转站日志里的任务号，把消失的任务接回来继续生成。"""
    global _api_key, _options
    data = request.get_json(silent=True) or {}
    task_id = (data.get("task_id") or "").strip()
    name = (data.get("name") or "").strip()
    if not task_id:
        return jsonify({"ok": False, "message": "请填写任务号（从中转站日志里复制）"}), 400
    with _lock:
        key = (data.get("key") or "").strip() or _api_key
        options = _options
        existing = any(j.task_id == task_id for j in _jobs)
    if existing:
        return jsonify({"ok": False, "message": "这个任务号已经在列表里了"}), 400
    if not key:
        cfg = load_config()
        key = (cfg.get("key") or "").strip()
    if not key:
        return jsonify({"ok": False, "message": "请先在页面上方填写并保存 API Key"}), 400
    if options is None:
        options = Options(output_dir=DEFAULT_OUTPUT, prompt_template="", auto_download=False)
    job = Job(
        index=0,
        path=Path(name or task_id),
        status=GENERATING,
        task_id=task_id,
        note="手动找回，接回中",
    )
    with _lock:
        job.index = len(_jobs)
        _api_key = key
        _options = options
        running = _runner
    if running is not None and running.is_running():
        running.add_jobs([job])  # 追加到共享任务列表 + 补足工作线程
        _log("info", f"已找回任务 {task_id}，追加到当前批次继续生成")
    else:
        with _lock:
            _jobs.append(job)
        _kick_runner()
        _log("info", f"已找回任务 {task_id}，正在接回云端继续生成")
    _save_state(force=True)
    return jsonify({"ok": True})


@app.get("/api/stream/<rid>/<int:index>")
def api_stream(rid: str, index: int):
    """代理云端成片到浏览器预览（不落盘），服务端携带 Key 转发，支持 Range 拖动。"""
    with _lock:
        if _run_id != rid or index < 0 or index >= len(_jobs):
            abort(404)
        job = _jobs[index]
        key = _api_key
    if not key or not job.task_id or job.status not in (READY, COMPLETED):
        abort(404)
    url = f"{api_client.KLING_BASE_URL}/v1/videos/{job.task_id}/content"
    headers = {"Authorization": f"Bearer {key}"}
    rng = request.headers.get("Range")
    if rng:
        headers["Range"] = rng
    try:
        resp = requests.get(
            url, headers=headers, stream=True, allow_redirects=True, timeout=(30, 600)
        )
    except requests.RequestException:
        abort(502)
    if resp.status_code not in (200, 206):
        resp.close()
        abort(resp.status_code or 502)

    def generate():
        try:
            for chunk in resp.iter_content(chunk_size=256 * 1024):
                if chunk:
                    yield chunk
        finally:
            resp.close()

    out_headers = {}
    for h in ("Content-Type", "Content-Length", "Content-Range", "Accept-Ranges"):
        v = resp.headers.get(h)
        if v:
            out_headers[h] = v
    return Response(generate(), status=resp.status_code, headers=out_headers)


@app.post("/api/download/<rid>/<int:index>")
def api_download(rid: str, index: int):
    """手动下载：把指定「待下载」任务的视频落到输出文件夹。"""
    with _lock:
        if _run_id != rid or index < 0 or index >= len(_jobs):
            return jsonify({"ok": False, "message": "任务不存在或已被新批次覆盖"}), 404
        job = _jobs[index]
        key = _api_key
        od = _output_dir
    if not key:
        return jsonify({"ok": False, "message": "缺少 API Key"}), 400
    if job.status not in (READY, COMPLETED):
        return jsonify({"ok": False, "message": "该任务尚未生成完成，无法下载"}), 400
    try:
        api = api_client.VideoApi(
            token=key, model=api_client.KLING_DEFAULT_MODEL, channel="channel1"
        )
        url = job.video_url
        if not url and job.task_id:
            try:
                url = api.get_video(job.task_id).get("url", "")
            except api_client.ApiError:
                url = ""
        out = Path(job.output) if job.output else (od or DEFAULT_OUTPUT) / f"{job.path.stem}.mp4"
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            api.download_video(job.task_id, out, url, lambda: False)
        except api_client.ApiError as exc:
            if exc.status != 404:
                raise
            url = api.get_video(job.task_id).get("url", "")
            api.download_video(job.task_id, out, url, lambda: False)
        with _lock:
            job.status = COMPLETED
            job.progress = 100
            job.output = str(out)
            job.note = "已保存到输出文件夹"
            job.video_url = url
        _log("success", f"{job.path.name} 已下载 → {out.name}")
        media = f"/api/media/{rid}/{out.name}"
        return jsonify({"ok": True, "media": media, "name": out.name})
    except api_client.ApiError as e:
        with _lock:
            job.note = "下载失败：" + e.message
        return jsonify({"ok": False, "message": e.message}), 500
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "message": str(e)}), 500


@app.get("/api/media/<rid>/<path:filename>")
def api_media(rid: str, filename: str):
    with _lock:
        od = _output_dir or DEFAULT_OUTPUT
    if not od:
        abort(404)
    return send_from_directory(str(od), filename, as_attachment=False)


# 启动时恢复上次状态（容器重启后任务卡片不消失，并自动接回未完成的云端任务）
_load_state()
threading.Thread(target=_start_resume, name="resume-boot", daemon=True).start()


if __name__ == "__main__":
    import os
    import socket

    # 云端平台会用 PORT 环境变量指定端口，本地默认 5050
    port = int(os.environ.get("PORT", "5050"))
    # 已在运行（开机自启的实例）时不再重复占端口，直接退出
    with socket.socket() as probe:
        probe.settimeout(0.5)
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            print(f"服务已经在运行：http://127.0.0.1:{port}")
            raise SystemExit(0)
    print("=" * 56)
    print("  秦大地AI京东短视频带货（网页版）已启动")
    print(f"  请在浏览器打开：http://127.0.0.1:{port}")
    print("=" * 56)
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
