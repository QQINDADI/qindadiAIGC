# -*- coding: utf-8 -*-
"""网页版后端：Flask，复用 api_client + pipeline（Kling 4.0 Flash / 11 秒 / 多图参考）。"""
from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime
from pathlib import Path

import requests
from flask import Flask, Response, abort, jsonify, request, send_from_directory

import api_client
from pipeline import (
    ACTIVE_STATUSES,
    COMPLETED,
    FAILED,
    IMAGE_EXTS,
    Job,
    Options,
    READY,
    SKIPPED,
    BatchRunner,
)

ROOT = Path(__file__).resolve().parent
CONFIG_FILE = ROOT / "web_config.json"
WORKSPACE = ROOT / "web_workspace"
WORKSPACE.mkdir(exist_ok=True)
DEFAULT_OUTPUT = ROOT / "web_output"
DEFAULT_OUTPUT.mkdir(exist_ok=True)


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
    _log("info", f"已载入 {len(images)} 张素材，开始批量生成 → {_display_path(output_dir)}")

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
