# -*- coding: utf-8 -*-
"""Kling（fast.openpix.cc）图生视频与智谱标题生成 API 客户端。"""

from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
from typing import Callable, Optional

import requests

KLING_BASE_URL = "https://fast.openpix.cc"
# 通道与可灵站点地址的映射（当前仅保留通道1）
KLING_CHANNELS = {
    "channel1": KLING_BASE_URL,
}
KLING_DEFAULT_MODEL = "kling-v4.0-flash"
# 多图参考模式下，各型号允许的时长与是否支持原声（Flash 多图参考固定 11 秒）
KLING_CAPABILITIES = {
    "kling-v4.0-flash": {"audio": True, "seconds": (11,)},
}
RATIO_OPTIONS = ("9:16", "16:9", "1:1")
ZHIPU_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"


class ApiError(Exception):
    """接口返回的错误。"""

    def __init__(
        self,
        status: int,
        message: str,
        retryable: bool = False,
        retry_after_ms: Optional[int] = None,
    ):
        super().__init__(message)
        self.status = status
        self.message = message
        self.retryable = retryable
        self.retry_after_ms = retry_after_ms


class Cancelled(Exception):
    """用户主动停止。"""


def normalize_token(value: str) -> str:
    token = (value or "").strip()
    if token.lower().startswith("bearer "):
        token = token[7:].strip()
    return token


SIZE_MAP = {"9:16": "720x1280", "16:9": "1280x720", "1:1": "720x720"}


def decode_data_url(value: str) -> tuple[Optional[bytes], str]:
    """把 data:image/...;base64,xxx 还原成二进制与 MIME。"""
    if not value or not value.startswith("data:") or "," not in value:
        return None, "image/png"
    head, encoded = value.split(",", 1)
    mime = head[5:].split(";")[0] or "image/png"
    try:
        return base64.b64decode(encoded), mime
    except (ValueError, TypeError):
        return None, mime


def allowed_seconds(model: str, requested: int) -> int:
    """返回该型号在单首帧模式下最接近 requested 的合法时长。"""
    allowed = KLING_CAPABILITIES.get(model, {}).get("seconds") or (5, 10)
    return min(allowed, key=lambda s: abs(s - requested))


def supports_audio(model: str) -> bool:
    return bool(KLING_CAPABILITIES.get(model, {}).get("audio"))


class VideoApi:
    """调用 Kling（fast.openpix.cc），把本地图片编码为首帧数据。"""

    def __init__(self, token: str = "", model: str = KLING_DEFAULT_MODEL, channel: str = "channel1"):
        self.token = normalize_token(token)
        self.model = model or KLING_DEFAULT_MODEL
        self.channel = channel if channel in KLING_CHANNELS else "channel1"
        base_url = KLING_CHANNELS[self.channel]
        self.base_url = base_url.rstrip("/")
        self.models_api = f"{self.base_url}/v1/models"
        self.videos_api = f"{self.base_url}/v1/videos"
        self.session = requests.Session()
        self.session.headers.update(
            {"User-Agent": "curl/8.4.0", "Accept": "application/json"}
        )
        self._status_base = ""

    def _headers(self) -> dict:
        if self.token:
            return {"Authorization": f"Bearer {self.token}"}
        return {}

    def _handle(self, resp: requests.Response) -> requests.Response:
        if resp.ok:
            return resp
        message = f"HTTP {resp.status_code}"
        retryable = False
        retry_after = None
        try:
            body = resp.json()
        except ValueError:
            body = None
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict) and (err.get("message") or err.get("type")):
                message = str(err.get("message") or err.get("type"))
                details = err.get("details")
                if details:
                    message = f"{message}：{details}"
            elif isinstance(err, str) and err:
                message = err
            elif body.get("message"):
                message = str(body["message"])
            elif body.get("detail"):
                message = str(body["detail"])
            retryable = bool(body.get("retryable", False))
            value = body.get("retryAfterMs")
            if isinstance(value, (int, float)):
                retry_after = int(value)
        raise ApiError(resp.status_code, message, retryable, retry_after)

    def list_models(self) -> list:
        """用 /v1/models 检查 API Key 是否可用。"""
        try:
            resp = self.session.get(
                self.models_api, headers=self._headers(), timeout=30
            )
        except requests.RequestException as exc:
            raise ApiError(0, f"连接失败：{exc}") from exc
        self._handle(resp)
        try:
            data = resp.json()
        except ValueError:
            data = None
        items = data.get("data") if isinstance(data, dict) else data
        if isinstance(items, list) and items:
            return items
        # 接口未返回模型列表时，回退到本地已知的 Kling 型号
        return [{"id": mid, "name": mid} for mid in KLING_CAPABILITIES]

    def upload_image(self, path: str | Path) -> str:
        """把本地图片编码为首帧数据（Data URL），直接随提交请求上传。"""
        file_path = Path(path)
        content_type = mimetypes.guess_type(file_path.name)[0] or "image/png"
        if content_type not in ("image/png", "image/jpeg", "image/webp"):
            content_type = "image/png"
        try:
            content = file_path.read_bytes()
        except OSError as exc:
            raise ApiError(0, f"图片读取失败：{exc}") from exc
        encoded = base64.b64encode(content).decode("ascii")
        return f"data:{content_type};base64,{encoded}"

    def create_video(
        self,
        prompt: str,
        size: str,
        seconds: int,
        image_ids: list[str],
        model: str = "",
    ) -> dict:
        image_ref = image_ids[0] if image_ids else ""
        if not image_ref:
            raise ApiError(0, "缺少参考图")
        use_model = model or self.model
        # 该网关只接受 multipart/form-data 提交，JSON 会被拒为 Invalid task protocol request
        form = {
            "model": use_model,
            "prompt": prompt.strip(),
            "seconds": str(allowed_seconds(use_model, int(seconds))),
            "size": SIZE_MAP.get(size, "720x1280"),
        }
        if supports_audio(use_model):
            form["audio"] = "true"
        raw, mime = decode_data_url(image_ref)
        try:
            if raw is not None:
                ext = "jpg" if "jpeg" in mime else ("webp" if "webp" in mime else "png")
                resp = self.session.post(
                    self.videos_api,
                    headers=self._headers(),
                    data=form,
                    files={"reference_images[]": (f"image.{ext}", raw, mime)},
                    timeout=120,
                )
            else:
                form["reference_images"] = image_ref
                resp = self.session.post(
                    self.videos_api, headers=self._headers(), data=form, timeout=120
                )
        except requests.RequestException as exc:
            raise ApiError(0, f"提交任务失败：{exc}") from exc
        # 文档：返回 HTTP 409 且含 submission_unconfirmed + data.task_id 时，复用该编号
        if resp.status_code == 409:
            try:
                conflict = resp.json()
            except ValueError:
                conflict = None
            if isinstance(conflict, dict) and conflict.get("submission_unconfirmed"):
                tid = (conflict.get("data") or {}).get("task_id")
                if tid:
                    return {"id": str(tid)}
        data = self._handle(resp).json() if resp.ok else None
        if data is None:
            try:
                self._handle(resp)
            except ApiError as e:
                raise ApiError(
                    e.status,
                    f"提交 HTTP {e.status}：{e.message}",
                    e.retryable,
                    e.retry_after_ms,
                ) from None
        video_id = None
        if isinstance(data, dict):
            video_id = (
                data.get("id")
                or data.get("task_id")
                or data.get("video_id")
                or ((data.get("data") or {}).get("id") if isinstance(data.get("data"), dict) else None)
            )
        if not video_id:
            raise ApiError(resp.status_code, "提交成功但未返回任务编号")
        return {"id": str(video_id)}

    def _status_candidates(self, video_id: str):
        """按文档使用 Bearer 鉴权，v1 查不到时再试 v2。"""
        for prefix in ("/v1/videos", "/v2/videos"):
            yield f"{self.base_url}{prefix}/{video_id}", {"headers": self._headers()}

    def get_video(self, video_id: str) -> dict:
        last_error: Optional[ApiError] = None
        for base, kwargs in self._status_candidates(video_id):
            try:
                resp = self.session.get(base, timeout=60, **kwargs)
            except requests.RequestException as exc:
                raise ApiError(0, f"查询任务失败：{exc}") from exc
            if resp.ok:
                try:
                    data = resp.json()
                except ValueError:
                    data = None
                if isinstance(data, dict) and data:
                    self._status_base = base
                    return data
            try:
                self._handle(resp)
            except ApiError as e:
                last_error = e
        if last_error is not None:
            raise ApiError(
                last_error.status,
                f"查询状态 HTTP {last_error.status}：{last_error.message}",
                last_error.retryable,
                last_error.retry_after_ms,
            )
        raise ApiError(0, "查询任务失败：返回内容无法解析")

    def download_video(
        self,
        video_id: str,
        dest: str | Path,
        url: str,
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> Path:
        """从 /v1/videos/{id}/content 下载成片（需携带本站 Key）。"""
        target = Path(dest)
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_suffix(target.suffix + ".part")
        content_url = f"{getattr(self, '_status_base', '')}/content" if getattr(
            self, "_status_base", ""
        ) else f"{self.videos_api}/{video_id}/content"
        try:
            resp = self.session.get(
                content_url,
                headers=self._headers(),
                stream=True,
                allow_redirects=True,
                timeout=(30, 600),
            )
        except requests.RequestException as exc:
            raise ApiError(0, f"下载失败：{exc}") from exc
        if resp.status_code in (401, 403) and self.token:
            resp.close()
            resp = self.session.get(
                content_url,
                headers={"Authorization": f"Bearer {self.token}"},
                stream=True,
                allow_redirects=True,
                timeout=(30, 600),
            )
        self._handle(resp)
        try:
            with temp.open("wb") as handle:
                for chunk in resp.iter_content(chunk_size=256 * 1024):
                    if should_stop and should_stop():
                        raise Cancelled()
                    if chunk:
                        handle.write(chunk)
        except Exception:
            temp.unlink(missing_ok=True)
            raise
        finally:
            resp.close()
        if temp.stat().st_size == 0:
            temp.unlink(missing_ok=True)
            raise ApiError(0, "下载内容为空，可能是下载地址已过期或任务未完成")
        temp.replace(target)
        return target


class ZhipuClient:
    """智谱 GLM：把商品图标题交给大模型，生成视频标题。"""

    def __init__(self, api_key: str, model: str = "glm-5.3-flashx", timeout: float = 90.0):
        self.api_key = normalize_token(api_key)
        self.model = model
        self.timeout = timeout

    def make_title(self, prompt: str, image_title: str) -> str:
        for thinking in ("enabled", "disabled"):
            content = self._request(prompt, image_title, thinking)
            if content:
                return content
        return ""

    def _request(self, prompt: str, image_title: str, thinking: str) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": f"图片标题：{image_title}"},
            ],
            "thinking": {"type": thinking},
            "max_tokens": 2048,
            "temperature": 1.0,
        }
        try:
            resp = requests.post(
                ZHIPU_URL,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise ApiError(0, f"标题接口请求失败：{exc}") from exc
        if not resp.ok:
            message = f"HTTP {resp.status_code}"
            try:
                error = resp.json().get("error") or {}
                message = error.get("message") or message
            except ValueError:
                pass
            raise ApiError(resp.status_code, f"标题接口：{message}")
        try:
            content = resp.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ApiError(0, "标题接口返回格式异常") from exc
        return str(content or "").strip()
