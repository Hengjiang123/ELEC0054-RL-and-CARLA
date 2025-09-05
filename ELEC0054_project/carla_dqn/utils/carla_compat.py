# utils/carla_compat.py
from __future__ import annotations
from typing import Iterable

def _parse_ver(v: str):
    # "0.9.15-..." → (0, 9)
    try:
        parts = v.split(".")
        major = int(parts[0])
        minor = int(parts[1].split("-")[0])
        return major, minor
    except Exception:
        return None

def check_version_compat(client, strict: bool, fail_on_mismatch: bool):
    try:
        server_v = client.get_server_version()   # e.g. "0.9.15"
        client_v = client.get_client_version()   # e.g. "0.9.15"
    except Exception as e:
        # 某些老版本没有 get_client_version
        if strict:
            raise RuntimeError(f"[CARLA] 无法读取版本信息：{e}") from e
        print(f"[WARN][CARLA] 无法读取版本信息：{e}")
        return

    sv = _parse_ver(server_v)
    cv = _parse_ver(client_v)
    if sv is None or cv is None:
        msg = f"[CARLA] 版本字符串无法解析：server='{server_v}', client='{client_v}'"
        if strict and fail_on_mismatch:
            raise RuntimeError(msg)
        print("[WARN]" + msg)
        return

    if sv != cv:
        msg = f"[CARLA] 版本不匹配：Server={server_v}, PythonAPI={client_v}。建议安装对应版本的 carla Python 包。"
        if strict and fail_on_mismatch:
            raise RuntimeError(msg)
        print("[WARN] " + msg)

def require_methods(obj, methods: Iterable[str], strict: bool, who: str):
    missing = [m for m in methods if not hasattr(obj, m)]
    if missing:
        msg = f"[CARLA] {who} 缺少以下方法：{missing}"
        if strict:
            raise AttributeError(msg)
        print("[WARN] " + msg)
        return False
    return True
