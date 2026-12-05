"""Doğrudan link indirme: requests stream, Range ile devam ettirme, .part dosyası, SHA256 doğrulama."""
from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import threading
import time
import zipfile
from pathlib import Path
from urllib.parse import unquote, urlparse

import requests

CHUNK = 1024 * 1024
RETRIES = 8
MAX_ZIP_EXTRACT_BYTES = 80 * 1024 ** 3  # 80 GB zip-bomb üst sınırı
log = logging.getLogger("yerel-ajan.download")


RETRY_STATUS = {408, 425, 429, 500, 502, 503, 504}
_UNSAFE_NAME_CHARS = re.compile(r'[\\/<>:"|?*\x00-\x1f]')


class Cancelled(Exception):
    pass


def safe_name(name: str | None, fallback: str = "model") -> str:
    """Dışarıdan gelen adı tek bir güvenli klasör/dosya adına indirger: yol ayırıcı, '..' ve
    Windows'ta geçersiz karakterler içeremez (models klasörünün dışına yazmayı engeller)."""
    cleaned = _UNSAFE_NAME_CHARS.sub("_", name or "").strip(" .")
    return cleaned or fallback


def inside(base: Path, candidate: Path) -> Path:
    """candidate, base klasörünün içindeyse çözülmüş yolu döndürür; değilse ValueError."""
    root = base.resolve()
    out = candidate.resolve()
    if out != root and root not in out.parents:
        raise ValueError(f"Güvensiz yol (hedef klasörün dışına çıkıyor): {candidate}")
    return out


class Progress:
    """Bir indirme işinin toplam ilerlemesi (birden çok dosya)."""

    def __init__(self, total: int = 0):
        self.total = total
        self.done = 0
        self._net_done = 0
        self.current_file = ""
        self.started = time.time()
        self._window: list[tuple[float, int]] = []
        self.lock = threading.Lock()

    def add(self, n: int, count_speed: bool = True) -> None:
        with self.lock:
            self.done += n
            if count_speed:
                self._net_done += n
                now = time.time()
                self._window.append((now, self._net_done))
                while self._window and now - self._window[0][0] > 5:
                    self._window.pop(0)

    def set_done(self, n: int) -> None:
        with self.lock:
            self.done = n
            self._net_done = 0
            self._window.clear()

    def speed(self) -> float:
        with self.lock:
            if len(self._window) < 2:
                return 0.0
            (t0, b0), (t1, b1) = self._window[0], self._window[-1]
            return (b1 - b0) / (t1 - t0) if t1 > t0 else 0.0

    def snapshot(self) -> dict:
        sp = self.speed()
        remaining = (self.total - self.done) / sp if sp > 0 and self.total else None
        return {"downloaded": self.done, "total": self.total, "speed": sp,
                "eta": remaining, "file": self.current_file}


def filename_from_url(url: str, resp: requests.Response | None = None) -> str:
    if resp is not None:
        cd = resp.headers.get("content-disposition", "")
        if "filename=" in cd:
            name = cd.split("filename=")[-1].strip('"; ')
            if name:
                return safe_name(os.path.basename(name.replace("\\", "/")), "download.bin")
    name = os.path.basename(unquote(urlparse(url).path)) or "download.bin"
    return safe_name(name, "download.bin")


def download_file(url: str, dest: Path, progress: Progress, cancel: threading.Event,
                  headers: dict | None = None, sha256: str | None = None,
                  expected_size: int | None = None) -> Path:
    """dest'e indirir; yarım kalmış dest.part varsa Range ile devam eder."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (expected_size is None or dest.stat().st_size == expected_size):
        progress.add(dest.stat().st_size, count_speed=False)
        return dest
    part = dest.with_name(dest.name + ".part")
    base = progress.done
    for attempt in range(1, RETRIES + 1):
        progress.set_done(base)  # yeniden denemede bu dosyanın baytları tekrar sayılmasın
        try:
            _fetch(url, part, progress, cancel, headers, expected_size)
            break
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError,
                requests.HTTPError) as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            if isinstance(e, requests.HTTPError) and status not in RETRY_STATUS:
                raise  # 404 vb. kalıcı hata: yeniden denemenin anlamı yok
            if attempt == RETRIES:
                raise
            wait = min(60, 2 ** attempt)
            log.warning("Bağlantı koptu (%s), %d sn sonra kaldığı yerden devam (deneme %d/%d)",
                        str(e)[:120], wait, attempt + 1, RETRIES)
            if cancel.wait(wait):
                raise Cancelled()
    if sha256:
        progress.current_file = f"{dest.name} (doğrulanıyor)"
        digest = hashlib.sha256()
        with open(part, "rb") as f:
            for block in iter(lambda: f.read(CHUNK * 8), b""):
                if cancel.is_set():
                    raise Cancelled()
                digest.update(block)
        if digest.hexdigest().lower() != sha256.lower():
            part.unlink(missing_ok=True)
            raise ValueError(f"SHA256 doğrulaması başarısız: {dest.name}")
    part.replace(dest)
    return dest


def _fetch(url: str, part: Path, progress: Progress, cancel: threading.Event, headers: dict | None,
           expected_size: int | None = None) -> None:
    """Tek deneme: .part dosyasını Range ile tamamlar."""
    have = part.stat().st_size if part.exists() else 0
    if expected_size and have > expected_size:
        part.unlink(missing_ok=True)
        have = 0
    h = dict(headers or {})
    h.setdefault("User-Agent", "yerel-ajan/0.1")
    if have:
        h["Range"] = f"bytes={have}-"
    with requests.get(url, headers=h, stream=True, timeout=(15, 60), allow_redirects=True) as r:
        if r.status_code in (401, 403):
            raise PermissionError(
                f"Erişim reddedildi ({r.status_code}). Bu model 'gated' olabilir: Hugging Face'te model "
                "sayfasında lisansı kabul edin ve 'Yerel Ajan: Hugging Face token ayarla' ile token girin.")
        if r.status_code == 416:  # zaten tamamlanmış
            progress.add(have, count_speed=False)
            return
        r.raise_for_status()
        if have and r.status_code != 206:  # sunucu Range desteklemiyor, baştan başla
            have = 0
            mode = "wb"
        else:
            mode = "ab" if have else "wb"
        progress.add(have, count_speed=False)
        with open(part, mode) as f:
            for chunk in r.iter_content(CHUNK):
                if cancel.is_set():
                    raise Cancelled()
                if chunk:
                    f.write(chunk)
                    progress.add(len(chunk))
    if expected_size and part.exists() and part.stat().st_size != expected_size:
        raise requests.ConnectionError(f"Eksik indirme: {part.stat().st_size}/{expected_size} bayt ({part.name})")


def head_size(url: str, headers: dict | None = None) -> tuple[int | None, str]:
    try:
        r = requests.head(url, headers=headers or {}, allow_redirects=True, timeout=15)
        size = int(r.headers.get("content-length", 0)) or None
        return size, filename_from_url(r.url, r)
    except requests.RequestException:
        return None, filename_from_url(url)


def maybe_extract(path: Path) -> Path:
    """.zip ise klasöre aç (zip-slip ve zip-bomb korumalı)."""
    if path.suffix.lower() != ".zip":
        return path.parent
    target = path.parent
    with zipfile.ZipFile(path) as z:
        total_uncompressed = 0
        for member in z.infolist():
            try:
                inside(target, target / member.filename)
            except ValueError:
                raise ValueError(f"Zip içinde güvensiz yol: {member.filename}") from None
            total_uncompressed += max(0, int(member.file_size or 0))
        if total_uncompressed > MAX_ZIP_EXTRACT_BYTES:
            raise ValueError("Zip arşivinin açılmış boyutu güvenlik sınırını (80 GB) aşıyor.")
        try:
            free = shutil.disk_usage(str(target)).free
            if total_uncompressed > free:
                raise ValueError("Zip arşivini açmak için yeterli boş disk alanı yok.")
        except OSError:
            pass
        z.extractall(target)
    path.unlink()
    return target


def cleanup_cancelled_dir(folder: Path) -> None:
    """Duraklatılmadan İPTAL edilen indirmede yarım kalan .part dosyalarını ve boş model klasörünü temizler."""
    if not folder.exists() or not folder.is_dir():
        return
    for part in list(folder.rglob("*.part")):
        part.unlink(missing_ok=True)
    has_weights = any(folder.glob("*.safetensors")) or any(folder.glob("*.gguf")) or any(folder.glob("pytorch_model*.bin"))
    if not has_weights:
        shutil.rmtree(folder, ignore_errors=True)
