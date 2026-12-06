"""Pinned download and verification for optional NVIDIA Streamline, DLSS, and Reflex runtime DLLs."""

import hashlib
import os
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

STREAMLINE_URL = 'https://github.com/NVIDIA-RTX/Streamline/releases/download/v2.14.16/streamline-sdk-v2.14.16.zip'
STREAMLINE_SHA256 = '32041e51db0cab709a271b72a352281b690c2abbd669a827809401a5dd23956b'
STREAMLINE_ARCHIVE_BYTES = 276_016_170
STREAMLINE_UNPACKED_BYTES = 70_000_000
STREAMLINE_DLLS = {
    'sl.interposer.dll': 'b1d7395aebd7b9722841d64dcf7433680020b6a8e421f851c16d5ba0c2182edf',
    'sl.common.dll': '38eea3b4209afc455636ea372b5933d65fcc13becec6c84d101dcfc4d8648f75',
    'sl.pcl.dll': '5698c38e722318681f215c9fe68e45b9bedd51378acc699d8eee26e961e57770',
    'sl.reflex.dll': '443577e869352436ff7ec8f4d9c90418d3e95368436ce219261e0f4f07a38122',
    'sl.dlss_g.dll': '3ed9538df724993bea8a050195a6a78b9c8c8a566d5b05ade477aab3c390e90f',
    'NvLowLatencyVk.dll': '2a77dc3e1c724b7eea5755be0ae7423752e79a2459fae72181a9f00e3507e5d6',
    'nvngx_dlssg.dll': '8d59d49b36410dd6b62fef2503a5871d347415bd85d943fa0848563a95dd50c7',
    'nvngx_dlss.dll': 'd00b5b0ab29c3ca101b70c3a5ecb3a01b7ef33766a3383a28a18623083e6123e',
}
STREAMLINE_LICENSES = (
    ('license.txt', 'Streamline-LICENSE.txt'),
    ('3rd-party-licenses.md', 'Streamline-third-party-licenses.md'),
    ('bin/x64/nvngx_dlss.license.txt', 'NVIDIA-DLSS-SDK-LICENSE.txt'),
    ('bin/x64/reflex.license.txt', 'NVIDIA-Reflex-SDK-LICENSE.txt'),
)


def sha256_file(path):
    """SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def replace_bytes(dst, data):
    """Atomically write data to dst through a temporary file."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + '.tmp')
    tmp.write_bytes(data)
    os.replace(tmp, dst)


def streamline_current(dest):
    """True when every pinned Streamline/DLSS/Reflex DLL exists in dest with its expected SHA-256."""
    try:
        dest = Path(dest)
        for name, want in STREAMLINE_DLLS.items():
            target = dest / name
            if not target.is_file() or sha256_file(target) != want:
                return False
        return True
    except OSError:
        return False


def download_file(url, dest_path, expected_sha256, progress=None, timeout=60):
    """Download url to dest_path with resume, chunked reads, and SHA-256 verification."""
    dest_path = Path(dest_path)
    if dest_path.is_file() and sha256_file(dest_path) == expected_sha256:
        return dest_path
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part = dest_path.with_name(dest_path.name + '.part')

    for attempt in range(2):
        have = part.stat().st_size if part.is_file() else 0
        headers = {'User-Agent': 'AstralChainSetup/1.0'}
        if have:
            headers['Range'] = f'bytes={have}-'
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                status = getattr(r, 'status', 200)
                if have and status != 206:
                    have = 0
                length_hdr = r.headers.get('Content-Length') if r.headers else None
                content_len = int(length_hdr) if length_hdr and length_hdr.isdigit() else None
                total = (have + content_len) if content_len is not None else None
                if progress:
                    progress(have, total)
                done = have
                with open(part, 'ab' if have else 'wb') as f:
                    while chunk := r.read(256 << 10):
                        f.write(chunk)
                        done += len(chunk)
                        if progress:
                            progress(done, total)
                if progress and total is not None and done < total:
                    progress(done, total)
                elif progress and total is not None:
                    progress(total, total)
            break
        except urllib.error.HTTPError as e:
            if e.code == 416 and part.is_file():
                if sha256_file(part) == expected_sha256:
                    break
                part.unlink(missing_ok=True)
                if attempt == 0:
                    continue
            raise

    got = sha256_file(part)
    if got != expected_sha256:
        part.unlink(missing_ok=True)
        raise ValueError(f'{dest_path.name}: sha256 {got}, expected {expected_sha256}')
    os.replace(part, dest_path)
    return dest_path


def install_streamline(dest, temp, progress=None):
    """Download, verify, and install the pinned NVIDIA Streamline, DLSS, and Reflex files into dest."""
    dest, temp = Path(dest), Path(temp)
    if streamline_current(dest):
        return False
    archive = download_file(
        STREAMLINE_URL,
        temp / 'downloads' / 'streamline-sdk-v2.14.16.zip',
        STREAMLINE_SHA256,
        progress=progress,
    )
    with zipfile.ZipFile(archive) as z:
        for name, want in STREAMLINE_DLLS.items():
            data = z.read('bin/x64/' + name)
            got = hashlib.sha256(data).hexdigest()
            if got != want:
                raise ValueError(f'{name}: sha256 {got}, expected {want}')
            target = dest / name
            if not target.is_file() or sha256_file(target) != want:
                replace_bytes(target, data)
        licenses = dest / 'licenses'
        for member, filename in STREAMLINE_LICENSES:
            replace_bytes(licenses / filename, z.read(member))
    return True
