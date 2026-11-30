"""Build the button-prompts RomFS overlays from the controller mods' glyph files.

Writes romfs-patches-xbox and romfs-patches-playstation next to romfs-index.bin
(runtime/romfs.c overlay_init). Each folder holds a repacked ui/ui.pkz (the game's UI
archive with the mod's glyphs drawn in) plus its manifest.tsv, served in place of the
game's own archive while AC_PROMPTS is xbox or playstation (or auto with such a
controller). Each mod is drawn for one gamepad layout (a loaded mod forces it: Xbox
for the Xbox mod, PlayStation for the PlayStation mod). The game reads its UI archive
once at boot, so new prompts apply after a restart (the Controls tab says so and
offers one).

The button glyphs live in one texture, core.wtp id 79c096fa (BC3, 256x512, 0x80000
bytes tiled), which the game repeats byte for byte in ui_core.dtt and in each of the
nine ui_core_<lang>.dtt (cn, de, es, fr, it, kr, ru, tw, us; Japanese uses the base
file); the language files differ only in messcore.wtp, the baked text. Of the 198
.dtt in ui.pkz, only these ten hold that texture.

The repository carries no game file: controller-ui/<mod>.glyphs holds only the 16-byte
BC3 blocks of that texture the mod's author redrew (2331 of 32768 for the Xbox mod,
8228 for the PlayStation mod, https://gamebanana.com/mods/604666), with the SHA-256 of
the original texture and of the drawn one. The setup builds the overlays on the
player's machine from the player's own dump (installer/steps.py build_prompts): the
tool takes ui.pkz from the extracted RomFS (--romfs), checks that each of the ten
files holds the original texture, writes the blocks in place in all of them, checks
the result's hash, and leaves every other entry, the .dat files included, as the game
has it (the texture layout does not change). The manifest records the original
archive's SHA-256.

    .venv\\Scripts\\python tools\\make_prompts_folders.py --out build\\v101

A mod update comes as a Switch emulator mod (a romfs/ui tree with ui_core*.dat/.dtt,
any of the ten files): --make-glyphs diffs its textures against the game's and writes
the glyph file, refusing a texture whose size or format the mod changed and files
that disagree with each other. The .dtt files of such a mod are the game's archives
with edited glyphs: keep them out of the repository (tools/check_content.py).

    .venv\\Scripts\\python tools\\make_prompts_folders.py --make-glyphs <mod folder> controller-ui\\playstation.glyphs

File format (little-endian): b"ACGLYPH1", then zlib of: u32 texture count; per texture:
u8 length + group name (ui_core: ui_core.dtt and ui_core_<lang>.dtt), u8 length + wtp
name, u32 texture id, u32 texture size, 32-byte SHA-256 of the original texture,
32-byte SHA-256 of the drawn one, u32 block count, the blocks' byte offsets in the
texture (u32 each, ascending), then their 16 bytes each.
"""

import argparse
import hashlib
import json
import re
import shutil
import struct
import sys
import zlib
from pathlib import Path

try:
    import zstandard
except ImportError:
    sys.exit("make_prompts_folders.py needs the zstandard package (.venv has it)")

ROOT = Path(__file__).resolve().parent.parent

FOLDERS = (("xbox", "romfs-patches-xbox"), ("playstation", "romfs-patches-playstation"))

GLYPHS_MAGIC = b"ACGLYPH1"
BLOCK = 16   # one BC3 block (4x4 pixels); the block-linear layout keeps each one whole and 16-byte aligned

PKZ_PATH = "ui/ui.pkz"


def romfs_root(mod):
    """The romfs/ tree of an emulator mod root (any case) or the tree itself."""
    p = Path(mod)
    if not p.is_dir():
        sys.exit(f"{mod}: no such directory")
    for child in sorted(p.iterdir()):
        if child.is_dir() and child.name.lower() == "romfs":
            return child
    if (p / "ui").is_dir():
        return p
    sys.exit(f"{mod}: neither a romfs/ subfolder nor a romfs tree (expected romfs/ui/ inside)")


def pkz_entries(data):
    """(name, size, offset, zsize) of every entry of a pkz archive (magic b"pkzl"), in order."""
    if data[:4] != b"pkzl":
        raise ValueError("not a pkz archive")
    items = struct.unpack_from("<I", data, 0x10)[0]
    entry_off = struct.unpack_from("<I", data, 0x14)[0]
    name_table = entry_off + items * 0x20
    for i in range(items):
        p = entry_off + i * 0x20
        name_off, _, size, _, offset, _, zsize, _ = struct.unpack_from("<8I", data, p)
        end = data.index(0, name_table + name_off)
        yield data[name_table + name_off:end].decode("utf-8", "replace"), size, offset, zsize


def repack_pkz(orig, swaps):
    """orig (bytes of ui.pkz) with the entries named in swaps (name -> bytes) replaced. Returns the new archive."""
    items = struct.unpack_from("<I", orig, 0x10)[0]
    entry_off = struct.unpack_from("<I", orig, 0x14)[0]
    name_size = struct.unpack_from("<I", orig, 0x18)[0]
    name_table = entry_off + items * 0x20
    data_start = name_table + name_size
    out = bytearray()
    out += orig[:entry_off]   # header (total size fixed up below)
    table_at = len(out)
    out += b"\0" * (items * 0x20)
    out += orig[name_table:name_table + name_size]
    assert len(out) == data_start, "pkz layout: the data starts right after the name table"
    blobs = []
    for i, (name, size, offset, zsize) in enumerate(pkz_entries(orig)):
        if name in swaps:
            raw, z = swaps[name], zstandard.ZstdCompressor().compress(swaps[name])
        else:
            raw, z = None, orig[offset:offset + zsize]
            size = size  # untouched entries keep their sizes
        blobs.append((name, raw, z, size if raw is None else len(raw)))
    for i, (name, raw, z, size) in enumerate(blobs):
        if raw is not None:
            chk = zstandard.ZstdDecompressor().decompress(z)
            if chk != raw:
                sys.exit(f"repacked {name} does not round-trip")
        struct.pack_into("<8I", out, table_at + i * 0x20, *struct.unpack_from("<8I", orig, entry_off + i * 0x20)[:1],
                         0, size, 0, data_start, 0, len(z), 0)
        out += z
        data_start += len(z)
    struct.pack_into("<I", out, 0x08, len(out))   # header's total size
    return bytes(out)


def read_pkz(romfs):
    """The bytes of ui/ui.pkz in the extracted RomFS."""
    romfs = Path(romfs)
    index = json.loads((romfs / "index.json").read_text(encoding="utf-8"))
    row = next((f for f in index["files"] if f["path"] == PKZ_PATH), None)
    if row is None:
        sys.exit(f"{romfs}: no {PKZ_PATH} in index.json")
    with (romfs / "romfs.bin").open("rb") as stream:
        stream.seek(row["offset"])
        data = stream.read(row["size"])
    if len(data) != row["size"]:
        sys.exit(f"{romfs}: short read of {PKZ_PATH}")
    return data


def dat_files(data, what):
    """{name: (offset, size)} of a PlatinumGames DAT container (magic b"DAT\\0"): .dat and .dtt files."""
    if data[:4] != b"DAT\0":
        raise ValueError(f"{what}: not a DAT container")
    count, files_off, _, names_off, sizes_off = struct.unpack_from("<5I", data, 4)
    name_len = struct.unpack_from("<I", data, names_off)[0]
    out = {}
    for i in range(count):
        raw = data[names_off + 4 + i * name_len:names_off + 4 + (i + 1) * name_len]
        name = raw.split(b"\0", 1)[0].decode("ascii", "replace")
        out[name] = (struct.unpack_from("<I", data, files_off + 4 * i)[0],
                     struct.unpack_from("<I", data, sizes_off + 4 * i)[0])
    return out


def textures(dat, dtt, what):
    """{(wtp name, texture id): (offset in dtt, size, XT1 descriptor)} of a .dat/.dtt pair.

    Each name.wtp of the .dtt holds the pixels; name.wta (magic b"WTB\\0") in the .dat gives, per
    texture, its offset in the wtp, size, id and 0x38-byte XT1 descriptor (format, size, tiling).
    """
    dat_index, dtt_index = dat_files(dat, what + " .dat"), dat_files(dtt, what + " .dtt")
    out = {}
    for wtp, (wtp_off, wtp_size) in dtt_index.items():
        if not wtp.endswith(".wtp"):
            continue
        wta = wtp[:-4] + ".wta"
        if wta not in dat_index:
            raise ValueError(f"{what}: {wtp} has no {wta}")
        off, size = dat_index[wta]
        w = dat[off:off + size]
        magic, _, count, offs, sizes, _, ids, xt1 = struct.unpack_from("<4s7I", w, 0)
        if magic != b"WTB\0" or not xt1:
            raise ValueError(f"{what}: {wta} is not a Switch texture table")
        for i in range(count):
            t_off = struct.unpack_from("<I", w, offs + 4 * i)[0]
            t_size = struct.unpack_from("<I", w, sizes + 4 * i)[0]
            if t_off + t_size > wtp_size:
                raise ValueError(f"{what}: {wta} texture {i} runs past {wtp}")
            tid = struct.unpack_from("<I", w, ids + 4 * i)[0]
            out[(wtp, tid)] = (wtp_off + t_off, t_size, bytes(w[xt1 + 0x38 * i:xt1 + 0x38 * (i + 1)]))
    return out


def layout(xt1):
    """The XT1 descriptor without its data size (u64 at +8): format, dimensions, mips and tiling.

    The game writes the tiled size there (0x80000 for the 256x512 BC3 button atlas), the modding tools the
    untiled one (0x20000); the texture table's own size entry (0x80000 in both) is what the game reads.
    """
    return xt1[:8] + xt1[16:]


def texture_group(name, names):
    """'ui_core' for ui_core.dtt and ui_core_<lang>.dtt (when ui_core.dtt exists), else the name's stem."""
    m = re.fullmatch(r"(.+)_[a-z]{2}\.dtt", name)
    return m.group(1) if m and m.group(1) + ".dtt" in names else name[:-4]


def group_members(group, names):
    """The .dtt entries of a group: <group>.dtt and <group>_<lang>.dtt."""
    return sorted(n for n in names if n == group + ".dtt" or re.fullmatch(re.escape(group) + r"_[a-z]{2}\.dtt", n))


class GameEntries:
    """Decompressed ui.pkz entries on demand, by name (None when absent); names lists them all."""

    def __init__(self, pkz):
        self.pkz = pkz
        self.rows = {name: (size, offset, zsize) for name, size, offset, zsize in pkz_entries(pkz)}
        self.names = set(self.rows)

    def __call__(self, name):
        if name not in self.rows:
            return None
        size, offset, zsize = self.rows[name]
        data = zstandard.ZstdDecompressor().decompress(self.pkz[offset:offset + zsize], max_output_size=size)
        if len(data) != size:
            sys.exit(f"ui.pkz: {name} decompresses to {len(data)} bytes, want {size}")
        return data


def write_glyphs(path, patches):
    """Write a glyph file. patches: [(group, wtp, id, original texture, drawn texture)]."""
    body = bytearray(struct.pack("<I", len(patches)))
    for group, wtp, tid, old, new in patches:
        blocks = [i for i in range(0, len(old), BLOCK) if old[i:i + BLOCK] != new[i:i + BLOCK]]
        for s in (group, wtp):
            body += struct.pack("<B", len(s)) + s.encode("ascii")
        body += struct.pack("<II", tid, len(old)) + hashlib.sha256(old).digest() + hashlib.sha256(new).digest()
        body += struct.pack("<I", len(blocks)) + b"".join(struct.pack("<I", i) for i in blocks)
        body += b"".join(new[i:i + BLOCK] for i in blocks)
    Path(path).write_bytes(GLYPHS_MAGIC + zlib.compress(bytes(body), 9))


def read_glyphs(path):
    """[(group, wtp, id, size, original SHA-256, drawn SHA-256, [(offset, 16 bytes)])] of a glyph file."""
    data = Path(path).read_bytes()
    if data[:len(GLYPHS_MAGIC)] != GLYPHS_MAGIC:
        raise ValueError(f"not a glyph file (magic {GLYPHS_MAGIC!r})")
    body, pos, out = zlib.decompress(data[len(GLYPHS_MAGIC):]), 4, []

    def text():
        nonlocal pos
        n = body[pos]
        pos += 1 + n
        return body[pos - n:pos].decode("ascii")

    for _ in range(struct.unpack_from("<I", body, 0)[0]):
        group, wtp = text(), text()
        tid, size = struct.unpack_from("<II", body, pos)
        old_sha, new_sha = body[pos + 8:pos + 40], body[pos + 40:pos + 72]
        count = struct.unpack_from("<I", body, pos + 72)[0]
        pos += 76
        offsets = struct.unpack_from(f"<{count}I", body, pos)
        pos += 4 * count
        if list(offsets) != sorted(set(offsets)) or any(o % BLOCK or o + BLOCK > size for o in offsets):
            raise ValueError(f"{wtp} texture {tid:08x}: block offsets out of order or out of range")
        blocks = [(o, body[pos + BLOCK * i:pos + BLOCK * (i + 1)]) for i, o in enumerate(offsets)]
        pos += BLOCK * count
        if pos > len(body):
            raise ValueError(f"{wtp} texture {tid:08x}: blocks cut short")
        out.append((group, wtp, tid, size, old_sha, new_sha, blocks))
    if pos != len(body):
        raise ValueError(f"{len(body) - pos} bytes after the last texture")
    return out


def apply_glyphs(glyphs, game, what):
    """{name: bytes} of every .dtt of each glyph group with the drawn blocks written into its texture.

    Each file must hold the original texture (by hash) under the texture table of its own .dat; the result
    must hash to the drawn texture. The .dat stays the game's: the texture keeps its place, size and format.
    """
    out = {}
    for group, wtp, tid, size, old_sha, new_sha, blocks in glyphs:
        members = group_members(group, game.names)
        if not members:
            sys.exit(f"{what}: no {group}.dtt in ui.pkz")
        for name in members:
            dtt = bytearray(out[name] if name in out else game(name))
            dat = game(name[:-4] + ".dat")
            if dat is None:
                sys.exit(f"{what}: {name} has no .dat in ui.pkz")
            try:
                tex = textures(dat, dtt, f"game {name}")
            except ValueError as e:
                sys.exit(f"{what}: {e}")
            if (wtp, tid) not in tex:
                sys.exit(f"{what}: {name} has no {wtp} texture {tid:08x}")
            off, t_size, _ = tex[(wtp, tid)]
            if t_size != size or hashlib.sha256(dtt[off:off + size]).digest() != old_sha:
                sys.exit(f"{what}: {name} {wtp} texture {tid:08x} is not the original the glyphs were drawn on")
            for o, b in blocks:
                dtt[off + o:off + o + BLOCK] = b
            if hashlib.sha256(dtt[off:off + size]).digest() != new_sha:
                sys.exit(f"{what}: {name} {wtp} texture {tid:08x} does not hash to the drawn texture")
            out[name] = bytes(dtt)
    return out


def make_glyphs(mod, path, game):
    """Diff the .dtt files of an emulator mod against the game's and write the glyph file."""
    src = romfs_root(mod)
    files = {f.name: f for f in sorted(src.rglob("*")) if f.is_file()}
    patches = {}   # (group, wtp, id) -> (original, drawn)
    for name in sorted(n for n in files if n.endswith(".dtt")):
        dat_name = name[:-4] + ".dat"
        g_dtt, g_dat = game(name), game(dat_name)
        if g_dtt is None or g_dat is None:
            sys.exit(f"{mod}: {name} matches no .dtt/.dat pair of ui.pkz")
        m_dtt = files[name].read_bytes()
        m_dat = files[dat_name].read_bytes() if dat_name in files else g_dat
        try:
            g_tex, m_tex = textures(g_dat, g_dtt, f"game {name}"), textures(m_dat, m_dtt, f"mod {name}")
        except ValueError as e:
            sys.exit(f"{mod}: {e}")
        group = texture_group(name, game.names)
        for key, (g_off, g_size, g_xt1) in sorted(g_tex.items()):
            if key not in m_tex:
                sys.exit(f"{mod}: {name} lacks {key[0]} texture {key[1]:08x}")
            m_off, m_size, m_xt1 = m_tex[key]
            old, new = g_dtt[g_off:g_off + g_size], m_dtt[m_off:m_off + m_size]
            if old == new:
                continue
            if m_size != g_size or layout(m_xt1) != layout(g_xt1):
                sys.exit(f"{mod}: {name} changes the size or format of {key[0]} texture {key[1]:08x}")
            pk = (group,) + key
            if pk in patches and patches[pk] != (old, new):
                sys.exit(f"{mod}: the mod's {group} files draw {key[0]} texture {key[1]:08x} differently")
            patches[pk] = (old, new)
    if not patches:
        sys.exit(f"{mod}: no texture differs from the game's")
    write_glyphs(path, [k + v for k, v in sorted(patches.items())])
    for (group, wtp, tid), (old, new) in sorted(patches.items()):
        n = sum(old[i:i + BLOCK] != new[i:i + BLOCK] for i in range(0, len(old), BLOCK))
        print(f"{path}: {group} {wtp} texture {tid:08x}: {n} of {len(old) // BLOCK} blocks drawn")
    print(f"{path}: {Path(path).stat().st_size} bytes")


def build(glyphs_path, folder, out, orig, game):
    """Write out/folder with a repacked ui.pkz (the glyphs drawn into the game's files) and its manifest."""
    try:
        glyphs = read_glyphs(glyphs_path)
    except (OSError, ValueError, zlib.error, struct.error, IndexError, UnicodeDecodeError) as e:
        sys.exit(f"{glyphs_path}: unreadable glyph file: {e}")
    swaps = apply_glyphs(glyphs, game, str(glyphs_path))
    new = repack_pkz(orig, swaps)
    dst = Path(out) / folder
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "ui").mkdir(parents=True)
    (dst / PKZ_PATH).write_bytes(new)
    line = f"{PKZ_PATH}\t{len(new)}\t{hashlib.sha256(new).hexdigest()}\t{hashlib.sha256(orig).hexdigest()}"
    (dst / "manifest.tsv").write_text(line + "\n", encoding="utf-8", newline="\n")
    print(f"{folder}: repacked {PKZ_PATH} ({len(new)} bytes), glyphs drawn into {len(swaps)} entries: "
          f"{', '.join(sorted(swaps))}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--xbox", type=Path, default=ROOT / "controller-ui" / "xbox.glyphs",
                    help="glyph file of the Xbox mod (default: controller-ui/xbox.glyphs)")
    ap.add_argument("--playstation", type=Path, default=ROOT / "controller-ui" / "playstation.glyphs",
                    help="glyph file of the PlayStation mod (default: controller-ui/playstation.glyphs)")
    ap.add_argument("--romfs", type=Path, default=ROOT / "build" / "extracted" / "v101" / "romfs",
                    help="extracted RomFS with romfs.bin and index.json (default: build/extracted/v101/romfs)")
    ap.add_argument("--out", type=Path, default=ROOT / "build" / "v101",
                    help="folder holding romfs-index.bin (default: build/v101)")
    ap.add_argument("--make-glyphs", nargs=2, type=Path, metavar=("MOD", "GLYPHS"),
                    help="write the glyph file GLYPHS from the emulator mod MOD (a romfs/ui tree) and stop")
    args = ap.parse_args()
    orig = read_pkz(args.romfs)
    print(f"original {PKZ_PATH}: {len(orig)} bytes, {hashlib.sha256(orig).hexdigest()[:16]}...")
    game = GameEntries(orig)
    if args.make_glyphs:
        make_glyphs(args.make_glyphs[0], args.make_glyphs[1], game)
        return
    if not (Path(args.out) / "romfs-index.bin").is_file():
        sys.exit(f"{args.out}/romfs-index.bin missing: --out is the folder holding romfs-index.bin")
    for opt, folder in FOLDERS:
        path = getattr(args, opt)
        if not Path(path).is_file():
            sys.exit(f"{path}: no such glyph file")
        build(path, folder, args.out, orig, game)


if __name__ == "__main__":
    main()
