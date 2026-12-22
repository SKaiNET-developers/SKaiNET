#!/usr/bin/env python3
"""Writes ArchiveReferenceStreams.kt, the reference streams for the inflate, gzip and tar readers (#1770).

Run from anywhere:  python3 generate_archive_reference_streams.py
Needs Python 3.9+, and `gzip` and `bsdtar` on the PATH for the streams of the second producers.

Valid streams come from zlib (through Python), from the system gzip and from bsdtar (libarchive), and a few
are assembled bit by bit here to reach cases a compressor does not produce on request. Every valid stream is
decoded with zlib before it is written, and every corrupt stream is offered to the reference decoder
(zlib, Python gzip, Python tarfile); its verdict is stored next to the stream.
"""
import gzip, io, os, pathlib, shutil, subprocess, tarfile, tempfile, zlib

OUT = pathlib.Path(__file__).resolve().parent.parent / "src/commonTest/kotlin/sk/ainet/data/common/ArchiveReferenceStreams.kt"


# ---- inputs, which ArchiveReferenceStreamsTest builds again by the same rules ----

def text(lines=100):
    return "".join("row %06d of the reference text\n" % i for i in range(lines)).encode()

def noise(n=300):
    out, x = bytearray(), 12345
    for _ in range(n):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        out.append((x >> 16) & 0xFF)
    return bytes(out)

INPUTS = {"empty": b"", "text": text(), "noise": noise(), "mixed": noise() * 120}


# ---- a bit writer for hand-made DEFLATE blocks ----

class Bits:
    def __init__(self):
        self.out, self.acc, self.n = bytearray(), 0, 0

    def bits(self, value, count):  # least significant bit first, as RFC 1951 packs header fields and extra bits
        for i in range(count):
            self.acc |= ((value >> i) & 1) << self.n
            self.n += 1
            if self.n == 8:
                self.out.append(self.acc); self.acc = 0; self.n = 0
        return self

    def code(self, code_and_length):  # Huffman codes are packed most significant bit first
        value, count = code_and_length
        for i in reversed(range(count)):
            self.bits((value >> i) & 1, 1)
        return self

    def done(self):
        if self.n:
            self.out.append(self.acc); self.acc = 0; self.n = 0
        return bytes(self.out)


def canonical(lengths):
    """Canonical Huffman codes (RFC 1951, 3.2.2) as {symbol: (code, length)}."""
    codes, code = {}, 0
    for length in range(1, 16):
        for symbol, l in enumerate(lengths):
            if l == length:
                codes[symbol] = (code, length); code += 1
        code <<= 1
    return codes

def fixed_literal(v):
    if v < 144: return (0x30 + v, 8)
    if v < 256: return (0x190 + v - 144, 9)
    if v < 280: return (v - 256, 7)
    return (0xC0 + v - 280, 8)

def fixed_distance(v):
    return (v, 5)

ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15]
PLAIN_CL = [4] * 16 + [0, 0, 0]  # code-length code: symbols 0..15 with four bits each, no repeat symbols

def dynamic_header(w, literal, distance, cl=PLAIN_CL, sequence=None, final=True, hlit=None):
    """Writes a dynamic block header. `sequence` is a list of (code-length symbol, extra bits value)."""
    w.bits(1 if final else 0, 1).bits(2, 2)
    w.bits(len(literal) - 257 if hlit is None else hlit, 5).bits(len(distance) - 1, 5).bits(19 - 4, 4)
    for symbol in ORDER:
        w.bits(cl[symbol], 3)
    codes = canonical(cl)
    if sequence is None:
        sequence = [(l, 0) for l in literal + distance]
    for symbol, extra in sequence:
        w.code(codes[symbol])
        if symbol == 16: w.bits(extra, 2)
        if symbol == 17: w.bits(extra, 3)
        if symbol == 18: w.bits(extra, 7)
    return canonical(literal), canonical(distance)

def lengths(n, **assigned):
    out = [0] * n
    for key, value in assigned.items():
        out[int(key[1:])] = value
    return out


# ---- valid DEFLATE streams ----

def raw(data, level=6, strategy=zlib.Z_DEFAULT_STRATEGY, wbits=15, flush_every=None, flush=zlib.Z_FULL_FLUSH):
    c = zlib.compressobj(level, zlib.DEFLATED, -wbits, 8, strategy)
    if flush_every is None:
        return c.compress(data) + c.flush()
    out = b""
    for i in range(0, len(data), flush_every):
        out += c.compress(data[i:i + flush_every]) + c.flush(flush)
    return out + c.flush()

ZLIB = "zlib %s" % zlib.ZLIB_RUNTIME_VERSION
valid_deflate = []  # (name, producer, input name or "", plain bytes, stream)

for level in range(10):
    for name in ("text", "noise") + (() if level == 0 else ("mixed",)):
        valid_deflate.append(("level %d, %s" % (level, name), ZLIB, name, INPUTS[name], raw(INPUTS[name], level)))
for label, strategy in (("filtered", zlib.Z_FILTERED), ("huffman only", zlib.Z_HUFFMAN_ONLY), ("rle", zlib.Z_RLE), ("fixed codes", zlib.Z_FIXED)):
    valid_deflate.append(("strategy %s, text" % label, ZLIB, "text", INPUTS["text"], raw(INPUTS["text"], 6, strategy)))
valid_deflate.append(("window of 512 bytes, text", ZLIB, "text", INPUTS["text"], raw(INPUTS["text"], 9, wbits=9)))
valid_deflate.append(("full flush every 500 bytes, text", ZLIB, "text", INPUTS["text"], raw(INPUTS["text"], 6, flush_every=500)))
valid_deflate.append(("sync flush every 100 bytes, noise", ZLIB, "noise", INPUTS["noise"], raw(INPUTS["noise"], 6, flush_every=100, flush=zlib.Z_SYNC_FLUSH)))
valid_deflate.append(("empty input, default level", ZLIB, "empty", b"", raw(b"")))
valid_deflate.append(("empty input, stored", ZLIB, "empty", b"", raw(b"", 0)))

HAND = "assembled bit by bit"

def hand(name, stream):
    plain = zlib.decompress(stream, -15)
    valid_deflate.append((name, HAND, "", plain, stream))

# The longest match (258 bytes, symbol 285) at the shortest distance.
w = Bits().bits(1, 1).bits(1, 2)
w.code(fixed_literal(ord("a"))).code(fixed_literal(285)).code(fixed_distance(0)).code(fixed_literal(256))
hand("fixed block, length 258 at distance 1", w.done())

# The longest distance: 32768 bytes back, which is the first byte of the output.
w = Bits().bits(1, 1).bits(1, 2)
w.code(fixed_literal(ord("b"))).code(fixed_literal(ord("a")))
for _ in range(127):
    w.code(fixed_literal(285)).code(fixed_distance(0))
w.code(fixed_literal(257)).code(fixed_distance(29)).bits(8191, 13)  # 2 + 127 * 258 = 32768 bytes so far
w.code(fixed_literal(256))
hand("fixed block, distance 32768", w.done())

# Code lengths 1..15 in one literal/length code.
literal = lengths(257, s256=1, **{"s%d" % i: i + 2 for i in range(14)}, s14=15)
w = Bits()
lit, dist = dynamic_header(w, literal, [0])
w.code(lit[14]).code(lit[13]).code(lit[0]).code(lit[256])
hand("dynamic block, code lengths 1 to 15", w.done())

# One distance code of one bit: an incomplete set that RFC 1951 allows.
literal = lengths(258, s97=1, s256=2, s257=2)
w = Bits()
lit, dist = dynamic_header(w, literal, [1])
w.code(lit[97]).code(lit[257]).code(dist[0]).code(lit[256])
hand("dynamic block, a single distance code", w.done())

# Code lengths written with the repeat symbols 16, 17 and 18.
cl = lengths(19, s1=2, s3=2, s16=2, s17=3, s18=3)
literal = lengths(257, s97=3, s98=3, s99=3, s100=3, s256=1)
# 97 zeros, one 3, three more by symbol 16, then 138 + 10 + 7 zeros, the end-of-block length, one distance length
sequence = [(18, 97 - 11), (3, 0), (16, 0), (18, 138 - 11), (17, 10 - 3), (17, 7 - 3), (1, 0), (1, 0)]
w = Bits()
lit, dist = dynamic_header(w, literal, [1], cl=cl, sequence=sequence)
w.code(lit[97]).code(lit[98]).code(lit[99]).code(lit[100]).code(lit[256])
hand("dynamic block, repeat symbols 16, 17 and 18", w.done())

# An empty stored block, an empty fixed block, then data: block boundaries inside a byte.
w = Bits().bits(0, 1).bits(0, 2).done() + bytes([0, 0, 0xFF, 0xFF])
tail = Bits().bits(0, 1).bits(1, 2).code(fixed_literal(256)).bits(1, 1).bits(1, 2)
tail.code(fixed_literal(ord("o"))).code(fixed_literal(ord("k"))).code(fixed_literal(256))
hand("empty stored block, empty fixed block, then data", w + tail.done())

for name, producer, input_name, plain, stream in valid_deflate:
    assert zlib.decompress(stream, -15) == plain, name


# ---- valid gzip streams ----

def member(data, level=6, name=None, comment=None, extra=None, hcrc=False, mtime=0):
    flags = (2 if hcrc else 0) | (4 if extra is not None else 0) | (8 if name is not None else 0) | (16 if comment is not None else 0)
    header = bytes([0x1F, 0x8B, 8, flags]) + mtime.to_bytes(4, "little") + bytes([0, 255])
    if extra is not None: header += len(extra).to_bytes(2, "little") + extra
    if name is not None: header += name + b"\0"
    if comment is not None: header += comment + b"\0"
    if hcrc: header += (zlib.crc32(header) & 0xFFFF).to_bytes(2, "little")
    return header + raw(data, level) + zlib.crc32(data).to_bytes(4, "little") + (len(data) & 0xFFFFFFFF).to_bytes(4, "little")

def system_gzip(data, flag):
    return subprocess.run(["gzip", "-n", flag], input=data, stdout=subprocess.PIPE, check=True).stdout

GZIP_TOOL = subprocess.run(["gzip", "--version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT).stdout.decode().splitlines()[0].strip()
T, N = INPUTS["text"], INPUTS["noise"]
valid_gzip = [
    ("python gzip, text", "Python gzip, " + ZLIB, "text", T, gzip.compress(T, 9, mtime=0)),
    ("system gzip -1, text", GZIP_TOOL, "text", T, system_gzip(T, "-1")),
    ("system gzip -9, mixed", GZIP_TOOL, "mixed", INPUTS["mixed"], system_gzip(INPUTS["mixed"], "-9")),
    ("empty input", "Python gzip, " + ZLIB, "empty", b"", gzip.compress(b"", mtime=0)),
    ("name, comment, extra field and header CRC", HAND + " around " + ZLIB, "text", T,
     member(T, name=b"reference.txt", comment=b"a comment", extra=b"AB\x04\x00data", hcrc=True, mtime=1700000000)),
    ("empty extra field and empty name", HAND + " around " + ZLIB, "noise", N, member(N, name=b"", extra=b"")),
    ("three members, the middle one empty", HAND + " around " + ZLIB, "", T + N, member(T) + member(b"") + member(N, 1)),
    ("zero padding after the member", HAND + " around " + ZLIB, "noise", N, member(N) + bytes(1024)),
]
for name, producer, input_name, plain, stream in valid_gzip:
    assert gzip.decompress(stream[:-1024] if "padding" in name else stream) == plain, name


# ---- valid tar archives ----

LONG = "nested/" + "/".join("directory-%02d" % i for i in range(9)) + "/a-file-with-a-long-name.txt"
DEEP = "deep/" + "x" * 120 + "/" + "y" * 120 + ".bin"
FILES = [("readme.txt", b"reference archive\n"), ("data/values.bin", noise()), ("data/empty", b""), (LONG, b"long name\n"), (DEEP, b"very long name\n")]

def python_tar(fmt, files):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=fmt) as tar:
        directory = tarfile.TarInfo("data"); directory.type = tarfile.DIRTYPE; directory.mode = 0o755
        tar.addfile(directory)
        for name, content in files:
            info = tarfile.TarInfo(name); info.size = len(content); info.mode = 0o644
            tar.addfile(info, io.BytesIO(content))
    return buffer.getvalue()

def bsdtar(fmt, files):
    root = tempfile.mkdtemp()
    try:
        for name, content in files:
            path = pathlib.Path(root, name); path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(content)
        for directory, _, names in os.walk(root):
            for n in names + ["."]:
                os.utime(os.path.join(directory, n), (0, 0))
        top = sorted(os.listdir(root))
        env = dict(os.environ, COPYFILE_DISABLE="1", LC_ALL="C")
        command = ["bsdtar", "--format", fmt, "--uid", "0", "--gid", "0", "--uname", "root", "--gname", "root",
                   "--no-xattrs", "--no-acls", "-cf", "-", "-C", root] + top
        return subprocess.run(command, stdout=subprocess.PIPE, check=True, env=env).stdout
    finally:
        shutil.rmtree(root)

BSDTAR = subprocess.run(["bsdtar", "--version"], stdout=subprocess.PIPE).stdout.decode().split(" zlib")[0].strip()
SHORT = FILES[:4]  # ustar cannot hold the name of the last file
valid_tar = [
    ("tarfile, ustar", "Python tarfile", SHORT, python_tar(tarfile.USTAR_FORMAT, SHORT)),
    ("tarfile, gnu", "Python tarfile", FILES, python_tar(tarfile.GNU_FORMAT, FILES)),
    ("tarfile, pax", "Python tarfile", FILES, python_tar(tarfile.PAX_FORMAT, FILES)),
    ("bsdtar, ustar", BSDTAR, SHORT, bsdtar("ustar", SHORT)),
    ("bsdtar, gnutar", BSDTAR, FILES, bsdtar("gnutar", FILES)),
    ("bsdtar, restricted pax", BSDTAR, FILES, bsdtar("paxr", FILES)),
]
for name, producer, files, archive in valid_tar:
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        listed = {m.name: tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}
    assert listed == dict(files), name
    for word in (os.environ.get("USER", "\0"), os.environ.get("HOME", "\0")):
        assert word.encode() not in archive, "the archive names the local user"
    assert b"xattr" not in archive and b"ctime=" not in archive, name + ": the archive carries data of this machine"


# ---- corrupt streams ----

def zlib_verdict(stream):
    try:
        zlib.decompress(stream, -15)
    except zlib.error as e:
        return "zlib refuses: " + str(e).split(": ", 1)[-1]
    raise AssertionError("zlib accepts a stream meant to be corrupt: " + stream.hex())

corrupt_deflate = []  # (name, part of the message of the reader, verdict of the reference decoder, stream)

def bad(name, failure, stream):
    corrupt_deflate.append((name, failure, zlib_verdict(stream), stream))

w = Bits(); dynamic_header(w, lengths(257, s0=1, s1=1, s256=1), [1]); w.bits(0, 16)
bad("over-subscribed literal/length code", "over-subscribed code lengths", w.done())

w = Bits(); dynamic_header(w, lengths(257, s0=1, s256=1), [1, 1, 1]); w.bits(0, 16)
bad("over-subscribed distance code", "over-subscribed code lengths", w.done())

w = Bits(); dynamic_header(w, lengths(257, s0=2, s256=2), [1]); w.bits(0, 16)
bad("incomplete literal/length code", "incomplete literal/length code", w.done())

w = Bits(); dynamic_header(w, lengths(257, s0=1, s256=1), [2, 2]); w.bits(0, 16)
bad("incomplete distance code", "incomplete distance code", w.done())

w = Bits(); dynamic_header(w, lengths(257, s0=1, s256=1), [1], cl=lengths(19, s0=2, s1=2), sequence=[]); w.bits(0, 32)
bad("incomplete code-length code", "code-length code is not complete", w.done())

w = Bits(); dynamic_header(w, lengths(257, s0=1, s1=1), [1]); w.bits(0, 16)
bad("no end-of-block code", "no end-of-block code", w.done())

REPEATS = [4] * 12 + [0, 0, 0, 0, 3, 0, 3]  # symbols 0..11 with four bits, 16 and 18 with three bits: complete
w = Bits(); dynamic_header(w, lengths(257), [0], cl=REPEATS, sequence=[(16, 0)]); w.bits(0, 16)
bad("repeat of the previous length with none before it", "repeat of a code length with none before it", w.done())

w = Bits(); dynamic_header(w, lengths(257), [0], cl=REPEATS, sequence=[(18, 127), (18, 127)]); w.bits(0, 16)
bad("more code lengths than announced", "more code lengths than announced", w.done())

w = Bits(); dynamic_header(w, lengths(257, s0=1, s256=1), [1], sequence=[], hlit=30); w.bits(0, 16)
bad("more than 286 literal/length codes", "too many length or distance codes", w.done())

w = Bits().bits(1, 1).bits(1, 2).code(fixed_literal(ord("a"))).code(fixed_literal(257)).code(fixed_distance(1)).code(fixed_literal(256))
bad("distance before the start of the output", "reaches before the start of the output", w.done())

w = Bits().bits(1, 1).bits(1, 2).code(fixed_literal(ord("a"))).code(fixed_literal(286)).code(fixed_distance(0)).code(fixed_literal(256))
bad("length symbol 286", "length symbol 286 is not defined", w.done())

# The fixed distance code has 30 symbols; the five bits of symbol 30 are no code of it.
w = Bits().bits(1, 1).bits(1, 2).code(fixed_literal(ord("a"))).code(fixed_literal(257)).code(fixed_distance(30)).code(fixed_literal(256)).bits(0, 16)
bad("distance symbol 30", "a bit sequence that is no code", w.done())

w = Bits(); lit, dist = dynamic_header(w, lengths(258, s97=1, s256=2, s257=2), [1])
w.code(lit[97]).code(lit[257]).bits(1, 1).code(lit[256]).bits(0, 16)
bad("the unused code of a single distance code", "a bit sequence that is no code", w.done())

bad("stored block, length and complement differ", "length and its complement do not agree", bytes([1, 5, 0, 5, 0]) + b"hello")
bad("reserved block type", "block type 3 is reserved", bytes([7, 0, 0]))

FULL = raw(INPUTS["text"])
STORED = raw(INPUTS["noise"], 0)
bad("dynamic block cut after its first byte", "the input ends inside a block", FULL[:1])
bad("dynamic block cut inside the code lengths", "the input ends inside a block", FULL[:20])
bad("dynamic block cut in the middle of the data", "the input ends inside a block", FULL[:len(FULL) // 2])
bad("dynamic block cut one byte before the end", "the input ends inside a block", FULL[:-1])
bad("stored block cut inside its header", "ends inside a stored block header", STORED[:3])
bad("stored block cut inside its data", "ends inside a stored block", STORED[:100])
bad("empty input", "the input ends inside a block", b"")


def gzip_verdict(stream):
    try:
        gzip.decompress(stream)
    except Exception as e:
        return "Python gzip refuses: " + type(e).__name__
    return "Python gzip accepts it"

corrupt_gzip = []
G = member(INPUTS["text"])

def bad_gzip(name, failure, stream):
    corrupt_gzip.append((name, failure, gzip_verdict(stream), stream))

def changed(data, at, value):
    out = bytearray(data); out[at] = value; return bytes(out)

bad_gzip("CRC-32 with one bit changed", "CRC-32 of the decoded bytes does not match", changed(G, len(G) - 8, G[-8] ^ 1))
bad_gzip("length with one bit changed", "the stream says", changed(G, len(G) - 4, G[-4] ^ 1))
bad_gzip("one bit of the data changed, so that it still decodes", "gzip: ", None)  # filled in below
bad_gzip("not the gzip magic", "no gzip magic at the start", changed(G, 1, 0x8C))
bad_gzip("compression method 7", "compression method 7 is not deflate", changed(G, 2, 7))
bad_gzip("reserved flag bit 5", "reserved flag bits are set", changed(G, 3, 0x20))
H = member(INPUTS["text"], name=b"n", hcrc=True)
bad_gzip("header CRC does not match", "header CRC does not match", changed(H, 4, 1))
bad_gzip("cut inside the fixed header", "the input ends inside the header", G[:5])
bad_gzip("file name without its end", "the input ends inside a header string", bytes([0x1F, 0x8B, 8, 8, 0, 0, 0, 0, 0, 255]) + b"name")
bad_gzip("extra field longer than the input", "the input ends inside the extra field", bytes([0x1F, 0x8B, 8, 4, 0, 0, 0, 0, 0, 255, 200, 0]) + b"short")
bad_gzip("cut inside the compressed data", "the input ends inside a block", G[:len(G) // 2])
bad_gzip("cut inside the CRC-32 and length", "ends before the CRC-32 and length", G[:-3])
bad_gzip("other bytes after the member", "data after the last member that is no gzip member", G + b"not a gzip member")
bad_gzip("second member cut", "the input ends inside the header", G + G[:6])

# A change inside the data that zlib still decodes: only the CRC-32 or the length shows it.
for at in range(10, len(G) - 8):
    candidate = changed(G, at, G[at] ^ 0x04)
    try:
        other = zlib.decompress(candidate[10:-8], -15)
    except zlib.error:
        continue
    if other != INPUTS["text"]:
        failure = "CRC-32 of the decoded bytes does not match" if len(other) == len(INPUTS["text"]) else "the stream says"
        index = [i for i, c in enumerate(corrupt_gzip) if c[3] is None][0]
        corrupt_gzip[index] = (corrupt_gzip[index][0], failure, gzip_verdict(candidate), candidate)
        break
assert all(c[3] is not None for c in corrupt_gzip)


def tar_verdict(archive):
    try:
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            names = [m.name for m in tar.getmembers()]
    except Exception as e:
        return "Python tarfile refuses: " + type(e).__name__
    return "Python tarfile lists %d entries" % len(names)

def with_checksum(archive, header=0):
    block = bytearray(archive[header:header + 512]); block[148:156] = b" " * 8
    block[148:156] = b"%06o\0 " % sum(block)
    return archive[:header] + bytes(block) + archive[header + 512:]

def field(archive, at, value, header=0):
    out = bytearray(archive); out[header + at:header + at + len(value)] = value
    return with_checksum(bytes(out), header)

ONE = python_tar(tarfile.USTAR_FORMAT, [("data/a.txt", b"content\n")])
FILE = 512  # the header of data/a.txt; the first header is the directory
PAX = python_tar(tarfile.PAX_FORMAT, [(DEEP, b"content\n")])
PAX_DATA = PAX.index(b" path=") - 3
assert PAX[PAX_DATA:PAX_DATA + 3].isdigit()
corrupt_tar = []

def bad_tar(name, failure, archive):
    corrupt_tar.append((name, failure, tar_verdict(archive), archive))

bad_tar("entry larger than the archive", "reaches past the end of the archive", field(ONE, 124, b"00007777777\0", FILE))
bad_tar("entry size that fills the size field", "reaches past the end of the archive", field(ONE, 124, b"77777777777\0", FILE))
bad_tar("name that leaves the archive root", "leaves the archive root", field(ONE, 0, b"../a.txt\0\0", FILE))
bad_tar("name with .. in the middle", "leaves the archive root", field(ONE, 0, b"d/../../a\0", FILE))
bad_tar("absolute name", "is not a relative path", field(ONE, 0, b"/tmp/a.txt", FILE))
bad_tar("name that leaves the root through the ustar prefix", "leaves the archive root", field(ONE, 345, b"..", FILE))
bad_tar("regular file without a name", "an entry without a name", field(ONE, 0, bytes(100), FILE))
bad_tar("header changed after the checksum was written", "header checksum does not match", changed(ONE, FILE + 2, ord("X")))
bad_tar("size that is not octal", "is not octal", field(ONE, 124, b"00000000019\0", FILE))
bad_tar("size in the binary form", "binary size fields are not supported", field(ONE, 124, b"\x80" + bytes(10) + b"\x08", FILE))
bad_tar("pax record without its length", "malformed pax header", PAX[:PAX_DATA] + b"xyz" + PAX[PAX_DATA + 3:])
bad_tar("pax record longer than its header", "malformed pax header", PAX[:PAX_DATA] + b"999" + PAX[PAX_DATA + 3:])


# ---- the Kotlin file ----

def hex_lines(data, indent):
    h = data.hex() or ""
    parts = [h[i:i + 100] for i in range(0, len(h), 100)] or [""]
    return (" +\n" + indent).join('"%s"' % p for p in parts)

def kt(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$") + '"'

I = "            "
out = []
out.append('''package sk.ainet.data.common

/**
 * Reference streams for [ArchiveReferenceStreamsTest] (#1770): what other programs wrote, and streams that
 * are wrong in one named way.
 *
 * Generated by `scripts/generate_archive_reference_streams.py`; do not edit by hand. Producers of this
 * copy: %s; %s; %s; Python tarfile. The system gzip and bsdtar compress with zlib too, so the streams
 * assembled bit by bit are the only DEFLATE data here that zlib did not write.
 */
internal object ArchiveReferenceStreams {
    /**
     * A stream and what it decodes to. [input] names the rule that makes the plain bytes (`empty`, `text`,
     * `noise`, `mixed`), or is empty when only [length] and [crc32] are known.
     */
    class Valid(val name: String, val producer: String, val input: String, val length: Int, val crc32: Long, val stream: String)

    /** A tar archive, gzip-compressed to keep this file small, and the regular files it holds: name, length, CRC-32. */
    class Archive(val name: String, val producer: String, val files: List<Triple<String, Int, Long>>, val stream: String)

    /**
     * A stream that must be refused. [failure] is part of the message of the refusal, [reference] is what
     * the reference decoder did with the same bytes.
     */
    class Corrupt(val name: String, val failure: String, val reference: String, val stream: String)
''' % (ZLIB, GZIP_TOOL, BSDTAR))

def valid_list(constant, doc, entries):
    out.append("\n    /** %s */\n    val %s: List<Valid> = listOf(" % (doc, constant))
    for name, producer, input_name, plain, stream in entries:
        out.append("        Valid(%s, %s, %s, %d, 0x%08xL,\n%s%s),"
                   % (kt(name), kt(producer), kt(input_name), len(plain), zlib.crc32(plain), I, hex_lines(stream, I)))
    out.append("    )")

def corrupt_list(constant, doc, entries, wrap=lambda b: b):
    out.append("\n    /** %s */\n    val %s: List<Corrupt> = listOf(" % (doc, constant))
    for name, failure, reference, stream in entries:
        out.append("        Corrupt(%s, %s, %s,\n%s%s)," % (kt(name), kt(failure), kt(reference), I, hex_lines(wrap(stream), I)))
    out.append("    )")

def packed(archive):
    return gzip.compress(archive, 9, mtime=0)

valid_list("DEFLATE", "Raw DEFLATE streams.", valid_deflate)
valid_list("GZIP", "gzip files.", valid_gzip)
out.append("\n    /** tar archives. */\n    val TAR: List<Archive> = listOf(")
for name, producer, files, archive in valid_tar:
    listed = ", ".join("Triple(%s, %d, 0x%08xL)" % (kt(n), len(c), zlib.crc32(c)) for n, c in files)
    out.append("        Archive(%s, %s,\n%slistOf(%s),\n%s%s)," % (kt(name), kt(producer), I, listed, I, hex_lines(packed(archive), I)))
out.append("    )")
corrupt_list("CORRUPT_DEFLATE", "Raw DEFLATE streams, each wrong in one way.", corrupt_deflate)
corrupt_list("CORRUPT_GZIP", "gzip files, each wrong in one way.", corrupt_gzip)
corrupt_list("CORRUPT_TAR", "tar archives, each wrong in one way; gzip-compressed like [TAR].", corrupt_tar, packed)
out.append("}\n")
OUT.write_text("\n".join(out))
print("%s: %d deflate, %d gzip, %d tar; corrupt %d, %d, %d; %d bytes"
      % (OUT.name, len(valid_deflate), len(valid_gzip), len(valid_tar), len(corrupt_deflate), len(corrupt_gzip), len(corrupt_tar), OUT.stat().st_size))
for group in (corrupt_deflate, corrupt_gzip, corrupt_tar):
    for name, failure, reference, stream in group:
        print("  %-52s %s" % (name, reference))
