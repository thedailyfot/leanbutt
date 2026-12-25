import hashlib
import io
import re
import urllib.parse
import urllib.request
import wave
from bisect import bisect_left
from collections import defaultdict

import numpy as np
import streamlit as st
from pypdf import PdfReader

try:
    import docx  # python-docx
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False

DEFAULT_TEXT = """Mr Lenstron head blown away from left to right with that sound and she saw it like a sewing gum pulled away from the wall before another Lenstron reshaped from that blown human cells.

Giant wave Mr Lenstron, he heard before her lights got darker one after another towards billion light years away.

She broken another times her tiny ships into another tiny ships.

It’s now twice of those now.

Few zillions if anything able to count orbiting her desire with the hope once day they could merge again to reshape their earth 2.0.

But, her endless thirst never meet by anything ever till now.

Rest is like a cloud or Vapor of dream comes as a pathholes on her away as an augmented dream to show her what her thought would be as a rank of thoughts.

A satisfactory  award like a kiss on her cheek saying hello."""

B36 = "0123456789abcdefghijklmnopqrstuvwxyz"


def enc36(v: int, w: int = 0) -> str:
    if v < 0:
        raise ValueError(v)
    out = []
    while v:
        v, r = divmod(v, 36)
        out.append(B36[r])
    return ("".join(reversed(out)) or "0").rjust(w, "0")


class RingIndex:
    def __init__(self, items):
        self.items, self.n, self.pos, self.cur = items, len(items), defaultdict(list), 0
        for i, x in enumerate(items):
            self.pos[x].append(i)

    def reset(self):
        self.cur = 0

    def step(self, key, signed=False):
        lst = self.pos.get(key)
        if not lst:
            return None
        i = bisect_left(lst, self.cur)
        idx = lst[i if i < len(lst) else 0]
        fwd = (idx - self.cur) % self.n
        delta = (fwd if fwd <= self.n // 2 else fwd - self.n) if signed else fwd
        z = ((delta << 1) if delta >= 0 else ((-delta) << 1) - 1) if signed else delta
        self.cur = (idx + 1) % self.n
        return enc36(z)

    def seek(self, delta_b36: str, signed=False):
        val = int(delta_b36, 36)
        delta = ((val >> 1) if (val & 1) == 0 else -((val + 1) >> 1)) if signed else val
        idx = (self.cur + delta) % self.n
        self.cur = (idx + 1) % self.n
        return self.items[idx]


class CorpusCodec:
    def __init__(self, text: str, signed: bool = False):
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        chars = list(" ".join(lines).lower())
        words = [w for ln in lines for raw in ln.split() if (w := re.sub(r"[^\w’'-]+", "", raw).lower())]
        if not words or not chars:
            raise ValueError("Corpus must contain words and characters.")
        self.words, self.chars, self.signed = RingIndex(words), RingIndex(chars), signed
        m = max(len(words) - 1, len(chars) - 1, 0)
        self.width = 1
        while 36**self.width <= m:
            self.width += 1
        raw = f"{chr(10).join(words)}\n---\n{''.join(chars)}".encode("utf-8")
        self.chk = enc36(int(hashlib.blake2b(raw, digest_size=4).hexdigest(), 16) % 36**4, 4)

    def _hdr(self, hdr: str):
        w, chk = hdr.split(".", 1)
        if int(w) < self.width or chk != self.chk:
            raise ValueError("Corpus/header mismatch")

    def encrypt(self, msg: str) -> str:
        self.words.reset()
        self.chars.reset()
        toks = []
        for raw in msg.split():
            t = raw.lower()
            w = self.words.step(t, self.signed)
            if w is not None:
                toks.append("W" + w)
            else:
                cs = [self.chars.step(ch, self.signed) for ch in t if not ch.isspace()]
                if not cs or any(x is None for x in cs):
                    raise ValueError(f"Unsupported token: {raw}")
                toks.append(f"C{len(cs)}:" + "-".join(cs))
        if not toks:
            raise ValueError("Message is empty.")
        return f"{self.width}.{self.chk}:" + " ".join(toks)

    def decrypt(self, cipher: str) -> str:
        self.words.reset()
        self.chars.reset()
        hdr, payload = cipher.split(":", 1)
        self._hdr(hdr)
        out = []
        for p in payload.split():
            k, body = p[0], p[1:]
            if k == "W":
                out.append(self.words.seek(body, self.signed))
            elif k == "C":
                cnt, rest = body.split(":", 1)
                ds = rest.split("-")
                if len(ds) != int(cnt):
                    raise ValueError(f"Slot count mismatch: {p}")
                out.append("".join(self.chars.seek(d, self.signed) for d in ds))
            else:
                raise ValueError(f"Unknown token: {p}")
        return " ".join(out)


def cipher_to_wav_bytes(cipher: str, sample_rate: int = 22050) -> bytes:
    _, payload = cipher.split(":", 1)
    events = [("hdr", 18, 0.12)]

    for tok in payload.split():
        if tok.startswith("W"):
            midi = 48 + (int(tok[1:], 36) % 36)
            events.append(("W", midi, 0.22))
        elif tok.startswith("C"):
            cnt_s, rest = tok[1:].split(":", 1)
            events.append(("C_hdr", 36 + (int(cnt_s) % 12), 0.08))
            for d in rest.split("-"):
                midi = 60 + (int(d, 36) % 36)
                events.append(("C", midi, 0.14))

    gap = np.zeros(int(0.04 * sample_rate), dtype=np.float32)
    chunks = []
    for kind, midi, dur in events:
        freq = 440.0 * (2.0 ** ((midi - 69) / 12.0))
        n = int(dur * sample_rate)
        t = np.arange(n, dtype=np.float32) / sample_rate
        env = np.ones(n, dtype=np.float32)
        att, rel = max(1, int(0.015 * sample_rate)), max(1, int(0.03 * sample_rate))
        env[:att] = np.linspace(0.0, 1.0, att, dtype=np.float32)
        env[-rel:] = np.linspace(1.0, 0.0, rel, dtype=np.float32)

        if kind == "W":
            sig = 0.75 * np.sin(2 * np.pi * freq * t) + 0.25 * np.sin(2 * np.pi * 2 * freq * t)
        elif kind == "C":
            sig = np.sin(2 * np.pi * freq * t + 0.35 * np.sin(2 * np.pi * 1.5 * freq * t))
        else:
            sig = 0.5 * np.sin(2 * np.pi * freq * t)
        chunks.extend([sig * env, gap])

    signal = np.concatenate(chunks) if chunks else np.zeros(sample_rate, dtype=np.float32)
    peak = float(np.max(np.abs(signal)))
    if peak > 0:
        signal = (signal / peak) * 0.85
    pcm16 = (signal * 32767.0).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def extract_text_from_upload(uploaded_file) -> str:
    name = uploaded_file.name.lower()
    raw = uploaded_file.getvalue()
    if name.endswith(".txt"):
        return raw.decode("utf-8", errors="replace")
    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    if name.endswith(".docx"):
        if not HAS_DOCX:
            raise RuntimeError("Install python-docx to read .docx files.")
        doc = docx.Document(io.BytesIO(raw))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    raise ValueError("Unsupported file type. Use .txt, .pdf, or .docx.")


@st.cache_data(ttl=600, show_spinner=False)
def fetch_url_text(url: str) -> str:
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise ValueError("URL must start with http:// or https://")
    req = urllib.request.Request(url.strip(), headers={"User-Agent": "CorpusCipherStreamlit/1.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = resp.read(2_000_000)
    text = data.decode("utf-8", errors="replace")
    # Strip basic HTML tags if an HTML page was fetched
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


st.set_page_config(page_title="Corpus Cipher & WAV", page_icon="🎵", layout="centered")
st.title("Corpus Cipher & WAV Sonifier")

with st.sidebar:
    source_mode = st.radio("Corpus Source", ["Default", "Upload (.txt/.pdf/.docx)", "URL"])
    signed = st.checkbox("Signed ZigZag deltas", value=False)
    sample_rate = st.selectbox("WAV Sample Rate", [22050, 44100], index=0)

corpus_text = DEFAULT_TEXT
try:
    if source_mode == "Upload (.txt/.pdf/.docx)":
        up = st.file_uploader("Upload corpus", type=["txt", "pdf", "docx"])
        if up is not None:
            corpus_text = extract_text_from_upload(up)
    elif source_mode == "URL":
        url = st.text_input("Corpus URL", placeholder="https://example.com/text.txt")
        if url:
            corpus_text = fetch_url_text(url)
except Exception as exc:
    st.error(f"Corpus load failed: {exc}")
    st.stop()

with st.expander("Corpus preview", expanded=False):
    st.text_area("Loaded corpus", value=corpus_text[:4000], height=160, disabled=True)

try:
    codec = CorpusCodec(corpus_text, signed=signed)
except Exception as exc:
    st.error(f"Invalid corpus: {exc}")
    st.stop()

tab_enc, tab_dec = st.tabs(["Encrypt + WAV", "Decrypt"])

with tab_enc:
    msg = st.text_input("Message to encrypt", value="Hello World")
    if st.button("Encrypt & Generate WAV", type="primary"):
        try:
            cipher = codec.encrypt(msg)
            wav_bytes = cipher_to_wav_bytes(cipher, sample_rate=sample_rate)
            st.code(cipher, language="text")
            st.audio(wav_bytes, format="audio/wav")
            st.download_button(
                "Download corpus_cipher.wav",
                data=wav_bytes,
                file_name="corpus_cipher.wav",
                mime="audio/wav",
            )
        except Exception as exc:
            st.error(f"Encryption failed: {exc}")

with tab_dec:
    cipher_in = st.text_area("Cipher string", placeholder="2.im6y:W44 C5:k-9-a-10-m")
    if st.button("Decrypt"):
        try:
            st.success(codec.decrypt(cipher_in))
        except Exception as exc:
            st.error(f"Decryption failed: {exc}")
