"""Livedoor news corpus experiment (real text, 9 categories).

Reproduces the experiment first run interactively in chat on
2026-12-10.  Method, exactly as measured then:

- Corpus: livedoor news corpus (ldcc-20140209), downloaded from
  https://www.rondhuit.com/download/ldcc-20140209.tar.gz into a cache
  directory *outside* the repository (``~/.cache/fire-ocean/`` by
  default, override with ``FIRE_OCEAN_CACHE``).  The corpus itself is
  never committed.
- Split: seed 0; per category, shuffled, first 60 articles are test
  (540 total), the rest (~6,800) are train.
- Embedding: character 2-3-gram signed hashing, dim 1024, log-count,
  L2-normalized.  This hashing embedding is a strong hand-supplied
  prior -- most of the performance comes from it.
- Baselines / models (all zero-weight-update; no pretraining, no
  gradient anywhere):
  * embedding centroid: class mean of stored episode embeddings;
  * "sea" alone: each article is chunked into 200-char pieces, chunk
    embeddings are projected 1024 -> 256 (fixed random projection,
    seed 1) and driven through the reversible reservoir
    (n_per_block=1024, sparse coupling, seed 0); mean+last+std of the
    state trajectory is the article feature, classified by centroid;
  * ensemble: 0.9 * embedding score + 0.1 * sea score;
  * order-shuffle control: same sea, but article chunks permuted
    (seed 7) before driving, destroying order information.

Measured in chat (full train): embedding centroid 0.817, sea alone
0.694, ensemble 0.831, shuffle control 0.674.  The sea adds a small,
stable gain on top of the embedding; on its own it is much weaker
than the embedding, because news category is mostly "which words
appeared", and trajectory dynamics dilute exactly that.

Run:  python examples/livedoor_demo.py           (full, several minutes)
      python examples/livedoor_demo.py --quick   (100 train/category)
"""

import argparse
import hashlib
import os
import re
import secrets
import sys
import tarfile
import time
import urllib.parse
import urllib.request

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fire_ocean.reservoir import ReversibleChaosReservoir

CORPUS_URL = "https://www.rondhuit.com/download/ldcc-20140209.tar.gz"
DIM = 1024
INPUT_DIM = 256
N_PER_BLOCK = 1024
CHUNK = 200
ENSEMBLE_W = 0.1


MAX_CORPUS_BYTES = 512 * 1024 * 1024
MAX_TAR_MEMBERS = 20_000
MAX_DOCS = 20_000
MAX_TOTAL_TEXT_BYTES = 256 * 1024 * 1024


class _SameHostRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Only follow redirects that stay on the corpus host over TLS.

    A compromised/misconfigured endpoint must not bounce the
    download to an internal address or a different origin whose
    tarball would then be parsed as trusted corpus data.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urllib.parse.urlparse(newurl)
        if parsed.scheme != "https" \
                or parsed.hostname != "www.rondhuit.com":
            raise ValueError(f"refusing corpus redirect to {newurl!r}")
        return super().redirect_request(
            req, fp, code, msg, headers, newurl)


def corpus_path() -> str:
    cache = os.environ.get(
        "FIRE_OCEAN_CACHE",
        os.path.join(os.path.expanduser("~"), ".cache", "fire-ocean"))
    os.makedirs(cache, exist_ok=True, mode=0o700)
    path = os.path.join(cache, "ldcc-20140209.tar.gz")
    if os.path.islink(path):
        raise ValueError("corpus cache path is a symlink; refusing")
    if os.path.exists(path) and os.path.getsize(path) > MAX_CORPUS_BYTES:
        raise ValueError("cached corpus exceeds size cap")
    if not os.path.exists(path):
        print(f"downloading corpus to {path} ...")
        # Stream with a hard size + total-time cap instead of
        # urlretrieve's unbounded download (CWE-400), to an
        # unpredictable O_EXCL temp file so a planted symlink at
        # a predictable .part path cannot redirect the write.
        part = os.path.join(
            cache, f".ldcc-{secrets.token_hex(8)}.part")
        total = 0
        deadline = time.monotonic() + 600
        opener = urllib.request.build_opener(_SameHostRedirectHandler)
        fd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                     0o600)
        try:
            with opener.open(CORPUS_URL, timeout=60) as resp, \
                    os.fdopen(fd, "wb") as out:
                if urllib.parse.urlparse(resp.geturl()).hostname \
                        != "www.rondhuit.com":
                    raise ValueError("corpus download left its host")
                while chunk := resp.read(1024 * 1024):
                    if time.monotonic() > deadline:
                        raise ValueError(
                            "corpus download exceeded time budget")
                    total += len(chunk)
                    if total > MAX_CORPUS_BYTES:
                        raise ValueError(
                            "corpus download exceeds size cap")
                    out.write(chunk)
            os.replace(part, path)
        except BaseException:
            try:
                os.unlink(part)
            except OSError:
                pass
            raise
    return path


def load_docs(path: str) -> list[tuple[str, str]]:
    """(category, body) pairs; body skips URL/date/title header lines."""
    docs = []
    total_text = 0
    # The tarball is downloaded data: treat it as hostile.
    # Nothing is extracted to disk (no path traversal surface),
    # and member count / per-article / total decompressed size
    # are all capped so a gzip/tar bomb cannot exhaust memory.
    with tarfile.open(path) as tf:
        members = tf.getmembers()
        if len(members) > MAX_TAR_MEMBERS:
            raise ValueError("corpus archive has too many members")
        for member in members:
            parts = member.name.split("/")
            if not (len(parts) == 3 and parts[2].endswith(".txt")
                    and parts[2] != "LICENSE.txt"):
                continue
            # Only plain files with sane category names; links,
            # devices, and traversal-ish names are skipped.
            if not member.isfile() or member.issym() \
                    or member.islnk() or ".." in parts \
                    or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}",
                                        parts[1]):
                continue
            if member.size > 4_000_000:
                continue  # cap per-article reads (CWE-400)
            total_text += member.size
            if total_text > MAX_TOTAL_TEXT_BYTES \
                    or len(docs) >= MAX_DOCS:
                raise ValueError("corpus archive decompresses "
                                 "beyond the size cap")
            handle = tf.extractfile(member)
            if handle is None:
                continue
            text = handle.read(4_000_001).decode(
                "utf-8", errors="ignore")
            lines = text.splitlines()
            docs.append((parts[1], "\n".join(lines[2:])))
    return docs


def split(docs, train_per_category: int | None):
    cats = sorted({c for c, _ in docs})
    rng = np.random.default_rng(0)
    train, test = [], []
    for cat in cats:
        idx = [i for i, (c, _) in enumerate(docs) if c == cat]
        rng.shuffle(idx)
        test += [docs[i] for i in idx[:60]]
        rest = idx[60:]
        if train_per_category is not None:
            rest = rest[:train_per_category]
        train += [docs[i] for i in rest]
    return cats, train, test


def embed(text: str) -> np.ndarray:
    """Char 2-3-gram signed hashing embedding, dim 1024."""
    t = re.sub(r"\s+", "", text)[:3000]
    v = np.zeros(DIM)
    for n in (2, 3):
        for i in range(len(t) - n + 1):
            h = int(hashlib.md5(t[i:i + n].encode()).hexdigest()[:8], 16)
            v[h % DIM] += 1 if (h >> 8) % 2 else -1
    v = np.sign(v) * np.log1p(np.abs(v))
    norm = np.linalg.norm(v)
    return v / norm if norm else v


def reservoir_features(texts, shuffle: bool = False) -> np.ndarray:
    """Drive chunk embeddings through the sea; mean+last+std pooling.

    One reservoir instance is reused with reset() between articles --
    same seed, same dynamics as constructing it per article, just
    without re-drawing the fixed random couplings every time.
    """
    projection = (np.random.default_rng(1).normal(size=(DIM, INPUT_DIM))
                  / np.sqrt(DIM))
    sea = ReversibleChaosReservoir(
        n_per_block=N_PER_BLOCK, input_dim=INPUT_DIM,
        coupling="sparse", seed=0)
    out = []
    for text in texts:
        chunks = [text[i:i + CHUNK]
                  for i in range(0, min(len(text), 2000), CHUNK)] or [text]
        if shuffle:
            chunks = list(np.random.default_rng(7).permutation(chunks))
        inputs = np.array([embed(c) for c in chunks]) @ projection
        sea.reset()
        states = np.array([sea.step(u) for u in inputs])
        out.append(np.concatenate(
            [states.mean(0), states[-1], states.std(0)]))
    return np.array(out)


def centroid_scores(F_train, y_train, F_test, n_classes):
    Fn = F_train / np.linalg.norm(F_train, axis=1, keepdims=True)
    Fen = F_test / np.linalg.norm(F_test, axis=1, keepdims=True)
    cent = np.array([Fn[y_train == k].mean(0) for k in range(n_classes)])
    cent /= np.linalg.norm(cent, axis=1, keepdims=True)
    return Fen @ cent.T


def accuracy(scores, y_test) -> float:
    return float((np.argmax(scores, axis=1) == y_test).mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true",
                        help="100 train articles/category instead of all")
    parser.add_argument("--no-shuffle", action="store_true",
                        help="skip the order-shuffle control (faster)")
    args = parser.parse_args()

    docs = load_docs(corpus_path())
    cats, train, test = split(docs, 100 if args.quick else None)
    y_train = np.array([cats.index(c) for c, _ in train])
    y_test = np.array([cats.index(c) for c, _ in test])
    print(f"{len(docs)} docs, {len(cats)} categories, "
          f"train {len(train)}, test {len(test)}")

    X_train = np.array([embed(t) for _, t in train])
    X_test = np.array([embed(t) for _, t in test])
    emb_scores = centroid_scores(X_train, y_train, X_test, len(cats))
    print(f"embedding centroid: {accuracy(emb_scores, y_test):.3f}")

    print("driving articles through the sea ...")
    F_train = reservoir_features([t for _, t in train])
    F_test = reservoir_features([t for _, t in test])
    sea_scores = centroid_scores(F_train, y_train, F_test, len(cats))
    print(f"sea alone:          {accuracy(sea_scores, y_test):.3f}")

    ensemble = (1 - ENSEMBLE_W) * emb_scores + ENSEMBLE_W * sea_scores
    print(f"ensemble (w={ENSEMBLE_W}):   {accuracy(ensemble, y_test):.3f}")

    if not args.no_shuffle:
        S_train = reservoir_features([t for _, t in train], shuffle=True)
        S_test = reservoir_features([t for _, t in test], shuffle=True)
        shuffle_scores = centroid_scores(
            S_train, y_train, S_test, len(cats))
        print(f"shuffle control:    {accuracy(shuffle_scores, y_test):.3f}")


if __name__ == "__main__":
    main()
