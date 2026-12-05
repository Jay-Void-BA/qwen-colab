"""Check every downloaded file against its published byte size and sha256. usage: python3 -I checksizes.py MODEL_DIR [--no-sha]"""
import hashlib, os, sys

Q4 = 'Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf'
DRAFT = 'Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-FastMTP-32K.gguf'
MMPROJ = 'mmproj-Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-BF16.gguf'
# sizes and sha256 from the repository's own SHA256SUMS
FILES = {Q4: (17923393664, 'ba36dc3c2b2ff5e0aa5d71092a8894546996a6a119ae391803dda07cdc08516d'),
         DRAFT: (903453952, '115e618e1f73cb50817ed5856f0551c6bf9c3d94df96f440eaca78dc63b8968b'),
         MMPROJ: (931146624, '5681b690bcb8eb10cd28d62d078cb4e01521a3ea4880a3fc7d54de72de2dd142')}

dir = sys.argv[1]
sha = '--no-sha' not in sys.argv
# files the caller did not download (LLM_DRAFT=0, LLM_IMAGES=0) are skipped, not reported as BAD
skip = set()
for a in sys.argv[2:]:
    if a.startswith('--skip='):
        skip |= {x.strip() for x in a.split('=', 1)[1].split(',') if x.strip()}


def digest(path, size):
    """sha256 of a regular file, read in 8 MiB blocks."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


bad = 0
for name, (size, want) in FILES.items():
    if name in skip:
        continue
    p = os.path.join(dir, name)
    have = os.path.getsize(p) if os.path.exists(p) else -1
    ok = have == size
    got = ''
    if ok and sha:
        got = digest(p, have)
        ok = got == want
    print(name, have, 'ok' if ok else 'BAD' + (' sha %s' % got if got and got != want else ''))
    bad += not ok
sys.exit(1 if bad else 0)
