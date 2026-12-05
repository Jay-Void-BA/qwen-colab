"""Writes the pfetch job list of one download at the pinned HF revision. usage: python3 jobs.py backbone|draft|mmproj DEST_DIR OUT.json"""
import json, os, sys

HF = 'https://huggingface.co/HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF/resolve/993a5971fda8f30dd1b7eb2654792ba4415c7460/'
BACKBONE = ('Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf', 17923393664)
DRAFT = ('Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-FastMTP-32K.gguf', 903453952)
MMPROJ = ('mmproj-Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-BF16.gguf', 931146624)

what, dest, out = sys.argv[1:4]
files = {'backbone': [BACKBONE], 'draft': [DRAFT], 'mmproj': [MMPROJ]}[what]
with open(out, 'w') as f:
    json.dump([{'url': HF + n, 'dest': os.path.join(dest, n), 'dest_size': s, 'src_off': 0, 'dest_off': 0, 'size': s} for n, s in files], f)
print('%s: %.2f GB' % (what, sum(s for _, s in files) / 1e9))
