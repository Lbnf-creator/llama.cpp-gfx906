#!/usr/bin/env python3
# Adds the output head and token embeddings of the main model to a DFlash draft file, so that the draft can run on
# one card while the main model uses -sm tensor. Usage: dflash-add-output.py main.gguf draft.gguf new.gguf
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
import gguf
main, draft, out = sys.argv[1:4]
assert not os.path.exists(out), "output exists"
M, D = gguf.GGUFReader(main), gguf.GGUFReader(draft)
have = {t.name for t in D.tensors}
mt = {t.name: t for t in M.tensors}
print("draft extra:", [n for n in have if "blk" not in n]); print("main:", [(n, t.tensor_type.name, list(t.shape)) for n, t in mt.items() if "blk" not in n])
add = []
if "token_embd.weight" not in have: add.append(("token_embd.weight", mt["token_embd.weight"]))
if "output.weight" not in have: add.append(("output.weight", mt.get("output.weight", mt["token_embd.weight"])))
if "-n" in sys.argv: sys.exit()
arch = D.fields["general.architecture"].contents()
w = gguf.GGUFWriter(out, arch)
for f in D.fields.values():
    if f.name == "general.architecture" or f.name.startswith("GGUF."): continue
    vt = f.types[0]; st = f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
    w.add_key_value(f.name, f.contents(), vt, sub_type=st)
ts = [(t.name, t) for t in D.tensors] + add
for n, t in ts: w.add_tensor_info(n, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
for n, t in ts: w.write_tensor_data(t.data)
w.close(); print("added", [n for n, _ in add], os.path.getsize(out))
