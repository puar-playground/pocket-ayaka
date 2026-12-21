"""Write the files of the Hugging Face model repo, so that it can be used without this code base:

    AutoModel.from_pretrained("puar-playground/pocket-ayaka", trust_remote_code=True)

Layout, as transformers expects for remote code: config.json and all .py files at the top of the repo (transformers
copies those and follows `from .x import` between them, but no sub-folders), weights in model.safetensors.

    config.json, configuration_pocket_ayaka.py, modeling_pocket_ayaka.py   the transformers wrapper (from hf/)
    *.py                                   inference code of model/, nn/, text/, flattened, imports made relative
    assets/                                files of the text frontend (text/assets/)
    model.safetensors                      the weights

Also LICENSE, NOTICE.md and licenses/. README.md and the other files of the repo are left alone.

    python export_hf.py --out ../pocket-ayaka-hf
"""
import argparse
import json
import os
import re
import shutil

ROOT = os.path.dirname(os.path.abspath(__file__))
CODE = ["model/pocket_ayaka.py", "model/flow_lm.py", "model/mimi.py"]
CODE += [f"nn/{f}" for f in sorted(os.listdir(os.path.join(ROOT, "nn"))) if f.endswith(".py") and f != "__init__.py"]
CODE += [f"text/{f}" for f in sorted(os.listdir(os.path.join(ROOT, "text"))) if f.endswith(".py") and f != "__init__.py"]
CONFIG = {"model_type": "pocket_ayaka", "architectures": ["PocketAyakaModel"], "sample_rate": 24000, "dtype": "float32",
          "auto_map": {"AutoConfig": "configuration_pocket_ayaka.PocketAyakaConfig",
                       "AutoModel": "modeling_pocket_ayaka.PocketAyakaModel"}}


def flatten(source):
    source = re.sub(r"^from (?:model|nn)\.(\w+) import", r"from .\1 import", source, flags=re.M)
    source = source.replace("from text import chunk, encode", "from .chunks import chunk\nfrom .tokenizer import encode")
    leftover = re.findall(r"^\s*(?:from|import) (?:model|nn|text|losses|dataset|utils)\b.*$", source, flags=re.M)
    leftover += re.findall(r"^\s*from \. import.*$", source, flags=re.M)  # transformers would not fetch these
    assert not leftover, leftover
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="local folder of the Hugging Face repo")
    parser.add_argument("--checkpoint", default=os.path.join(ROOT, "checkpoints/pocket-ayaka.safetensors"))
    args = parser.parse_args()

    names = [os.path.basename(path) for path in CODE] + ["configuration_pocket_ayaka.py", "modeling_pocket_ayaka.py"]
    assert len(set(names)) == len(names), "two code files would get the same name"
    for path in CODE:
        with open(os.path.join(args.out, os.path.basename(path)), "w") as f:
            f.write(flatten(open(os.path.join(ROOT, path)).read()))
    for name in ("configuration_pocket_ayaka.py", "modeling_pocket_ayaka.py"):
        shutil.copy(os.path.join(ROOT, "hf", name), args.out)
    shutil.copytree(os.path.join(ROOT, "text/assets"), os.path.join(args.out, "assets"), dirs_exist_ok=True)
    shutil.copy(os.path.join(ROOT, "LICENSE"), args.out)  # CC BY-NC 4.0; NOTICE.md and licenses/ explain why
    shutil.copy(os.path.join(ROOT, "NOTICE.md"), args.out)
    shutil.copytree(os.path.join(ROOT, "licenses"), os.path.join(args.out, "licenses"), dirs_exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(CONFIG, f, indent=2)
    shutil.copy(args.checkpoint, os.path.join(args.out, "model.safetensors"))
    print(f"wrote {len(names)} code files, assets/, config.json and model.safetensors to {args.out}")


if __name__ == "__main__":
    main()
