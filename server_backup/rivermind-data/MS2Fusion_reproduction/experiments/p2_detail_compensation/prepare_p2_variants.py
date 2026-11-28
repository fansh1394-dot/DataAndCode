"""Install isolated P2 comparison variants in the pinned MS2Fusion tree."""

import argparse
from pathlib import Path
import shutil

import yaml


REVISION = "1c4225b8d4804736184be512e7dd006e641ff988"
IMPORT = "from models.p2_detail_compensation import P2DetailSSF\n"
CHANNEL_BRANCH = '''        elif m.__name__ == 'P2DetailSSF':
            if i != 20 or f != [2, 12, 4, 14]:
                raise ValueError('P2DetailSSF requires the stock M3FD three-scale graph')
            c2 = ch[f[2]]
            args = [ch[f[0]], ch[f[1]], c2, *args[1:]]
'''
CONSTRUCT_BRANCH = '''        if i == 20 and m is P2DetailSSF:
            mode = d.get('p2_detail_mode')
            if mode not in ('fixed', 'gate'):
                raise ValueError('P2DetailSSF requires p2_detail_mode=fixed or gate')
            with torch.random.fork_rng(devices=[]):
                m_ = P2DetailSSF(*args, mode=mode)
        elif i == 20 and d.get('p3_local_mode'):
            if m is not SSF or n != 1 or f != [4, 14]:
                raise ValueError('The P3 variant requires the official three-scale MS2Fusion config')
            from models.p3_local_correspondence import P3LocalSSF
            m_ = P3LocalSSF(*args, mode=d['p3_local_mode'])
        else:
            m_ = nn.Sequential(*[m(*args) for _ in range(n)]) if n > 1 else m(*args)  # module
'''


def patch_once(text, old, new, label):
    if new in text:
        return text
    if text.count(old) != 1:
        raise RuntimeError(f"Cannot uniquely locate {label}")
    return text.replace(old, new, 1)


def make_config(original, mode):
    config = yaml.safe_load(original.read_text(encoding="utf-8"))
    if config.get("p2_detail_mode") not in (None, mode):
        raise RuntimeError(f"Unexpected mode in {original}")
    fusion = config["backbone"][20]
    if fusion[0] == [4, 14] and fusion[2] == "SSF":
        fusion[0] = [2, 12, 4, 14]
        fusion[2] = "P2DetailSSF"
    elif fusion[0] != [2, 12, 4, 14] or fusion[2] != "P2DetailSSF":
        raise RuntimeError("Unexpected stock M3FD P3 fusion layer")
    config["p2_detail_mode"] = mode
    return yaml.safe_dump(config, sort_keys=False, allow_unicode=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--module", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if (root / "source/UPSTREAM_COMMIT").read_text().strip() != REVISION:
        raise SystemExit("Pinned MS2Fusion revision check failed")

    detection = root / "source/RGB-T OD"
    model_file = detection / "models/yolo_test.py"
    model_text = model_file.read_text(encoding="utf-8")
    model_text = patch_once(model_text, "from models.common import *\n",
                            "from models.common import *\n" + IMPORT, "model import")
    model_text = patch_once(
        model_text,
        "        elif m is SSF:\n            c2 = ch[f[0]]\n            args = [c2, *args[1:]]\n",
        CHANNEL_BRANCH + "        elif m is SSF:\n            c2 = ch[f[0]]\n            args = [c2, *args[1:]]\n",
        "P2 parser channel branch",
    )
    p3_condition = "        if i == 20 and d.get('p3_local_mode'):\n"
    if "if i == 20 and m is P2DetailSSF:" not in model_text:
        if model_text.count(p3_condition) == 1:
            model_text = model_text.replace(
                p3_condition,
                "        if i == 20 and m is P2DetailSSF:\n"
                "            mode = d.get('p2_detail_mode')\n"
                "            if mode not in ('fixed', 'gate'):\n"
                "                raise ValueError('P2DetailSSF requires p2_detail_mode=fixed or gate')\n"
                "            with torch.random.fork_rng(devices=[]):\n"
                "                m_ = P2DetailSSF(*args, mode=mode)\n"
                "        elif i == 20 and d.get('p3_local_mode'):\n",
                1,
            )
        else:
            old = "        m_ = nn.Sequential(*[m(*args) for _ in range(n)]) if n > 1 else m(*args)  # module\n"
            model_text = patch_once(model_text, old, CONSTRUCT_BRANCH, "P2 parser construction branch")

    configs = {}
    stock = detection / "models/ssf/M3FD/yolov5l_share_SSF_M3FD.yaml"
    for mode in ("fixed", "gate"):
        rendered = yaml.safe_load(make_config(stock, mode))
        if rendered["backbone"][20][0] != [2, 12, 4, 14]:
            raise RuntimeError("P2 inputs are not wired to the existing fusion index")
        if rendered["head"][-1][0] != [30, 33, 36]:
            raise RuntimeError("P2 variant changed stock detection head indices")
        configs[mode] = yaml.safe_dump(rendered, sort_keys=False, allow_unicode=True)

    if args.check_only:
        print("P2 parser patches and both configs validated; no server files changed")
        return

    module_target = detection / "models/p2_detail_compensation.py"
    module_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.module.resolve(strict=True), module_target)
    config_dir = detection / "models/p2_variants"
    config_dir.mkdir(exist_ok=True)
    for mode, content in configs.items():
        (config_dir / f"m3fd_p2_{mode}.yaml").write_text(content, encoding="utf-8")
    model_file.write_text(model_text, encoding="utf-8")
    print(f"Installed P2 variants in {detection}; stock layer indices are preserved")


if __name__ == "__main__":
    main()
