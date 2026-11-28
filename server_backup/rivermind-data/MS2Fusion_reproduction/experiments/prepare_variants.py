"""Install optional P3 variants in the dedicated, pinned MS2Fusion source tree."""

import argparse
from pathlib import Path


REVISION = "1c4225b8d4804736184be512e7dd006e641ff988"
HOOK = "        m_ = nn.Sequential(*[m(*args) for _ in range(n)]) if n > 1 else m(*args)  # module\n"
VARIANT_HOOK = '''        if i == 20 and d.get('p3_local_mode'):
            if m is not SSF or n != 1 or f != [4, 14]:
                raise ValueError('The P3 variant requires the official three-scale MS2Fusion config')
            from models.p3_local_correspondence import P3LocalSSF
            m_ = P3LocalSSF(*args, mode=d['p3_local_mode'])
        else:
    ''' + HOOK
CONFIGS = {
    "LLVIP": "models/ssf/LLVIP/yolov5l_share_SSF_FLIR.yaml",
    "M3FD": "models/ssf/M3FD/yolov5l_share_SSF_M3FD.yaml",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Pinned source directory containing UPSTREAM_COMMIT")
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    if (source / "UPSTREAM_COMMIT").read_text().strip() != REVISION:
        raise SystemExit("Source revision does not match the audited MS2Fusion commit")
    detection = source / "RGB-T OD"
    model_file = detection / "models/yolo_test.py"
    stock = model_file.read_text(encoding="utf-8")
    if VARIANT_HOOK in stock:
        integrated = stock
    elif stock.count(HOOK) == 1:
        integrated = stock.replace(HOOK, VARIANT_HOOK, 1)
    else:
        raise SystemExit("Cannot find the expected model parser in this source tree")

    # The release parser references three optional fusion classes absent from
    # common.py. Compare their names without creating or replacing model layers.
    for old, new in {
        "elif m in [Add, DMAF]:": "elif m.__name__ in ('Add', 'DMAF'):",
        "elif m is Add2:": "elif m.__name__ == 'Add2':",
        "elif m is TransformerFusionBlock:": "elif m.__name__ == 'TransformerFusionBlock':",
    }.items():
        if old in integrated:
            if integrated.count(old) != 1:
                raise SystemExit(f"Ambiguous parser compatibility target: {old}")
            integrated = integrated.replace(old, new, 1)
        elif new not in integrated:
            raise SystemExit(f"Missing parser compatibility target: {old}")

    train_file = detection / "train.py"
    train_stock = train_file.read_text(encoding="utf-8")
    requirements_check = "        check_requirements()\n"
    controlled_check = "        if os.environ.get('MS2_INSTALL_REQUIREMENTS') == '1':\n            check_requirements()\n"
    if controlled_check in train_stock:
        train_integrated = train_stock
    elif train_stock.count(requirements_check) == 1:
        train_integrated = train_stock.replace(requirements_check, controlled_check, 1)
    else:
        raise SystemExit("Cannot isolate the training dependency check from automatic pip installs")
    fixed_seed = "    init_seeds(3407, deterministic=True)\n"
    configured_seed = "    init_seeds(int(os.environ.get('MS2_SEED', '3407')), deterministic=True)\n"
    if configured_seed not in train_integrated:
        if train_integrated.count(fixed_seed) != 1:
            raise SystemExit("Cannot expose the training seed for repeatable runs")
        train_integrated = train_integrated.replace(fixed_seed, configured_seed, 1)

    official_train_labels = "    labels_path = data_dict['path'] + '/labels/test'\n"
    adapted_train_labels = "    labels_path = data_dict['path'] + '/labels/val'\n"
    if adapted_train_labels not in train_integrated:
        if train_integrated.count(official_train_labels) != 1:
            raise SystemExit("Cannot bind validation output indices to the held-out validation labels")
        train_integrated = train_integrated.replace(official_train_labels, adapted_train_labels, 1)

    test_file = detection / "test.py"
    test_stock = test_file.read_text(encoding="utf-8")
    official_test_labels = '    p = "/home/shen2/dataset_zhb/M3FD_Detection/labels/test"\n    labels_list = os.listdir(p)\n    labels_list.sort()\n'
    adapted_test_labels = '''    with open(opt.data) as dataset_file:
        eval_data = yaml.safe_load(dataset_file)
    eval_split = 'test' if opt.task == 'test' else 'val'
    p = str(Path(eval_data['path']) / 'labels' / eval_split)
    labels_list = sorted(os.listdir(p))
'''
    if adapted_test_labels in test_stock:
        test_integrated = test_stock
    elif test_stock.count(official_test_labels) == 1:
        test_integrated = test_stock.replace(official_test_labels, adapted_test_labels, 1)
    else:
        raise SystemExit("Cannot replace the hard-coded validation/test label directory safely")

    experiment_configs = {}
    for dataset, config in CONFIGS.items():
        original = (detection / config).read_text(encoding="utf-8")
        for mode in ("center", "spatial", "match"):
            experiment_configs[f"{dataset.lower()}_p3_{mode}.yaml"] = (
                original.rstrip() + f"\n\np3_local_mode: {mode}\n"
            )

    module = Path(__file__).with_name("p3_local_correspondence.py").read_text(encoding="utf-8")
    (detection / "models/p3_local_correspondence.py").write_text(module, encoding="utf-8")
    config_dir = detection / "models/p3_variants"
    config_dir.mkdir(exist_ok=True)
    for name, content in experiment_configs.items():
        (config_dir / name).write_text(content, encoding="utf-8")
    if stock != integrated:
        model_file.write_text(integrated, encoding="utf-8")
    if train_stock != train_integrated:
        train_file.write_text(train_integrated, encoding="utf-8")
    if test_stock != test_integrated:
        test_file.write_text(test_integrated, encoding="utf-8")
    print(f"Installed P3 variants in {detection}")


if __name__ == "__main__":
    main()
