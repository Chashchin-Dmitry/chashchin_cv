from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

import h5py
import numpy as np
import requests
from tqdm import tqdm

from src.config import PROJECT_ROOT


TARGET_SUBDIR = PROJECT_ROOT / "data" / "h5_files" / "main_split_nobg"
TRAIN_NAME = "training_objectdataset.h5"
TEST_NAME = "test_objectdataset.h5"

HKUST_URLS = [
    "https://hkust-vgd.ust.hk/scanobjectnn/h5_files.zip",
    "http://hkust-vgd.ust.hk/scanobjectnn/h5_files.zip",
]


def _verify_h5_pair(target_dir: Path) -> bool:
    train_path = target_dir / TRAIN_NAME
    test_path = target_dir / TEST_NAME
    if not (train_path.exists() and test_path.exists()):
        return False
    try:
        with h5py.File(train_path, "r") as ft, h5py.File(test_path, "r") as fe:
            d_tr, l_tr = ft["data"], ft["label"]
            d_te, l_te = fe["data"], fe["label"]
            assert d_tr.ndim == 3 and d_tr.shape[2] == 3 and d_tr.shape[0] > 1000
            assert d_te.ndim == 3 and d_te.shape[2] == 3 and d_te.shape[0] > 300
            assert int(np.max(l_tr[:])) == 14 and int(np.min(l_tr[:])) == 0
            assert int(np.max(l_te[:])) == 14 and int(np.min(l_te[:])) == 0
        return True
    except Exception as exc:
        print(f"[warn] Verification failed for existing h5 files: {exc}")
        return False


def _download_stream(url: str, dest: Path, timeout: int = 30) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name
        ) as pbar:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))


def _extract_nobg_from_zip(zip_path: Path, target_dir: Path) -> bool:
    target_dir.mkdir(parents=True, exist_ok=True)
    found_train = False
    found_test = False
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            norm = member.replace("\\", "/")
            if "main_split_nobg/" in norm and norm.endswith(TRAIN_NAME):
                with zf.open(member) as src_f, open(target_dir / TRAIN_NAME, "wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
                found_train = True
            elif "main_split_nobg/" in norm and norm.endswith(TEST_NAME):
                with zf.open(member) as src_f, open(target_dir / TEST_NAME, "wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
                found_test = True
    return found_train and found_test and _verify_h5_pair(target_dir)


def _try_hkust(data_root: Path, target_dir: Path) -> bool:
    zip_path = data_root / "h5_files.zip"
    for url in HKUST_URLS:
        try:
            print(f"[download] Trying official HKUST URL: {url}")
            _download_stream(url, zip_path, timeout=45)
            if _extract_nobg_from_zip(zip_path, target_dir):
                print("[ok] Extracted OBJ_ONLY from official HKUST archive.")
                return True
        except Exception as exc:
            print(f"[warn] HKUST URL failed ({url}): {exc}")
    return False


def _try_hf_repo_h5(data_root: Path, target_dir: Path) -> bool:
    from huggingface_hub import HfApi, hf_hub_download

    candidate_repos = ["t2chiang/ScanObjectNN", "cminst/ScanObjectNN"]
    api = HfApi()
    for repo_id in candidate_repos:
        try:
            print(f"[download] Checking Hugging Face dataset repo: {repo_id}")
            files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
            zip_candidates = [f for f in files if f.endswith("h5_files.zip") or "nobg" in f.lower() and f.endswith(".zip")]
            for zf_name in zip_candidates:
                local_zip = Path(
                    hf_hub_download(
                        repo_id=repo_id,
                        filename=zf_name,
                        repo_type="dataset",
                        local_dir=str(data_root / "hf_cache"),
                    )
                )
                if _extract_nobg_from_zip(local_zip, target_dir):
                    print(f"[ok] Extracted OBJ_ONLY from {repo_id}/{zf_name}.")
                    return True

            # Check direct .h5 files
            tr_match = [f for f in files if "nobg" in f.lower() and f.endswith(TRAIN_NAME)]
            te_match = [f for f in files if "nobg" in f.lower() and f.endswith(TEST_NAME)]
            if tr_match and te_match:
                target_dir.mkdir(parents=True, exist_ok=True)
                tr_dl = hf_hub_download(repo_id=repo_id, filename=tr_match[0], repo_type="dataset")
                te_dl = hf_hub_download(repo_id=repo_id, filename=te_match[0], repo_type="dataset")
                shutil.copy2(tr_dl, target_dir / TRAIN_NAME)
                shutil.copy2(te_dl, target_dir / TEST_NAME)
                if _verify_h5_pair(target_dir):
                    print(f"[ok] Downloaded direct .h5 files from {repo_id}.")
                    return True
        except Exception as exc:
            print(f"[warn] HF repo {repo_id} failed: {exc}")
    return False


def _try_hf_parquet_jxie(target_dir: Path) -> bool:
    try:
        from datasets import load_dataset
    except ImportError:
        print("[info] 'datasets' package not installed; skipping jxie/scanobjectnn parquet fallback (install via `uv sync --extra hf-parquet`).")
        return False

    try:
        print("[download] Trying Hugging Face parquet mirror: jxie/scanobjectnn (nobg)")
        ds = load_dataset("jxie/scanobjectnn", "nobg")
        target_dir.mkdir(parents=True, exist_ok=True)

        def write_split(split_ds, out_path: Path) -> None:
            pts_list = []
            lbl_list = []
            for row in split_ds:
                # Support common column names in ScanObjectNN HF datasets
                pts_key = "points" if "points" in row else ("data" if "data" in row else "point_cloud")
                lbl_key = "label" if "label" in row else "labels"
                arr = np.asarray(row[pts_key], dtype=np.float32)
                if arr.shape[0] == 3 and arr.shape[1] != 3:
                    arr = arr.T
                pts_list.append(arr[:, :3])
                lbl_list.append(int(row[lbl_key]))
            data_arr = np.stack(pts_list, axis=0).astype(np.float32)
            label_arr = np.asarray(lbl_list, dtype=np.int64)
            with h5py.File(out_path, "w") as hf:
                hf.create_dataset("data", data=data_arr)
                hf.create_dataset("label", data=label_arr)

        write_split(ds["train"], target_dir / TRAIN_NAME)
        test_key = "test" if "test" in ds else "validation"
        write_split(ds[test_key], target_dir / TEST_NAME)
        if _verify_h5_pair(target_dir):
            print("[ok] Built OBJ_ONLY .h5 files from jxie/scanobjectnn.")
            return True
    except Exception as exc:
        print(f"[warn] HF parquet fallback failed: {exc}")
    return False


def download_scanobjectnn(target_dir: Path = TARGET_SUBDIR, force: bool = False) -> Path:
    data_root = target_dir.parent.parent
    if not force and _verify_h5_pair(target_dir):
        print(f"[ok] Valid ScanObjectNN OBJ_ONLY already exists in {target_dir}")
        _print_summary(target_dir)
        return target_dir

    if _try_hkust(data_root, target_dir):
        _print_summary(target_dir)
        return target_dir

    if _try_hf_repo_h5(data_root, target_dir):
        _print_summary(target_dir)
        return target_dir

    if _try_hf_parquet_jxie(target_dir):
        _print_summary(target_dir)
        return target_dir

    raise RuntimeError(
        "Failed to download ScanObjectNN OBJ_ONLY from all configured mirrors. "
        "Try `uv sync --extra hf-parquet` and re-run `uv run python -m src.download_data`, "
        "or place training_objectdataset.h5 and test_objectdataset.h5 into "
        f"{target_dir}."
    )


def _print_summary(target_dir: Path) -> None:
    with h5py.File(target_dir / TRAIN_NAME, "r") as ft, h5py.File(target_dir / TEST_NAME, "r") as fe:
        print(f"  Train: {ft['data'].shape} {ft['data'].dtype}, labels {ft['label'].shape}")
        print(f"  Test:  {fe['data'].shape} {fe['data'].dtype}, labels {fe['label'].shape}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download ScanObjectNN OBJ_ONLY (.h5)")
    parser.add_argument("--target-dir", type=Path, default=TARGET_SUBDIR)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    download_scanobjectnn(target_dir=args.target_dir, force=args.force)


if __name__ == "__main__":
    main()
