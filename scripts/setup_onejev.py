"""Install CUDA llama.cpp and cache actual Q8/Q6 weights and vision projector."""
import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

ROOT=Path(__file__).resolve().parents[1]
LLAMA_TAG="b11326"          # version tested with OneJev; pinned for reproducible installs
LLAMA_FLAVORS=("cuda-13.4","cuda-12.4","vulkan","cpu")


def install_llama(tools,flavor,archive_dir=None,tag=LLAMA_TAG,folder="llama"):
    """Install llama-server into .tools/llama. ``archive_dir`` points to pre-downloaded zips (offline setup)."""
    names=[f"llama-{tag}-bin-win-{flavor}-x64.zip"]
    if flavor.startswith("cuda"):
        names.append(f"cudart-llama-bin-win-{flavor}-x64.zip")
    destination=tools/folder
    if destination.exists():
        shutil.rmtree(destination)          # avoid mixing DLLs from different builds when switching variants
    destination.mkdir(parents=True)
    for name in names:
        archive=(Path(archive_dir) if archive_dir else tools)/name
        if not archive.exists():
            url=f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}/{name}"
            print("Downloading",name,flush=True)
            urllib.request.urlretrieve(url,archive)
        if not archive.exists() and name.startswith("cudart") and (tools/name).exists(): archive=tools/name
        if not archive.exists() and (tools/name).exists():
            archive=tools/name              # pre-fetched by installer
        with zipfile.ZipFile(archive) as z: z.extractall(destination)
    exe=next(destination.rglob("llama-server.exe"))
    if exe.parent!=destination:
        for file in exe.parent.iterdir():
            if file.is_file(): shutil.copy2(file,destination/file.name)
    (destination/"flavor.txt").write_text(flavor,encoding="utf-8")
    print("llama.cpp",tag,flavor,"installed in",folder,flush=True)


def main(argv=None):
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--models",default="0.8b,4b-q8,4b-q6",
                    help="Comma-separated models to download: 0.8b, 0.8b-q4, 4b-q8, 4b-q6")
    ap.add_argument("--llama",default="cuda-13.4",choices=LLAMA_FLAVORS,
                    help="llama.cpp build: cuda-13.4 (NVIDIA driver 580+), cuda-12.4 "
                         "(NVIDIA 551+), vulkan (any GPU: NVIDIA/AMD/Intel) or cpu")
    ap.add_argument("--llama-archives",help="Folder with pre-downloaded llama.cpp zips (offline setup)")
    ap.add_argument("--skip-models",action="store_true",help="Install llama.cpp only (models already copied)")
    args=ap.parse_args(argv)
    chosen={m.strip().lower() for m in args.models.split(",") if m.strip()}
    tools=ROOT/".tools"
    tools.mkdir(parents=True,exist_ok=True)
    models=ROOT/"models/onejev"
    models.mkdir(parents=True,exist_ok=True)
    install_llama(tools, args.llama, args.llama_archives)
    if args.skip_models:
        return
    api=HfApi()
    small=[q for q,key in (("Q8_0","0.8b"),("Q4_K_M","0.8b-q4")) if key in chosen]
    if small:
        install_small(api,small)
    quants=[q for q,key in (("Q8_0","4b-q8"),("Q6_K","4b-q6")) if key in chosen]
    if not quants:
        return
    repo="mradermacher/OneJev-4B-GGUF"
    revision=api.model_info(repo).sha
    files=api.list_repo_files(repo,revision=revision)
    wanted=[next(f for f in files if f.endswith(q+".gguf") and "mmproj" not in f) for q in quants]
    wanted.append(next(f for f in files if "mmproj" in f and f.endswith(".gguf")))
    for filename in wanted:
        if (models/filename).exists():
            continue
        print("Downloading",filename,flush=True)
        hf_hub_download(repo,filename,revision=revision,local_dir=models,cache_dir=ROOT/".cache/huggingface")
    tokenizer_revision=api.model_info("OmniJev/OneJev-4B").sha
    snapshot_download("OmniJev/OneJev-4B",revision=tokenizer_revision,
        allow_patterns=["*.json","*.jinja","*.txt"],local_dir=models/"tokenizer",cache_dir=ROOT/".cache/huggingface")
    manifest={"llama_release":LLAMA_TAG,"model_repo":repo,"model_revision":revision,
              "tokenizer_revision":tokenizer_revision,"files":{}}
    for filename in wanted:
        digest=hashlib.sha256()
        with (models/filename).open("rb") as stream:
            for chunk in iter(lambda:stream.read(8*1024*1024),b""): digest.update(chunk)
        manifest["files"][filename]=digest.hexdigest()
    (models/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print("OneJev-4B "+"/".join(quants)+" + vision projector installed",flush=True)


def install_small(api, quants=("Q8_0",)):
    """OneJev-0.8B: Q8_0 (default) and/or Q4_K_M (~35% faster on CPUs and integrated GPUs)."""
    repo="mradermacher/OneJev-0.8B-GGUF"
    models=ROOT/"models/onejev-0.8b"
    models.mkdir(parents=True,exist_ok=True)
    revision=api.model_info(repo).sha
    files=api.list_repo_files(repo,revision=revision)
    wanted=[next(f for f in files if f.endswith(q+".gguf") and "mmproj" not in f) for q in quants]
    wanted.append(next(f for f in files if "mmproj" in f and f.endswith("Q8_0.gguf")))
    for filename in wanted:
        if (models/filename).exists():
            continue
        print("Downloading",filename,flush=True)
        hf_hub_download(repo,filename,revision=revision,local_dir=models,cache_dir=ROOT/".cache/huggingface")
    tokenizer_revision=api.model_info("OmniJev/OneJev-0.8B").sha
    snapshot_download("OmniJev/OneJev-0.8B",revision=tokenizer_revision,
        allow_patterns=["*.json","*.jinja","*.txt"],local_dir=models/"tokenizer",cache_dir=ROOT/".cache/huggingface")
    print("OneJev-0.8B installed",flush=True)


if __name__=="__main__": main()
