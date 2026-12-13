import modal

app = modal.App("endo-weight-downloader")
vol = modal.Volume.from_name("endo-weights", create_if_missing=True)

# Lightweight image with huggingface_hub and requests to fetch files
image = modal.Image.debian_slim().pip_install("huggingface_hub", "requests")


@app.function(image=image, volumes={"/weights": vol}, timeout=600)
def download_from_hf(repo_id: str, filename: str, save_as: str | None = None):
    """Download a single checkpoint file from Hugging Face Hub into /weights."""
    from pathlib import Path
    from huggingface_hub import hf_hub_download

    downloaded_path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir="/weights",
    )

    # Rename if your tool expects a specific name (e.g., yolov8_endo.pt)
    if save_as:
        target = Path("/weights") / save_as
        Path(downloaded_path).replace(target)
        print(f"Saved as {target}")
    else:
        print(f"Saved at {downloaded_path}")

    # IMPORTANT: Always commit so changes persist in the Modal Volume
    vol.commit()


@app.function(image=image, volumes={"/weights": vol}, timeout=600)
def download_from_url(url: str, save_as: str):
    """Download a direct URL (GitHub Release, S3, etc.) straight into /weights."""
    from pathlib import Path
    import requests

    target = Path("/weights") / save_as
    with requests.get(url, stream=True, timeout=300) as resp:
        resp.raise_for_status()
        with open(target, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)

    vol.commit()
    print(f"Downloaded {url} -> {target} ({target.stat().st_size / (1024 * 1024):.1f} MB)")


@app.local_entrypoint()
def main(
    source: str = "hf",
    repo_id: str = "",
    filename: str = "",
    url: str = "",
    save_as: str = "",
):
    if source == "hf":
        if not repo_id or not filename:
            raise ValueError("Pass --repo-id and --filename when source='hf'")
        download_from_hf.remote(repo_id=repo_id, filename=filename, save_as=save_as or None)
    elif source == "url":
        if not url or not save_as:
            raise ValueError("Pass --url and --save-as when source='url'")
        download_from_url.remote(url=url, save_as=save_as)
    else:
        raise ValueError("source must be 'hf' or 'url'")