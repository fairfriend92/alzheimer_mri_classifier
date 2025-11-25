import urllib.request
import tarfile
from pathlib import Path

def download_oasis(destination: Path):
    '''
        Downloads and extracts the OASIS-1 MRI dataset.
        Only a small sample is downloaded for demonstration purposes.
    '''

    destination.mkdir(parents=True, exist_ok=True)

    # Small demo subset (not the full 90GB dataset!)
    # This file contains several preprocessed MRI scans (~1.3 GB)
    url = "https://download.nrg.wustl.edu/data/oasis_cross-sectional_disc1.tar.gz"

    archive_path = destination / "oasis.tar.gz"

    if archive_path.exists():
        print("Archive already downloaded.")
    else:
        print("Downloading OASIS dataset...")
        try:
            urllib.request.urlretrieve(url, archive_path)
            print("Download complete.")
        except Exception as e:
            print("Error downloading dataset from " + str(url))
            print(e)
            return

    print("Extracting dataset...")
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(path=destination)
    print("Extraction finished.")

if __name__ == "__main__":
    data_dir = Path("./data/raw")
    download_oasis(data_dir)
