import os
import urllib.request
import zipfile
import shutil

url = "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip"
cache_dir = os.path.join(os.path.expanduser('~'), '.cache', 'emnist')
zip_path = os.path.join(cache_dir, 'emnist.zip')

print("Creating directory...")
os.makedirs(cache_dir, exist_ok=True)

print(f"Downloading {url} to {zip_path}...")
req = urllib.request.Request(
    url, 
    data=None, 
    headers={
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36'
    }
)

with urllib.request.urlopen(req) as response, open(zip_path, 'wb') as out_file:
    shutil.copyfileobj(response, out_file)
    
print("Download complete.")

print("Testing Zip file...")
try:
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        print("Zip is valid. Extracting...")
except zipfile.BadZipFile:
    print("Downloaded file is STILL corrupted.")
