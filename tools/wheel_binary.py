"""Takes the tenskit binary out of a wheel (release.yml): wheel_binary.py WHEEL FOLDER, which prints the file it wrote."""
import os
import sys
import zipfile

wheel, folder = zipfile.ZipFile(sys.argv[1]), sys.argv[2]
name = next(n for n in wheel.namelist() if "/scripts/tenskit" in n)
os.makedirs(folder, exist_ok=True)
out = os.path.join(folder, os.path.basename(name))
with open(out, "wb") as f:
    f.write(wheel.read(name))
os.chmod(out, 0o755)
print(out)
